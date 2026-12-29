"""Export per-arm lightweight diagnostics; keep images, raw samples and checkpoints on the instance."""
from bridge import *
k.single()
import numpy as np
def avg(x):
    return float(np.mean(x)) if len(x) else None
def agree(a,b):
    assert a['name']==b['name'] and a['n']==b['n'] and a.get('usable')==b.get('usable')
    assert a['px'][0]==b['px'][0] and a['omni_px']==b['omni_px']
def subset(row,name):
    if name.startswith('without_'):return name!='without_'+row['actor']
    return name in ('all',row['actor'],row['pair'])
def common(rows,extract,reference):
    pairs=[[extract(q),q['px'][2]] for q in rows]
    valid=[p for p in pairs if None not in p]
    return dict(reference=reference,n=len(valid),mean=np.mean(valid,0).tolist() if valid else None,
        p95=np.percentile(valid,95,axis=0).tolist() if valid else None,
        gained=sum(x is None and y is not None for x,y in pairs),
        lost=sum(x is not None and y is None for x,y in pairs))
def actor_mean(rows,extract):
    # Equal weight to cars, then equal weight to eligible time × camera-pair units per car.
    return avg([avg([extract(r) for r in rows if r['actor']==actor]) for actor in sorted({r['actor'] for r in rows})])
def stats(m,base,tag,name,ref):
    g=m['groups'][name]
    p=g['pooled']
    rows=[r for r in m['rows'] if r['actor']!='static' and subset(r,name)]
    q=[r for r in rows if r['px'] is not None]
    assert g['eligible']==len(q) and g['n']==len(rows)
    assert sum(r['usable'] for r in q)==p['n']==g['rays']
    assert sum(r['depth']['good'][1] for r in q)==p['good'][1]
    for r in q:agree(r,base[r['name']])
    px=[r['px'][2] for r in q if r['px'][2] is not None]
    both=common(q,lambda x:x['px'][1],ref)
    assert all(both[j]==g['two'][j] for j in ('n','mean','p95'))
    cams=[]
    for j,c in enumerate(p['camera']):
        cams.append({k:c[k][1] for k in ('good','covered','owner_dominant','static_dominant','early','late','weak')})
    result=dict(n=p['n'],covered=p['covered'][1],good=p['good'][1],owner_dominant=p['id_ok'][1],
        alt_good=g['sensitivity']['good'][1],gain=p['paired']['gain'],lost=p['paired']['lost'],front=cams[0],side=cams[1],
        joint_depth=dict(n=p['joint'],mae_m=p['mae'],p90_m=p['p90'],gap_m=p['gap'],solo_n=p['solo_n'],solo_mae_m=p['solo']),
        rate_by_unit=g['equal']['rate'][1],rate_by_actor=actor_mean(q,lambda r:r['depth']['rate'][1]),
        actors=len({r['actor'] for r in q}),appearance_units=len(rows),mae=g['mae'][2],residual=g['residual'][2],
        residual_by_actor=actor_mean(rows,lambda r:r['residual'][2]),
        eligible=len(q),success=len(px),le2=g['under2'][2],px_mean=avg(px),
        px_p95=float(np.percentile(px,95)) if len(px) else None,
        paired_px=both,paired_A=common(q,lambda r:base[r['name']]['px'][2],'A'),
        paired_omni=common(q,lambda r:r['omni_px'],'Omni40K'))
    assert result['success']==g['success'][2] and result['le2']==sum(u<=2 for u in px)
    return result
def road_record(road,dual,armname):
    visible={}
    for name,w in road['visible']['primary'].items():
        a=w['inside_both']
        assert a['n']==890
        s=a['by_method'][armname]
        visible[name]=dict(n=a['n'],covered=s['covered'],good=s['both_ok'],**a['paired'])
    weak=n=good=cover=0
    for name,g in road['delete']['summary'].items():
        r=g['by_method'][armname]
        weak+=r['weak'];n+=g['core']
        good+=r['strong_supported'];cover+=r['high_supported']
        d=dual['groups'][name]['old']
        assert (d['n'],d['alpha50'],d['pass_count'])==(g['supported'],r['high_supported'],r['strong_supported'])
    assert cover==dual['pooled']['old']['covered'] and good==dual['pooled']['old']['good']
    return dict(**visible,core=n,weak=weak,deleted=dual['pooled'],
           deleted_groups={name:group['new'] for name,group in dual['groups'].items()})
def units(m):
    out=[]
    for r in m['rows']:
        if r['actor']=='static':continue
        q={key:r[key] for key in ('raw','name','actor','pair','n','usable')}
        q.update(mae=r['mae'][2],residual=r['residual'][2])
        if r['px'] is not None:
            p=r['depth']
            q.update(px=r['px'][2],real_px=r['px'][0],omni_px=r['omni_px'],failure=r['failure'][2],
                 good=p['good'][1],covered=p['covered'][1],front=p['camera'][0]['good'][1],side=p['camera'][1]['good'][1],
                 id_ok=p['id_ok'][1],gain=p['paired']['gain'],lost=p['paired']['lost'])
        out.append(q)
    return out
def photo_replay(current):
    p=B/'coord/records/photo.json'
    assert sha(p)=='989e1903ff1a329375555589100f41418a8cbee91e529d2bab44a2ff95270dd9'
    def delta(a,b,lpips=False):
        if a==b:return 0.
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            return max(delta(a[k],b[k],lpips or k=='lpips') for k in a)
        if isinstance(a,list):
            assert len(a)==len(b)
            return max(delta(x,y,lpips) for x,y in zip(a,b))
        assert lpips and isinstance(a,float) and isinstance(b,float) and abs(a-b)<2.e-5
        return abs(a-b)
    return delta(read(p),current)
def main(t):
    configure(t)
    pair=k.arms(None)
    ref=REF[t].replace('Z05','A')
    label=pair[1].tag
    d=X/'records'/t
    payload={name:sha(d/(name+'.json')) for name in ('metrics','road','photo','dual')}
    m,r,p,u=[read(d/(name+'.json')) for name in payload]
    for rec in (m,r,p):
        assert rec['status']=='PASS' and rec['fit'] is None and rec['order']==[a.tag+'Raw' for a in pair]
        assert rec['manifests']==[a.manifest for a in pair] and rec['checkpoints']==[a.checkpoint for a in pair]
    assert u['manifest']==pair[1].manifest and u['checkpoint']==pair[1].checkpoint and u['label']==t
    base=read(B/'coord/records/metrics.json')
    if t=='A':
        # Exact geometry, appearance and road replay. AlexNet LPIPS has a 2e-5 tolerance as in the original CPU check.
        original=dict(m,groups=dict(m['groups']))
        del original['groups']['without_a3']
        assert original==base
        assert payload['road']=='c359660cc279d0a516b6604bc592d5c8b0c1e539b6994cc36ba00dd1424de4bd'
        lpips_max=photo_replay(p)
    else:
        job=Path(pair[1].info['checkpoint_path']).parents[1]
        done=read(job/'complete.json')
        assert done['name']==t and done['status']=='TRAINING_AND_COLD_EXPORT_VERIFIED'
        assert done['training_updates']==5000 and done['sha256']==u['checkpoint']
    rows={r['name']:r for r in base['rows'] if r['actor']!='static'}
    response={c:{v:w[v]['mean'][1] for v in ('psnr','ssim_y','lpips')} for c,w in p['summary'].items()}
    static={pair:{'units':v['n'],'mae':v['mae'][2],'residual':v['residual'][2]} for pair,v in m['static'].items()}
    scores={name:stats(m,rows,t,name,ref) for name in m['groups']}
    out=dict(label=t,reference=ref,source=sha(__file__),capture=sha(HERE/'bridge.py'),manifest=pair[1].manifest,
        checkpoint=pair[1].checkpoint,source_files=payload,ray_index=m['ray_index'],views=len(p['views']),
        groups=scores,static=static,photo=response,road=road_record(r,u,label),units=units(m),
        notes=['Physical raw RGB, 39 held-out instants, 3 cameras, 960x640. Neither a fitted response nor a per-evaluation calibration.',
         'Current reference order in paired arrays is [reference, trial]. A replays the original D05 vs Z05, where Z05 is A. V05 uses L05 (B0) as reference. paired_A uses Z05.',
         'Appearance uses 54 vehicle units and 73 static units. Residual is the mean absolute error of the signed cross-camera difference against real observations.',
         'Depth includes registration failures. 48 eligible units and 6359 rays, alpha >= 0.5 and abs(Z-Zref) <= 0.15 + 0.025 Zref in BOTH cameras. Unit means weight each time × actor × camera pair once. Actor means first average within each actor.',
         'Primary depth at floor(uv+0.5), alt at floor(uv). Joint depth means use only rays covered by both cameras in both methods. Registration rejects are excluded only from offsets. le2 divides by eligible when reported as a rate.',
         'Road.static, visible and delete share the 890 originally visible rays. Road.deleted uses the a3 deletion core and a training-road proxy, new for the corrected world-Z projection and old for the uncorrected one. core/weak cover the whole original a3 core.'])
    assert len(out['units'])==54 and out['groups']['all']['n']==6359
    if t=='A':out['lpips_replay_max']=lpips_max
    save(HERE/'records'/(t+'.json'),out)
    print('SCORED',t,out['groups']['all'],out['road'],out['photo']['all'])
if __name__=='__main__':main(sys.argv[1])

