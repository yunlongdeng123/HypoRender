"""Compare official per-beam composed/isolated captures. Usage: python -Bu audit.py 15000"""
from pathlib import Path
import sys,os,math,json,argparse
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]
sys.path.insert(0,str(B/'scale_z/views'))
import bindings as b
from bindings import sha,read,W,J
import numpy as np
PROOF=b.B7/'records/replay.json'
DEPTH=b.B7/'records/depth.json'
R=W/b.B7.name
ALIGN=B.parent/'scene065_consistency_20261221/alignment.py'
def output(path,value):
    data=json.dumps(value,allow_nan=False,indent=1)+'\n'
    if path.exists():assert path.read_text()==data
    else:
        with path.open('x') as f:f.write(data)
    print(path,sha(path),path.stat().st_size,flush=True)
def contract(step):
    assert int(step) in b.FORMAL
    path=J/'scale_z'/str(step)/'eval';meta=b.verify(path,str(step),full=False)
    metric=b.HERE/'records'/('metrics_'+str(step)+'.json')
    s=read(metric)
    assert s['manifest_sha256']==sha(path/'manifest.json') and s['checkpoint']==meta['checkpoint']
    assert s['status']=='PASS' and s['step']==int(step) and s['scorer']==sha(B/'eval/metrics.py')
    assert s['source']==sha(b.HERE/'score.py')
    h=read(R/'H15/pass.json')
    assert h['ray_index']==meta['ray_index'] and h['checkpoint']==b.H15
    assert read(PROOF)['checks']['H15']==sha(R/'H15/pass.json')
    assert read(b.B7/'records/registration.json')['alignment']==sha(ALIGN)
    assert read(DEPTH)['source']==sha(b.B7/'depth.py')
    rows=[r for r in s['rows'] if r.get('px') is not None]
    assert len(rows)==48 and sum(r['usable'] for r in rows)==6359
    cert=dict(reference=meta['ray_index'],trial=meta['checkpoint'],H15=h['checkpoint'],metric=sha(metric),
              contract=sha(b.__file__),alignment=sha(ALIGN),depth=sha(DEPTH),capture=meta['source'],manifest=s['manifest_sha256'])
    return rows,[(R/'H15',h['files']),(path/'rays',meta['rays'])],s['groups'],cert
def load(step):
    rows,locations,groups,cert=contract(step);records={}
    index={r['name']:r for r in b.idx['rows']}
    omni=read(DEPTH)['units']
    for r in rows:
        k=r['name'];v=index[k]
        assert v['usable']==r['usable'] and v['actor']==r['actor']
        raw=[]
        for j in [1,v['side']]:
            file=k+f'_{j}.npz'
            assert sha(R/'ref'/file)==b.rays[file]
            with np.load(R/'ref'/file) as a:
                use=a['valid']
                assert int(a['tag'])==v['tag'] and use.sum()==r['usable']
                d={key:a[key][use] for key in ('z','beam','core','uv')}
                d['gt']=d.pop('z')
            entries=[]
            for folder,hashes in locations:
                assert sha(folder/file)==hashes[file]
                with np.load(folder/file) as a:
                    e={key:a[key][use].astype(float) for key in a.files}
                    assert all(u.shape==(use.sum(),2) and np.isfinite(u).all() for u in e.values())
                    entries.append(e)
            for key in entries[0]:d[key]=np.stack([v[key] for v in entries],axis=1)
            raw.append(d)
        assert np.array_equal(raw[0]['beam'],raw[1]['beam']) and len(np.unique(raw[0]['beam']))==r['usable']
        x={k:np.stack([p[k] for p in raw],axis=1) for k in raw[0]}
        assert np.array_equal(x['core'][:,0],x['core'][:,1])
        x['tag']=np.full(len(x['beam']),v['tag']);x['side']=np.full(len(x['beam']),v['side'])
        x['other']=x['alpha']-x['owner']-x['static']
        assert abs(x['other'].min())<.0001 and x['other'].max()<=1.001
        g=digest(x);assert g['hit'].sum(0).tolist()==[d['good'] for d in r['depth']]
        assert g['hit'][:,0].sum()==omni[k]['good'][1]
        records[k]=(r,x,omni[k]['good'][2])
    return records,groups,cert
def stack(group):
    return {k:np.concatenate([p[k] for _,p,_ in group]) for k in group[0][1]}
def digest(x,pixel=0):
    gt=x['gt'][:,:,None];tol=.15+.025*gt;out=dict(gt=gt,tol=tol)
    for s in ['','solo_']:
        a=x[s+'alpha'][:,:,:,pixel]
        diff=x[s+'z'][:,:,:,pixel]-gt
        c=a>=.5;ok=c&(abs(diff)<=tol)
        out.update({s+k:v for k,v in dict(a=a,err=diff,covered=c,ok=ok,hit=ok.all(1)).items()})
    h=out['hit'];out['lost']=h[:,0]&~h[:,1];out['gain']=h[:,1]&~h[:,0]
    return out
def mean(x):
    if not len(x):return None
    return np.round(x.mean(0),6).tolist()
def mismatch(x,g,label):
    t=1 if label=='lost' else 0
    sel=g[label];fail=sel[:,None]&~g['ok'][:,:,t]
    solo=g['solo_hit'][sel];v=g['err'][:,:,t]
    tol=g['tol'][:,:,0];covered=g['covered'][:,:,t]
    exact=np.sum([np.array([int((solo[:,0]==h).sum())]) for h in (0,1)])
    assert exact==sel.sum()
    transition=[int(((solo[:,0]==h)&(solo[:,1]==z)).sum()) for h,z in [(1,1),(1,0),(0,1),(0,0)]]
    normal=g['solo_ok'][:,:,t]&fail
    layers=np.stack([x[key][:,:,:,0] for key in ['owner','static','other']],axis=3)
    raw=np.column_stack((g['gt'][:,:,0][fail],tol[fail]))
    stats=dict(beams=int(sel.sum()),solo_pass_states=transition,core=int((sel&x['core'].all(1)).sum()),
         fail_views=int(fail.sum()),failed_by_camera=fail.sum(0).tolist(),both_cameras=int(fail.all(1).sum()),
         reason=[int(k[fail].sum()) for k in (~covered,covered&(v < -tol),covered&(v>tol))],
         alone_view_pass=int(normal.sum()),within_5cm_of_limit=int((fail&covered&(abs(v)<=tol+.05)).sum()),
         mean_gt_tol=mean(raw),solo_dz_m=mean(g['solo_err'][fail]),composed_dz_m=mean(g['err'][fail]),
         mean_solo_alpha=mean(g['solo_a'][fail]),owner_static_other_alpha=mean(layers[fail]),
         mean_abs_dz_m=mean(abs(g['err'][fail])),mean_abs_solo_dz_m=mean(abs(g['solo_err'][fail])),
         max_other_alpha_on_passing_solo=float(layers[normal,t,2].max(initial=0)))
    assert sum(transition)==sel.sum() and sum(stats['reason'])==fail.sum()
    return stats
def group_stats(group,compact=False):
    x=stack(group);v=digest(x);h=v['hit'];solo=v['solo_hit']
    px=np.array([r['px'] for r,p,_ in group],float)
    tracked=np.isfinite(px);both=tracked[:,1:3].all(1)
    cover=v['covered'].all(1);scover=v['solo_covered'].all(1)
    same=cover.all(1)&scover.all(1)
    core=x['core'].all(1)
    out=dict(n=len(h),packets=len(group),zncc=tracked.sum(0).tolist(),under2=(px<=2).sum(0).tolist(),
        matched_px=mean(px[both,1:3]),full=h.sum(0).tolist(),omni=sum(m for _,_,m in group),
        solo=solo.sum(0).tolist(),full_covered=cover.sum(0).tolist(),solo_covered=scover.sum(0).tolist(),
        solo_ok_mixed_fail=(solo&~h).sum(0).tolist(),solo_fail_mixed_ok=(h&~solo).sum(0).tolist(),
        lost=mismatch(x,v,'lost'),gain=mismatch(x,v,'gain'))
    if compact:return out
    assert np.array_equal(h.sum(0),solo.sum(0)-(solo&~h).sum(0)+(h&~solo).sum(0))
    alt=digest(x,1)
    out.update(mae_same=dict(n=int(same.sum()),full=mean(abs(v['err'][same]).mean(1)),solo=mean(abs(v['solo_err'][same]).mean(1))),
        core=dict(n=int(core.sum()),full=h[core].sum(0).tolist(),solo=solo[core].sum(0).tolist()),
        alternate_pixel=dict(full=alt['hit'].sum(0).tolist(),solo=alt['solo_hit'].sum(0).tolist()),
        unit_mean_hit_rate=mean(np.stack([digest(p)['hit'].mean(0) for r,p,_ in group])),
        threshold_sensitivity={str(round(d,2)):[((v[k+'covered']&(abs(v[k+'err'])<=v['tol']+d)).all(1)).sum(0).tolist()
                 for k in ('','solo_')] for d in (-.05,.05)},
        solo_to_full_delta=(h.sum(0)-solo.sum(0)).tolist())
    return out
def execute(step):
    records,official,cert=load(step);groups={}
    for name in list(official)+['no_a19','new_zncc','same_zncc','failed_zncc']:
        block=[z for z in records.values() if name in ('all',z[0]['actor'],z[0]['pair']) or
          (name=='no_a19' and z[0]['actor']!='a19') or
          (name=='new_zncc' and z[0]['px'][1] is None and z[0]['px'][2] is not None) or
          (name=='same_zncc' and z[0]['px'][1] is not None and z[0]['px'][2] is not None) or
          (name=='failed_zncc' and z[0]['px'][2] is None)]
        if not block:continue
        out=group_stats(block)
        if name in official:
            target=official[name]
            assert out['n']==target['rays'] and out['full']+[out['omni']]==target['good']
            assert out['zncc']==target['success'] and out['under2']==target['under2']
            assert out['lost']['beams']==target['nlost'] and out['gain']['beams']==target['nnew']
        groups[name]=out
        print(name,out['n'],out['full'],out['solo'],out['zncc'],out['under2'],out['matched_px'],flush=True)
    rows={k:dict(group_stats([p],True),px=p[0]['px']) for k,p in records.items()}
    ledger=dict(source=sha(__file__),step=int(step),hashes=cert,groups=groups,units=rows,protocol=[
        'Order is [H15, Z trial], except zncc, under2, px use [real, H15, Z trial, Omni40]. matched_px uses common successful H15, Z groups. Both directions must meet ZNCC confidence tests. Shift magnitude is not bounded by this test except search edge.',
        '48 eligible time-camera pair-actor units, 6359 beam pairs, keeping RGB registration failures. Optical Z hit requires both cameras alpha >= 0.5 and |Z - gt| <= 0.15 + 0.025 gt. Target only and mixed use the identical saved rays. Primary floor(uv+0.5), alternate floor(uv).',
        'lost and gain use composed labels. solo_pass_states partitions those same beams into [both target-only pass, only H15, only Z trial, neither]. reason = [undercovered, early, late] on the failing camera samples (not beams). Cameras [front, side].',
        'All mean statistics inside lost and gain are paired at the same failed camera samples. z errors are signed, positive farther. owner_static_other_alpha is the unnormalized full-compositing weight [target, static, other dynamic]. tiny rounding noise can be negative. Undercovered rays count as failed even if depth happens to match.',
        'Core and alternate sensitivity do not replace the primary denominator. Omni40 used all 597 training frames. S1 models held out these times.'])
    output(HERE/f'capture_{step}.json',ledger)
if __name__=='__main__':execute(sys.argv[1])
