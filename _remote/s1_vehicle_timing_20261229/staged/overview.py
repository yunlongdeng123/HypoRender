"""Pack compact, common-support observations with their source hashes for an offline review."""
import os,sys
from pathlib import Path
import numpy as np
from factor import HERE,X,R,D,K,P,Q,dirs,read,save,digest,prior,joined
def plate(k,n,collect):
    stem=str(k)+'_'+str(n)+'.json'
    src=collect(HERE/('compare_'+stem))
    tags=src['tags']
    readouts=src['metrics']
    keys=src['arms']
    hd=src['checkpoints']
    assert tags==[a+str(k).zfill(2) for a in 'LKPQ'[:n]]
    refs={x['name']:x for x in prior.HIST['rows'] if 'metrics' in x}
    assert refs.keys()==src['registration'].keys()
    pairs={}
    for key,rec in src['registration'].items():
        assert rec['rays']==refs[key]['usable']
        entry=refs[key]['metrics']
        row=[entry[h]['px'] if entry[h]['ok'] else None for h in ['real','Omni']]
        pairs[key]=row+rec['px']
    common=[v for v in pairs.values() if None not in v]
    both=dict(rows=pairs,order=['实拍','OmniRe 40K',*keys],common=len(common),
              offset=np.mean(common,axis=0).tolist(),p95=np.percentile(common,95,axis=0).tolist(),
              success=[sum(v is not None for v in col) for col in zip(*pairs.values())],
              le2=[sum(v is not None and v<=2 for v in col) for col in zip(*pairs.values())])
    assert both['success'][2:]==readouts['success'] and both['le2'][2:]==readouts['le2']
    bydir=[dirs[l] for l in keys]
    def documents(prefix):
        return [collect(d/(prefix+t+'.json')) for t,d in zip(tags[1:],bydir[1:])]
    geo=documents('stage_geometry_')
    q=[collect(d/('quality_lr.json' if k==5 else 'quality_lr_'+t+'.json')) for t,d in zip(tags[1:],bydir[1:])]
    assert all(a['checkpoints']['Omni']==q[0]['checkpoints']['Omni'] for a in q)
    for g in geo:
        assert [r['real_px'] for r in g['rows'] if 'px' in r]==[v[0] for v in pairs.values()]
    for group in src['groups']:
        for name in ('mae','rate_by_actor','rate_by_unit','id_ok'):
            if name in geo[0]['groups'][group]:
                src['groups'][group][name]=joined([g['groups'][group] for g in geo],name)
    for key in ['mae','rate_by_actor','rate_by_unit','id_ok']:
        readouts[key]=src['groups']['all'][key]
    w=documents('whole_')
    src['per_camera']={cam:{metric:joined([j['summary'][cam][metric] for j in w],'mean') for metric in ('lpips','ssim_y','psnr')} for cam in ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')}
    u=documents('overlap_')
    src['edges']={a:{key:joined([s['summary'][a] for s in u],key) for key in ('core_alpha','outside_alpha','body_covered','outside_covered')} for a in u[0]['summary']}
    src['paired_references']=both
    src['omni']={a:row['crop_lpips']['means'][2] for a,row in q[0]['summary'].items() if a in src['lpips_by_actor'] or a in ('actor_mean','all')}
    mass={}
    data={}
    for t,group,h,d in zip(tags,keys,hd,bydir):
        snap=collect(X/'audit'/('mass_'+t+'.json'))
        assert snap['checkpoint']==h and snap['arm']==group and snap['observations']==12718
        assert snap['owner_error_mean']<.0002
        for a,g in snap['actors'].items():
            new=[p for b,p in g['cohorts'].items() if int(b)>=5100]
            late=sum(p['n'] for p in new)
            late_share=sum(p['mass_share'] or 0 for p in new) if g['owner'] else None
            body={i:g[i] for i in ('n','above5','weighted_cm','median_cm','mass_above5','owner','status','visible_rows')}
            mass.setdefault(a,[]).append(dict(body,late=late,late_share=late_share))
        assert sum(v['n'] for v in snap['actors'].values())==snap['dynamic_points']
        tail_path=(K if t[0]=='L' else d)/('tail_actor_'+t+'.json')
        probe=None
        if tail_path.is_file():
            obs=collect(tail_path)
            assert obs['checkpoint']==h and obs['actor']=='a18' and obs['gaussians']==snap['actors']['a18']['n']
            assert len(obs['rows'])==6 and obs['training_only'] and obs['status']=='PASS'
            probe=obs['totals']
        else:assert k==5 and t[0] in 'LK'
        entry=dict(points=snap['dynamic_points'],owner_error=snap['owner_error_mean'],tail=probe)
        if t[0] in 'PQ':
            hist=collect(HERE/('pressure_'+t+'.json'))
            assert hist['complete'] and hist['formal'] and hist['through']==src['step']
            assert all(v['after']==snap['actors'][a]['n'] for a,v in hist['actors'].items())
            entry['erased']=hist['erased']
            entry['events']=[dict(step=e['step'],cap=e['cap'],**e['totals'],a18=e['actors']['a18'],a17=e['actors']['a17'],a3=e['actors']['a3']) for e in hist['events']]
        data[group]=entry
    src.update(mass=mass,topology=data)
    if n==4:
        m=collect(D/'plates'/str(k)/'manifest.json')
        assert [m['checkpoints'][l] for l in keys]==hd
        assert m['checkpoints']['OmniRe']==q[0]['checkpoints']['Omni']
        assert len(m['files'])==8
        src['images']=[{k:f[k] for k in ('key','kind','file','tile_width','height','order','bytes','sha')} for f in m['files']]
        ci=collect(HERE/('uncertainty_'+stem))
        assert ci['checkpoints']==hd
        src['ci']=ci['metrics']
    return src

def totals(b,key,collect):
    stage=collect(b/'records'/(key+'05.json'))
    test=collect(b/'records/test.json')
    done=collect(b/'records'/(key+'10.json'))
    assert done['matched_draws']==10000 and stage['weights']==done['checkpoints'][key+'05']['sha']
    assert test['cuda_s']>=600 and done['extensions']['cuda_s']>=600 and test['transition']==2001
    assert done['extensions']['replayed']==test['steps']==11
    cost=done['billing']
    for k in (5,10):
        assert sum(row['updates'] for row in cost if row['kind']=='formal' and row['stage']==k)==5000
    return dict(charges=cost,smoke=[test['cuda_s'],done['extensions']['cuda_s']],loss_diff=[test['loss_abs'],done['extensions']['max_loss_abs']],
                peak_mib=[stage['peak_mib'],done['archive_verified']['formal']['peak_mib']],stage5_capture=stage['physical_capture_s'],
                probe_wall=done['probe_wall_s'],checkpoint=done['checkpoints'],seed=stage['initialization'])
def run(n):
    hashes={}
    def collect(p):
        k=str(p.relative_to(R)) if p.is_relative_to(R) else str(p)
        hashes[k]=digest(p)
        return read(p)
    x={str(k):plate(k,n,collect) for k in ([5] if n==3 else [5,10])}
    if n==4:
        x['cost']={'B2':totals(P,'P',collect),'B1+B2':totals(Q,'Q',collect)}
        for k in ('5','10','5_10'):
            depth=collect(HERE/('depth_'+k+'_4.json'))
            assert depth['order']==sum([x[i]['tags'] for i in k.split('_')],[])
            x['depth_'+k]=depth['groups']
        assert x['5']['omni']==x['10']['omni']
        x['hashes']=hashes
        x['source']=digest(Path(__file__))
        save(HERE/'results.json',x)
    for k in ('5','10'):
        if k in x:
            t=x[k]
            print(k,t['metrics']['lpips_actor'],t['metrics']['rate_by_actor'],t['paired_references']['success'])
    return x
if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    run(int(sys.argv[1]))
