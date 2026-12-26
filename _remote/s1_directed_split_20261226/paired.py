"""Compare a frozen actor split with the original 5K on exactly the same rays.

--self replays the reference twice, checks its scores and the rejection gate, writes nothing.
--quick prints only the JSON decision. Any completed comparison exits 0, including a
scientific rejection. A caller must read "pass" before scheduling the short clip.
"""
import argparse
import json
import os
from pathlib import Path
import sys

for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
assert __debug__
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'s1_a3_visibility_20261225'))
import measure as m
import compare as c
import numpy as np
m.cv2.setNumThreads(1)
ROOT=m.W/HERE.name
FILES={
    m.REC/'pre.json':'052d6ae541c61c38be29280856ba7e92cdc73b3159a0144fcaf8dda340640bea',
    m.REC/'p01.json':'9efdc1ebea5fea86848284196c35171c402bc5705dfd5646079a93f81e306a3c',
    m.REC/'comparison.json':'a39dd044d53360a58c526cbbb07d015ebbf8977a60cab34cda3c90e06ef67205',
    Path(m.__file__):'0c14c756ee94bb66f26c21febe91f371d57e410c1c75674f217bdb5f6f8ed5a3',
    Path(c.__file__):'43c4ff5b3a04b2e7fe3861e2f543a729214796cf3e7c4d8a2a138b1e7471f0f2'}
METHODS=('road','split')
GROUPS={'four':(m.FOUR,[1,3]),'front':(m.FOUR,[1]),'right':(m.FOUR,[3]),'late':(m.LATE,[3])}
def count(x):
    return int(np.count_nonzero(x))

def inputs(test):
    for f,h in FILES.items():
        assert m.sha(f)==h,f
    base=m.read(m.REC/'pre.json')
    old=m.read(m.REC/'p01.json')
    target=m.REC/'p01.json' if test else ROOT/'probe/complete.json'
    trial=m.read(target)
    expected={f'{i:03}_{k}' for i,k in m.pairs('probe')}
    for log in (old,trial):
        assert log['checkpoint']==m.PIN and log['inputs']==FILES[m.REC/'pre.json']
        assert set(log['views'])==expected and log.get('updates',0)==0
        assert log.get('stage','probe')=='probe'
    for key,x in old['views'].items():
        y=trial['views'][key]
        for field in ('raw','k','roster','scale','camera_time'):
            assert x[field]==y[field],(key,field)
        assert x['roster']==base['views'][key]['world']
        assert x['camera_time']==base['views'][key]['time']
        assert np.allclose(x['bin_edges_m'],y['bin_edges_m'],rtol=0,atol=1e-5)
    # Only the fixed output directory can be used for this comparison.
    if not test:
        trial['tag']=str(target.parent)
    return base,[old,trial],m.sha(target)

def layer_compare(a,b,fields):
    out={}
    for k in fields:
        x,y=a[k],b[k]
        assert x.shape==y.shape and x.dtype==y.dtype
        d=np.abs(x.astype('f')-y.astype('f'))
        changed=np.any(d!=0,axis=2) if d.ndim==3 else d!=0
        # Identity masks and RGB must be equal. Floating auxiliary channels may
        # differ only at the roundoff scale, with every pixel compared.
        exact=x.dtype.kind!='f'
        ok=not changed.any() if exact else np.allclose(x,y,rtol=1.e-6,atol=1.e-6)
        out[k]=dict(max=float(d.max()),mae=float(d.mean(dtype='d')),changed=count(changed),ok=bool(ok))
    return out

def invariants(a,b,old,new,k):
    row=dict(delete=layer_compare(a,b,['delete','delete_z','delete_alpha','delete_id','delete_vehicles']),
        static=layer_compare(a,b,['static','static_z','static_alpha']),
        keep=layer_compare(a,b,['keep']),
        zero_delete=new['delete_a3_max']==0,other_masks=bool(new['other_masks_match']),
        shadow_only=bool(new['shadow_only_geometry_equal']),
        nonempty=new['active']>0,mass_closure=new['mass_closure_max']<5.e-5,
        pose_translation_delta=abs(new['pose_residual_m']-old['pose_residual_m']),
        pose_rotation_delta=abs(new['pose_residual_deg']-old['pose_residual_deg']))
    if k==2:
        row['left']=layer_compare(a,b,['keep','mute','depth','keep_id','alpha'])
        row['left_empty']=bool(not b['a3'].any() and np.array_equal(b['keep'],b['delete']))
    return row

def road_pair(a,b):
    x,y,z,owner,_=a['rays'].T
    x=x.astype(int);y=y.astype(int)
    use=a['added'][y,x]&(owner==0)
    x=x[use];y=y[use];z=z[use]
    assert len(z)>0 and len(np.unique(x+480*y))==len(x)
    tol=.15+.025*z
    def sample(d):
        error=d['depth'][y,x]-z
        se=d['static_z'][y,x]-z
        return np.stack((d['front_lower'][use]>=.5,abs(error),abs(error)<=tol,
            (se < -tol)&(d['static_alpha'][y,x]>=.1),abs(se),abs(d['delete_z'][y,x]-z)))
    return np.stack((sample(a),sample(b)))

def transitions(samples):
    data=np.concatenate(samples,axis=2)
    was,now=data[:,0].astype(bool)
    fixed=was&~now
    out=dict(n=len(was),fixed=count(fixed),new=count(~was&now),persistent=count(was&now),freed_by_method={})
    for j,tag in enumerate(METHODS):
        _,err,good,early,static,deleted=data[j][:,fixed]
        out['freed_by_method'][tag]=dict(good_depth=count(good),near_static=count(early),
            composite_mae=float(err.mean()) if len(err) else None,
            static_mae=float(static.mean()) if len(static) else None,
            deleted_mae=float(deleted.mean()) if len(deleted) else None)
    return out

def body(observation):
    u,v,z,beam=observation['common'].T
    u=u.astype(int);v=v.astype(int)
    return np.stack((beam,observation['a3'][v,u],observation['a3z'][v,u]-z,.15+.025*z))

def joint_depth(q):
    # method, camera, attribute, sample
    assert np.all(q[:,:,0]==q[0,0,0])
    hit=(q[:,:,1]>=.5).all(axis=1)
    close=hit&(abs(q[:,:,2])<=q[:,:,3]).all(axis=1)
    common=hit.all(axis=0)
    out=dict(points=len(common),retained=count(common),lost=count(hit[0]&~hit[1]),gained=count(~hit[0]&hit[1]),
        close_lost=count(close[0]&~close[1]),close_gained=count(~close[0]&close[1]),depth={})
    for tag,row in zip(METHODS,q):
        f,r=row[:,2][:,common]
        out['depth'][tag]=dict(front=m.summary(abs(f)),right=m.summary(abs(r)),residual=m.summary(abs(f-r)))
    return out

def score_matches(rows):
    if all(x[k]['matched'] for x in rows for k in ('front','right')):
        return c.scores(rows)
    # Missing an entire vehicle must reject cleanly, not crash the controller.
    out={k:sum(x[k] for x in rows) for k in ('n','both','one','neither','close_both')}
    for k in ('front','right'):
        hits=sum(x[k]['matched'] for x in rows)
        out[k]=dict(n=out['n'],matched=hits,close=sum(x[k]['close'] for x in rows),
            matched_depth_mae=sum(x[k]['matched']*x[k]['pose_z']['mean'] for x in rows if x[k]['matched'])/hits if hits else None)
    return out
def gate(result):
    a,b=[result['summary'][k] for k in METHODS]
    old,new=[result['matched'][k] for k in METHODS]
    depth=[result['depth'][k]['residual'] for k in METHODS]
    checks={'strong_four':b['four']['strong']<a['four']['strong'],
            'strong_late':b['late']['strong']<a['late']['strong'],
            'both':new['both']>=old['both'],
            'close_both':new['close_both']>=old['close_both'],
            'joint_depth':bool(all(depth) and depth[1]['mean']<=1.01*depth[0]['mean']),
            'other_hits':all(b[k]['other_hits']<=a[k]['other_hits'] for k in ('four','late'))}
    rows=result['invariants']
    for field in ('delete','static','left'):
        checks[field]=all(r['ok'] for d in rows.values() for r in d.get(field,{}).values())
    checks['isolated']=all(d.get('left_empty',True) and d['zero_delete'] and d['other_masks']
        and d['shadow_only'] and d['nonempty'] and d['mass_closure'] for d in rows.values())
    failed=[k for k,v in checks.items() if not v]
    return {'pass':not failed,'failed':failed,'checks':checks,
        'strong_four':[a['four']['strong'],b['four']['strong']],
        'strong_late':[a['late']['strong'],b['late']['strong']],
        'both':[old['both'],new['both']],'close_both':[old['close_both'],new['close_both']],
        'joint_residual_m':[v['mean'] if v else None for v in depth]}

def run(test):
    base,logs,target_digest=inputs(test)
    records={t:{} for t in METHODS}
    pairs={t:[] for t in METHODS}
    shared=[];checks={};roads={};all_body=[]
    for raw in m.FOUR+m.LATE:
        cams=[3] if raw in m.LATE else [1,3,2]
        by_camera={}
        for k in cams:
            key=f'{raw:03}_{k}'
            a,b=[m.load(raw,k,base,[log]) for log in logs]
            assert set(a)==set(b)
            for name,val in b.items():
                assert val.shape==a[name].shape and val.dtype==a[name].dtype
                if val.dtype.kind=='f':assert np.isfinite(val).all(),(key,name)
            for field in ('gt','valid','o','sem','common','rays','safe','added'):
                assert np.array_equal(a[field],b[field]),(key,field)
            checks[key]=invariants(a,b,logs[0]['views'][key],logs[1]['views'][key],k)
            if k==2:continue
            by_camera[k]=[a,b]
            roads[raw,k]=road_pair(a,b)
            for tag,d in zip(METHODS,(a,b)):
                row=c.collect(d,raw,k)
                other=d['valid']&np.isin(d['sem'],range(13,19))&np.isin(d['o'],[2,3,8,10,11,12,13,14,18,19,20,21,23,24,26])
                assert count(other)==row['other_rgb_n']
                row['other_mae']=abs(d['keep'][other].astype('f')-d['gt'][other]).mean(1)
                records[tag][raw,k]=row
        if raw in m.FOUR:
            joint=[]
            for j,tag in enumerate(METHODS):
                d=[by_camera[k][j] for k in (1,3)]
                pairs[tag].append(m.match(raw,d))
                joint.append(np.stack([body(x) for x in d]))
            q=np.stack(joint)
            all_body.append(q)
            shared.append(dict(raw=raw,**joint_depth(q)))
    union=joint_depth(np.concatenate(all_body,axis=-1))
    transitions_by_time={f'{i:03}_{k}':transitions([x]) for (i,k),x in roads.items()}
    summaries={t:{} for t in METHODS}
    grouped={}
    for name,(times,cams) in GROUPS.items():
        keys=[key for key in roads if key[0] in times and key[1] in cams]
        grouped[name]=transitions([roads[key] for key in keys])
        for tag in METHODS:
            rows=[records[tag][key] for key in keys]
            group=c.summarize(rows)
            group['other_mae']=m.summary(np.concatenate([r['other_mae'] for r in rows]))
            summaries[tag][name]=group
    matched={t:score_matches(v) for t,v in pairs.items()}
    expected=m.read(m.REC/'comparison.json')
    for key,reference in expected['summary']['p01'].items():
        actual=summaries['road'][key]
        for field in ('n','strong','weak','core_low','other_n','other_hits','other_rgb_n','outside','vehicle_core'):
            assert actual[field]==reference[field],(key,field)
        for field in ('road_depth','road_deleted_depth','core_rgb'):
            assert abs(actual[field]['mean']-reference[field]['mean'])<1.e-7
    assert matched['road']==expected['matched']['p01']
    assert matched['road']['both']==965 and matched['road']['close_both']==522
    assert [summaries['road'][k]['strong'] for k in ['four','late']]==[145,2636]
    for name,v in grouped.items():
        assert v['persistent']+v['fixed']==summaries['road'][name]['strong']
        assert v['persistent']+v['new']==summaries['split'][name]['strong']
    assert union['points']==969
    assert union['close_gained']-union['close_lost']==matched['split']['close_both']-matched['road']['close_both']
    result=dict(checkpoint=m.PIN,methods=METHODS,held=m.FOUR,late=m.LATE,inputs=logs[0]['inputs'],
        score_sha=m.sha(Path(__file__)),previous_sha=FILES[m.REC/'comparison.json'],
        source=[v['source'] for v in logs],manifest_sha256=[FILES[m.REC/'p01.json'],target_digest],
        definitions=dict(road='Held-out measured static road samples inside the a3 region. Each view contributes its own rays.',
            strong='Conservative lower bound on a3 mass in front of measured road >= 0.5.',
            common='Common beam and a3 mass >= 0.5 in both cameras and both variants.',
            close='Each camera absolute a3 optical Z error <= 0.15 m + 2.5% of measured Z.',
            residual='Absolute difference between front and right signed optical Z errors, in metres. Mean on the common intersection.',
            joint_gate='No more than 1% relative increase in mean residual. Retain coverage and close count separately.',
            invariant='RGB and labels exact. Float maps checked pixelwise with rtol=atol=1e-6.',
            frame_rgb='0..255. Per-pixel channel MAE against original view. Deletion RGB compared to baseline deletion only.',
            scope='A passing result allows short-clip review only. It is not a full sequence acceptance.'),
        summary=summaries,rows={t:[c.compact(x) for x in v.values()] for t,v in records.items()},
        matched=matched,by_raw=pairs,depth=union['depth'],shared=shared,
        pooled={k:v for k,v in union.items() if k!='depth'},transitions=grouped,per_view=transitions_by_time,
        invariants=checks,unchanged_left=all(r.get('left_empty',True) and all(x['ok'] for x in r.get('left',{}).values()) for r in checks.values()))
    result['gate']=gate(result)
    # Health checks for the exact "no change" control. It must not advance.
    if test:
        assert summaries['road']==summaries['split'] and matched['road']==matched['split']
        assert result['depth']['road']==result['depth']['split']
        assert result['gate']['failed']==['strong_four','strong_late']
        assert all(not d['fixed'] and not d['new'] for d in grouped.values())
        json.dumps(result,allow_nan=False)
    else:
        dst=HERE/'records/paired.json'
        m.save(dst,result)
        assert m.read(dst)==json.loads(json.dumps(result,allow_nan=False))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self',action='store_true')
    p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    out=run(args.self)
    if not args.quick:
        if args.self:print('SELF PASS. Both variants are the baseline. No result file was written.')
        for t in METHODS:
            for key,d in out['summary'][t].items():
                print(t,key,d['strong'],d['n'],d['road_depth']['mean'],d['core_rgb']['mean'],d['other_hits'])
    print(json.dumps(dict(self_test=args.self,**out['gate']),allow_nan=False),flush=True)

