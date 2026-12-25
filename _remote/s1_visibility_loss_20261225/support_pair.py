"""Compare road geometry at fixed held-out returns and independently measured disocclusions.

CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B support_pair.py [--self]
--self compares the road baseline with itself, verifies the old reveal counts and writes nothing.
Without --self, only records/support_pair.json is published.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
from pathlib import Path
import sys
import cv2
import numpy as np
from four import viewsets,m,R,REC
cv2.setNumThreads(1)
PINS={
    m.REC/'reveal.json':'56e89c8b14bc5c9e397e58a626fd1f16be493fade58f171cabd5492f23924e9e',
    m.REC/'pre.json':'052d6ae541c61c38be29280856ba7e92cdc73b3159a0144fcaf8dda340640bea',
    m.REC/'p01.json':'9efdc1ebea5fea86848284196c35171c402bc5705dfd5646079a93f81e306a3c',
    m.HERE/'reveal.py':'6dc76c37e00e962e707c1d5c6030ac0c3a4215cc1ea9816840412f42e11e4e5c',
    m.HERE/'measure.py':'0c14c756ee94bb66f26c21febe91f371d57e410c1c75674f217bdb5f6f8ed5a3',
    m.W/'S1_full_scene_retrain_20261206/prepared/views.json':'193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4',
}
METHODS=('road','visibility')
LAYERS={'static':('static_alpha','static_z'),'delete':('delete_alpha','delete_z'),'keep':('alpha','depth')}
SELECTIONS={
    'conflict':'Held-out visible road inside the a3 box, same LiDAR samples as four.py.',
    'ordinary':'Held-out visible road outside all labelled foreground boxes. Different range distribution.',
    'confirmed':'Subset of conflict with repeated training-road returns agreeing with the held-out optical Z.',
    'behind':'Held-out a3 LiDAR return in eroded car core, with repeated training-road support behind it. No rendered selection.',
    'legacy':'Previous reveal cohort selected by road-baseline a3 mass and depth, kept fixed for both methods.',
}
def tol(z):return .15+.025*z
def count(a):return int(np.count_nonzero(a))
def rate(n,d):return float(n/d) if d else None

def project(xyz,raws,i,v):
    # Exact projection/consensus rule from reveal.py. Read the frozen world file directly:
    # do not start the original dataset builder or open a CUDA context.
    C=np.asarray(v['T_source_world_from_camera']);K=np.asarray(v['K'])
    q=(xyz-C[:3,3])@C[:3,:3]
    z=q[:,2]
    x,y=np.floor((q@K.T)[:,:2]/np.maximum(.1,z)[:,None]).astype(int).T
    ids=np.where((x>=0)&(y>=0)&(x<480)&(y<320)&(z>1)&(z<65)&(abs(raws-i)>=5))[0]
    key=y[ids]*480+x[ids]
    order=np.lexsort((z[ids],raws[ids],key));key=key[order];idx=ids[order]
    unique=np.r_[True,(np.diff(key)!=0)|(np.diff(raws[idx])!=0)]
    key=key[unique];idx=idx[unique]
    near=np.full(320*480,1e5)
    np.minimum.at(near,key,z[idx])
    good=z[idx]<=near[key]+.15+.025*near[key]
    total=np.bincount(key[good],minlength=len(near))
    low=np.full(len(near),199);high=np.zeros(len(near))
    np.minimum.at(low,key[good],raws[idx[good]])
    np.maximum.at(high,key[good],raws[idx[good]])
    return ((total>=2)&(high-low>=5)).reshape(320,480),near.reshape(320,480)

def historical(d,mask,z):
    dz=d['delete_z'][mask]-z[mask]
    return dict(n=count(mask),low=count(d['delete_alpha'][mask]<.5),
        weak=count(d['delete_alpha'][mask]<.1),dynamic=count(d['delete_vehicles'][mask]>=.1),
        supported=count((d['delete_alpha'][mask]>=.5)&(abs(dz)<=tol(z[mask]))))

def select(d,obs,z0,prior):
    core=cv2.erode(((d['o']==4)&np.isin(d['sem'],range(13,19))&d['valid']).astype('B'),np.ones((5,5),'B'))>0
    legacy=core&obs&(d['a3']>=.5)&(z0>d['a3z']+.15+.025*d['a3z'])
    control=obs&d['safe']&(d['o']==0)&(d['a3']<.01)
    assert count(core)==prior['core'] and historical(d,legacy,z0)==prior['reveal']
    assert historical(d,control,z0)==prior['control']
    x,y,z,owner,beam=d['rays'].T
    x=x.astype(int);y=y.astype(int)
    assert len(np.unique(x+480*y))==len(x)
    assert np.all(z>0)
    conflict=d['added'][y,x]&(owner==0)
    ordinary=d['safe'][y,x]&(d['o'][y,x]==0)&(owner==0)
    vehicle=core[y,x]&(owner==4)
    repeated=obs[y,x]
    z1=z0[y,x]
    confirmed=conflict&repeated&(abs(z-z1)<=tol(z))
    behind=vehicle&repeated&(z1>z+tol(z))
    assert not np.any(conflict&ordinary)
    groups={key:(y[mask],x[mask],target[mask]) for key,mask,target in [
        ('conflict',conflict,z),('ordinary',ordinary,z),('confirmed',confirmed,z),('behind',behind,z1)]}
    groups['legacy']=(*np.where(legacy),z0[legacy])
    return groups,dict(conflict=count(conflict),repeated=count(conflict&repeated),confirmed=count(confirmed),
        vehicle=count(vehicle),vehicle_repeated=count(vehicle&repeated),behind=count(behind),
        confirmed_error=m.summary(abs(z-z1)[conflict&repeated]))

def metrics(views,indices,hidden):
    y,x,z=indices
    data=dict(z=z,dynamic=np.stack([d['delete_vehicles'][y,x] for d in views]))
    for layer,(alpha,depth) in LAYERS.items():
        if hidden and layer=='keep':continue
        data[layer+'_a']=np.stack([d[alpha][y,x] for d in views])
        data[layer+'_dz']=np.stack([d[depth][y,x]-z for d in views])
    assert all(np.isfinite(v).all() for v in data.values())
    return data

def outcome(a,dz,t):
    high=a>=.5
    valid=a>=.1
    close=abs(dz)<=t
    # Five exhaustive classes, with low-opacity but correctly located mass kept separate.
    groups=[~valid,valid&~high&close,valid&~high&~close,high&close,high&~close]
    assert np.all(np.sum(groups,axis=0)==1)
    weak,thin_ok,thin_bad,strong_ok,strong_bad=map(count,groups)
    return dict(weak=weak,thin_ok=thin_ok,thin_bad=thin_bad,strong_ok=strong_ok,strong_bad=strong_bad,
        depth_ok=thin_ok+strong_ok,depth_bad=thin_bad+strong_bad,
        early=count(valid&(dz< -t)),late=count(valid&(dz>t)),
        alpha_coverage=rate(count(high),len(a)),support_rate=rate(strong_ok,len(a)),
        valid_depth_rate=rate(thin_ok+strong_ok,count(valid)),
        valid_mae_m=float(abs(dz[valid]).mean()) if valid.any() else None)

def compare(data,short=False):
    z=data['z'];t=tol(z)
    result=dict(n=len(z))
    if not short:result.update(depth_m=m.summary(z))
    for layer in LAYERS:
        if layer+'_a' not in data:continue
        a=data[layer+'_a'];dz=data[layer+'_dz']
        valid=(a>=.1).all(0)
        good=(a>=.5)&(abs(dz)<=t)
        common=(a>=.5).all(0)
        rows={}
        for j,name in enumerate(METHODS):
            q=outcome(a[j],dz[j],t)
            if not short:
                q.update(shared_mae_m=m.summary(abs(dz[j,valid])),shared_high_mae_m=m.summary(abs(dz[j,common])))
            rows[name]=q
        lost=count(good[0]&~good[1]);gained=count(good[1]&~good[0])
        assert rows['visibility']['strong_ok']-rows['road']['strong_ok']==gained-lost
        rows.update(lost=lost,gained=gained,valid_both=count(valid),high_both=count(common))
        result[layer]=rows
    for j,name in enumerate(METHODS):
        # Dynamic alternatives may still occlude the road even after removing a3.
        dynamic=data['dynamic'][j]>=.1
        detail=dict(other_vehicle=count(dynamic))
        if 'keep_a' in data:
            def ok(layer):return (data[layer+'_a'][j]>=.5)&(abs(data[layer+'_dz'][j])<=t)
            detail.update(delete_rescued=count(~ok('keep')&ok('delete')),
                static_ok_delete_failed=count(ok('static')&~ok('delete')))
        result[name]=detail
    return result

def cohort(parts):
    data={k:np.concatenate([p[k] for p in parts],axis=-1) for k in parts[0]}
    return compare(data)

def compact(data):
    r=compare(data,True)
    def pack(q):return {k:q[k] for k in ('weak','thin_ok','strong_ok','depth_bad','valid_mae_m')}
    return dict(n=r['n'],**{k:{name:pack(r[k][name]) for name in METHODS} for k in LAYERS if k in r})

def run(selftest):
    for p,h in PINS.items():assert m.sha(p)==h,p
    path=m.H/'world_support.npz'
    previous=m.read(m.REC/'reveal.json')
    assert m.sha(path)==previous['source']
    with np.load(path,allow_pickle=False) as f:
        xyz=f['xyz'];raws=f['raws']
    assert len(raws)==len(xyz)==previous['count'] and xyz.shape[1]==3
    assert set(map(int,np.unique(raws)))=={i for i in range(199) if i%5!=4}
    if selftest:
        prep=m.read(m.REC/'pre.json')
        logs=[m.read(m.REC/'p01.json')]*2
    else:
        prep,logs=viewsets()
        assert logs[0]['checkpoint']!=logs[1]['checkpoint']
        assert m.read(R/'job/complete.json')['training_updates']==5000
    assert logs[0]['checkpoint']==m.PIN
    calibration=next(p for p in PINS if p.name=='views.json')
    views={(v['raw'],v['camera']):v for v in m.read(calibration)}
    old_rows={(r['raw'],r['k']):r for r in previous['rows']}
    rows=[];sets={}
    for i,k in m.pairs('probe'):
        if k==2:continue
        key=f'{i:03}_{k}'
        v=views[i,m.CAM[k]]
        assert i%5==4 and not v['train'] and (v['H'],v['W'])==(320,480)
        for log in logs:
            r=log['views'][key]
            assert r['camera_time']==v['model_timestamp'] and r['roster']==prep['views'][key]['world']
            assert r['delete_a3_max']==0 and r['other_masks_match']
        pair=[m.load(i,k,prep,[log]) for log in logs]
        for field in ('rays','sem','valid','added','safe','o'):
            assert np.array_equal(pair[0][field],pair[1][field])
        obs,z0=project(xyz,raws,i,v)
        groups,support=select(pair[0],obs,z0,old_rows[i,k])
        scores={name:metrics(pair,idx,name in ('legacy','behind')) for name,idx in groups.items()}
        sets[i,k]=scores
        rows.append(dict(raw=i,camera=m.CAM[k],k=k,observations=support,
            regions={name:compact(d) for name,d in scores.items()}))
    assert set(sets)==set(old_rows)
    summary={}
    for label,times,cams in [('four',m.FOUR,[1,3]),('front',m.FOUR,[1]),('right',m.FOUR,[3]),('late',m.LATE,[3])]:
        sub=[v for (i,k),v in sets.items() if i in times and k in cams]
        summary[label]={name:cohort([s[name] for s in sub]) for name in SELECTIONS}
        d=summary[label]
        ref=m.read(m.REC/'comparison.json')['summary']['p01'][label]
        assert d['conflict']['n']==ref['n']
        for mode in ('static','delete'):
            if selftest:
                for region in d.values():
                    assert region[mode]['road']==region[mode]['visibility']
                    assert region[mode]['lost']==region[mode]['gained']==0
        for name in ('conflict','confirmed','behind','legacy'):
            block=d[name]
            layer='delete' if name in ('legacy','behind') else 'static'
            print(label,name,block['n'],layer,[block[layer][j]['strong_ok'] for j in METHODS],
                'bad_z',[block[layer][j]['depth_bad'] for j in METHODS],
                'thin_ok',[block[layer][j]['thin_ok'] for j in METHODS],flush=True)
    out=dict(schema=1,source=m.sha(Path(__file__)),checkpoints=[log['checkpoint'] for log in logs],
        inputs={str(p):h for p,h in PINS.items()},road_cache=dict(sha256=previous['source'],points=len(raws),train_raws=160),
        groups=SELECTIONS,definitions=dict(unit='pooled pixels per held-out view, not independent 3D points',
            tolerance='absolute optical Z error <= 0.15 + 0.025 * reference z in metres',
            support='strong_ok requires alpha >= .5 and matching depth. thin_ok requires .1 <= alpha < .5 and matching depth.',
            weak='alpha < .1, excluded from depth-only statistics. depth_bad pools thin_bad and strong_bad.',
            paired='shared_mae_m uses alpha >= .1 in both, shared_high_mae_m >= .5 in both. lost and gained use strong_ok.',
            witness='At least two source training times >=5 raws apart, >=5 raws away from target. Closest returns agree within tolerance.',
            behind='Source support farther than held-out actor LiDAR Z plus tolerance. Not observed post-edit ground truth.',
            other_vehicle='Remaining actor mass >= .1 in the deleted render, reported separately. No RGB against the original car.',
            control='ordinary returns have different distance and viewing angle. Compare methods within each mask only.'),
        rows=rows,summary=summary)
    if selftest:
        print('SELF PASS, all 13 reveal & control counts reproduced, no files written')
    else:
        out['new_audit_sha256']=m.sha(R/'audit/complete.json')
        dst=REC/'support_pair.json'
        m.save(dst,out)
        assert m.read(dst)==out
        print(dst,m.sha(dst))
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--self'])
    run(bool(sys.argv[1:]))

