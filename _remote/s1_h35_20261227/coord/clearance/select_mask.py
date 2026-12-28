"""Frozen-render candidates for world Z. No removal, optimizer, evaluation labels or held RGB.
CUDA_VISIBLE_DEVICES='' /root/autodl-tmp/envs/drivingeditor/bin/python -Bu coord/clearance/select_mask.py Z05
"""
from training_cache import *
import argparse
VALID={f'Z{i:02}':i*1000 for i in [5,10,15,20,25,30,35]}
def archive(tag,provided=None):
    step=VALID[tag]
    run=J/'coord/trials/z1/job/formal_SH' if step==5000 else J/'scale_z'/str(step)/'run'
    standard=run/f'complete_{step:06}.pt'
    path=provided if provided is not None else standard
    assert path.is_absolute() and path.name==standard.name
    st=checkpoint(path,step,'SH',R1,extra=True)
    expected='90257e3df873db8dd7dc57d307d13f4f5da877183b05f63dfcb0ec65e98a5fd3' if step==5000 else read(run/'verified_z.json')['sha256']
    assert st['digest']==expected and not st['smoke']
    assert np.all(np.diff(st['uid'])>0) and np.isfinite(st['xyz']).all() and np.isfinite(st['sd']).all()
    return st
def projected(pack,ids):
    # Project raw-time returns only. Any road/pole-like semantic vote adds protection.
    m=np.zeros(len(pack['xyz']),bool)
    for i in np.unique(pack['raw'][ids]):
        assert i in TRAIN
        j=ids[pack['raw'][ids]==i]
        pos=pack['xyz'][j]+anchor
        for c in cams:
            row=tr[i,c]
            P=np.array(row['T_source_world_from_camera'])
            a=(pos-P[:3,3])@P[:3,:3]@np.array(row['K']).T
            x,y=np.floor(.5+a[:,:2]/np.maximum(a[:,2:],1.e-7)).astype(int).T
            valid=(a[:,2]>.2)&(x>=0)&(x<480)&(y>=0)&(y<320)
            if valid.any():
                assert sha(row['semantic'])==row['input_sha256']['semantic']
                v=np.load(row['semantic'])[y[valid],x[valid]]
                m[j[valid]]|=np.isin(v,[0,1,5,6,7])
    return m
def protect(x,sig,pack):
    pts=pack['xyz'].astype(float)
    margin=.0001
    rad=.15+3*sig+margin
    col=.12+2*sig+margin
    sphere=cKDTree(pts).query(x)[0]
    with np.load(R1/'cache/road_map.npz') as f:road=world(f['xyz'])-anchor
    ds=[cKDTree(v).query(x)[0] for v in (road,pack['road'],pack['pole'])]
    pole_xy=cKDTree(pack['pole'][:,:2]).query(x[:,:2])[0]
    veto=dict(too_wide=sig>.50,any_direct=sphere<=.15+margin,any_sphere=sphere<=rad,road_map=ds[0]<=rad,
        road_surface=ds[1]<=rad,pole_surface=ds[2]<=rad,pole_column=pole_xy<=col)
    conflict=cKDTree(pts/[1.,1.,3.]).query_ball_point(x/[1.,1.,3.],np.minimum(col,1.121))
    votes=np.array([len(v) for v in conflict],int)
    ids=np.concatenate([np.array(v,int) for v in conflict]) if len(conflict) else np.empty(0,int)
    flags=projected(pack,np.unique(ids))
    center=np.repeat(np.arange(len(x)),votes)
    def count(f):return np.bincount(center[f],minlength=len(x))
    upper=pts[ids,2]>=x[center,2]-.30
    mobile=pack['mobile'][ids]
    sem=flags[ids]
    veto.update(column_unassigned=count(~mobile)>0,column_higher=count(upper)>0,column_semantic=count(sem)>0)
    # A column is released only if every return belongs to a measured moving vehicle,
    # lies sufficiently below this centre, and no road, sidewalk or pole semantic vote applies.
    blocked=np.logical_or.reduce(list(veto.values()))
    safe=~blocked
    assert not (safe[center]&(~mobile|sem|upper)).any()
    assert np.all(sphere[safe]>rad[safe]) and np.all(pole_xy[safe]>col[safe])
    assert np.all(.5+rad[safe]<2.16) and np.all(.5+col[safe]<2.16)
    detail=dict(nearest=sphere,nearest_road=ds[0],nearest_seed_road=ds[1],nearest_seed_pole=ds[2],pole_xy=pole_xy,votes=votes)
    return safe,veto,detail
def run(tag,path):
    root=ROOT/tag
    pack,cache=records()
    st=archive(tag,path)
    x=world(st['xyz'])-anchor
    d,j=cKDTree(xyz0).query(x,distance_upper_bound=.500001)
    idx=np.where(d<=.5)[0]
    uid=st['uid'][idx].astype('<i8')
    sd=np.exp(st['sd'][idx])/fac
    assert np.all(sd>0) and np.isfinite(sd).all()
    keep,veto,detail=protect(x[idx],sd.max(1),pack)
    selected=uid[keep]
    assert selected.ndim==1 and np.all(np.diff(selected)>0)
    counts={k:int(v.sum()) for k,v in veto.items()}
    aux=root/'probes.npz'
    array(aux,uid=uid,xyz=st['xyz'][idx],sd=sd,rotation=st['q'][idx],op=expit(st['op'][idx]),source=st['lineage'][idx],
        distance=d[idx],camera_idx=j[idx],candidate=keep,**veto,**detail)
    p=root/'mask.npz'
    array(p,uid=selected)
    with np.load(p,allow_pickle=False) as z:
        assert z.files==['uid'] and z['uid'].dtype==np.int64 and np.array_equal(z['uid'],selected)
    heldout_free=dict(status='PASS',tag=tag,checkpoint=st['digest'],step=st['step'],source=sha(__file__),
        helper=sha(HOME/'training_cache.py'),cache=sha(CACHE/'manifest.json'),training_raws=TRAIN,cameras=list(cams),
        centres=len(xyz0),returns=cache['counts'],radius=.5,n_static=len(x),candidates=len(idx),protected=int((~keep).sum()),
        selected=len(selected),veto_overlap_counts=counts,disposition=dict(column_present=int((detail['votes']>0).sum()),
        relaxed_column=int((keep&(detail['votes']>0)).sum()),without_column=int((keep&(detail['votes']==0)).sum())),
        max_sigma_m=pct(sd[keep].max(1)),distance_m=pct(d[idx][keep]),nearest_return_m=pct(detail['nearest'][keep]),
        uid_sha256=digest(selected),mask_sha256=sha(p),aux_sha256=sha(aux),mask=str(p),aux=str(aux),
        policy=['Only frozen-render suppression of the listed static UIDs for this exact checkpoint. Never remove an initial seed, lineage, dynamic object or persistent state. Empty set means no action.',
        'Training times only. 0.5 m union of three physical camera centres. No use of held-out images, failure packets or target UID lists for selection.',
        'Protect when any of five dual returns, the training road map, road seeds or pole seeds lie within 0.15+3 sigma metres, or a pole is within 0.12+2 sigma in XY. Sigma=max spatial scale, >0.5 m protected. Distance margin +0.1 mm.',
        'Column radius 0.12+2 sigma with vertical distance divided by 3. Protect any endpoint unless it is >30 cm below centre AND inside a measured vehicle box enlarged 15 cm AND outside competing boxes AND has no road, sidewalk or pole/sign/light semantic projection. A moving track needs >=3 distinct training times with >=3 returns and >=3 m measured XY span.',
        'The column release never overrides direct sphere or surface protection. Absence of a support conflict is not a multi-baseline free-space proof.'])
    dump(root/'manifest.json',heldout_free)
    dump(HOME/(tag+'_mask.json'),heldout_free)
    print('PASS',tag,len(idx),len(selected),counts,sha(p),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=VALID)
    p.add_argument('--checkpoint',type=Path)
    a=p.parse_args();run(a.tag,a.checkpoint)

