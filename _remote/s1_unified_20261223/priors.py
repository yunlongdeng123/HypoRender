"""Reproject scene-065 road and linked vehicle shadows to the new front camera.

Adapted from joint_layers_shadow_20261129/ops/prepare_cpu.py and
shadow_takeover_20261201/ops/{prepare_domain_points,prepare_spatial_material}.py.
The public clock is seconds. Model world coordinates are uniformly scaled.
The training method uses the domain variant. Handoff material samples remain
separate, with temporal references distinguished from spatial assumptions.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'

import hashlib
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

cv2.setNumThreads(1)
W = Path('/root/autodl-tmp/_wsjob')
B = W/'S1_front3_vehicle_box_only_20261210'
D = W/'s1_unified_20261223'
CACHE = D/'runtime/cache'
TRAIN = [r for r in range(199) if r%5 != 4]
H,WID = 320,480
Y,X = np.mgrid[:H,:WID]
PIX = np.column_stack([X.ravel(),Y.ravel(),np.ones(X.size)])
LIGHT_GRID = [(a,b) for a in (-2.,0.,2.) for b in (-2.,0.,2.)]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    with np.load(p,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def put(name,**arrays):
    p=CACHE/name
    assert p.parent.resolve().is_relative_to(CACHE.resolve()) and not p.is_symlink()
    part=p.with_suffix('.tmp.npz')
    np.savez_compressed(part,**arrays)
    part.replace(p)
    return digest(p)


def dilate(mask,n):
    return cv2.dilate(mask.astype(np.uint8),np.ones((n,n),np.uint8)).astype(bool)


def projection(xyz,w2c,K):
    p=xyz @ w2c[:3,:3].T + w2c[:3,3]
    z=p[:,2]
    uv=(p @ K.T)[:,:2]/np.maximum(z[:,None],1e-10)
    xy=np.floor(uv+.5).astype(np.int64)
    inside=(z>0)&(xy>=0).all(1)&(xy<[WID,H]).all(1)
    return xy,z,inside


def road_targets(road,w2c,K,labels,sky,depth):
    s=float(road['scale'])
    xy,z,inside=projection(road['xyz'],w2c,K)
    ids=np.flatnonzero(inside)
    x,y=xy[ids].T
    lab=labels[y,x]
    measured=depth[y,x]
    r=z[ids]/s
    visible=(lab==0)&~sky[y,x]&(measured>0)&(abs(r-measured)<.30+.02*r)
    hidden=(lab>0)&(lab!=255)&(measured>0)&(r>measured+.30)
    hidden&=(road['views'][ids]>=2)&(road['rmse_m'][ids]<.12)
    at=np.flatnonzero(visible|hidden)
    key=y[at]*WID+x[at]
    order=np.lexsort((r[at],key))
    _,first=np.unique(key[order],return_index=True)
    take=at[order[first]]
    ii=ids[take]
    assert not np.any(visible[take]&hidden[take])
    return dict(ids=ii,xy=xy[ii],visible=visible[take],hidden=hidden[take])


def ray_box(origin,direction,half,soft):
    parallel=abs(direction)<1e-6
    den=np.where(parallel,1,direction)
    t0=(-half-origin)/den
    t1=(half-origin)/den
    lo=np.where(parallel,-1e6,np.minimum(t0,t1))
    hi=np.where(parallel,1e6,np.maximum(t0,t1))
    gap=hi.min(-1)-np.maximum(lo.max(-1),0)
    outside=(parallel&(abs(origin)>half)).any(-1)
    return (1/(1+np.exp(-np.clip(gap/soft,-50,50))))*~outside


def domains(tree,road,meta,raw,c2w,K,labels,sky):
    plane=road['plane'].astype(float)
    normal=plane[:3]
    axis=np.array([1.,0.,0.])
    axis-=normal*(axis@normal)
    axis/=np.linalg.norm(axis)
    other=np.cross(normal,axis)
    s=float(road['scale'])
    # Query the measured road around the plane intersection of each
    # integer-centred ray, including road behind the deleted vehicle.
    rays=PIX @ np.linalg.inv(K).T @ c2w[:3,:3].T
    origin=c2w[:3,3]
    den=rays@normal
    t=-(origin@normal+plane[3])/np.where(abs(den)<1e-9,np.nan,den)
    valid=(t>.5*s)&(t<80*s)&~sky.ravel()&(labels.ravel()!=255)
    pix=np.flatnonzero(valid)
    xyz=origin+rays[pix]*t[pix,None]
    dist=tree.query(xyz,workers=1,distance_upper_bound=.75*s)[0]
    keep=np.isfinite(dist)
    pix,xyz=pix[keep],xyz[keep]
    out={}
    union=np.zeros(len(pix),bool)
    for actor in [10,21]:
        j=meta['actor_ids'].tolist().index(actor)
        hit=np.zeros(len(pix),bool)
        if meta['available'][raw,j]:
            R=meta['rotations'][raw,j]
            local=(xyz-meta['positions'][raw,j])@R
            for a,b in LIGHT_GRID:
                light=normal+a*axis+b*other
                direction=(light/np.linalg.norm(light))@R
                hit|=ray_box(local,direction,meta['half_dims'][j]+.30*s,.1*s)>.02
        mask=np.zeros((H,WID),bool)
        mask.ravel()[pix[hit]]=True
        allowed=(labels.ravel()[pix]==0)|(labels.ravel()[pix]==actor)
        select=dilate(mask,7).ravel()[pix]&allowed
        mask.fill(False)
        mask.ravel()[pix[select]]=True
        assert not (mask&(labels!=0)&(labels!=actor)).any()
        out['actor'+str(actor)]=mask
        union|=select
    out.update(xy=PIX[pix[union],:2].astype(np.int16),xyz=xyz[union].astype(np.float32))
    xy,_,inside=projection(out['xyz'],np.linalg.inv(c2w),K)
    assert inside.all() and np.array_equal(xy,out['xy'])
    return out


def lum(rgb):
    return rgb @ np.array([.2126,.7152,.0722],np.float32)


def local_reference(xyz,rgb,s):
    """Low-confidence spatial prior only from other measured neutral road."""
    L=lum(rgb)
    neutral=(np.ptp(rgb,axis=1)<.12)&(L>.10)&(L<.65)
    source=np.flatnonzero(neutral)
    if len(source)<8:
        return np.zeros_like(rgb),np.zeros(len(rgb),np.float32)
    d,near=cKDTree(xyz[source]).query(xyz,k=min(24,len(source)),workers=1)
    v=rgb[source[near]]
    valid=(d<=1.5*s)&(d>=.2*s)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(valid,lum(v),np.nan),axis=1)
        bright=valid&(lum(v)>=med[:,None])
        ref=np.nanmedian(np.where(bright[:,:,None],v,np.nan),axis=1)
        spread=np.nanmedian(np.where(bright,np.max(abs(v-ref[:,None]),2),np.nan),axis=1)
    conf=.25*(1-np.nan_to_num(spread,nan=1)/.04).clip(0,1)*(bright.sum(1)>=3)
    conf*=np.isfinite(ref).all(1)
    ref=np.nan_to_num(ref)
    ratio=np.clip(L/np.maximum(lum(ref),.01),.2,1)
    chroma=np.max(abs(rgb-ref*ratio[:,None]),1)
    conf*=neutral&(chroma<.025)&(lum(ref)-L>.015)&(ratio<.92)
    return ref,conf


def sample(road,meta,raw,targets,labels,rgbi):
    ids,xy=targets['ids'],targets['xy']
    x,y=xy.T
    ok=targets['visible']&(road['rmse_m'][ids]<.12)&~dilate(labels!=0,7)[y,x]
    ids=ids[ok].astype(np.int32)
    xy=xy[ok].astype(np.int16)
    rgb=rgbi[y[ok],x[ok]].astype(np.float32)/255.
    xyz=road['xyz'][ids]
    s=float(road['scale'])
    reference,conf=local_reference(xyz,rgb,s)
    hit=np.zeros((len(xyz),len(meta['actor_ids'])),np.float32)
    for j in np.flatnonzero(meta['available'][raw]):
        R=meta['rotations'][raw,j]
        origin=(xyz-meta['positions'][raw,j])@R
        hit[:,j]=ray_box(origin,meta['light_direction']@R,meta['half_dims'][j],.07*s)
    return ids,xy,rgb,reference,conf,hit,np.full(len(ids),raw,np.int16)


def material(samples,meta,assets):
    ids,xy,rgb,spatial,conf,hit,raws=[np.concatenate(col) for col in zip(*samples)]
    clear=np.flatnonzero(hit.max(1)<.05)
    order=clear[np.argsort(ids[clear],kind='stable')]
    starts=np.r_[0,np.flatnonzero(np.diff(ids[order]))+1]
    ref=np.zeros_like(meta['rgb'])
    valid=np.zeros(len(ref),bool)
    spreads=np.ones(len(ref),np.float32)
    counts=np.zeros(len(ref),np.int16)
    for lo,hi in zip(starts,np.r_[starts[1:],len(order)]):
        at=order[lo:hi]
        if len(at)<2 or np.ptp(raws[at])<5:
            continue
        value=np.median(rgb[at],0)
        spread=np.median(np.max(abs(rgb[at]-value),1))
        if spread>.025 or not .08<lum(value)<.65:
            continue
        cell=ids[at[0]]
        ref[cell],valid[cell],spreads[cell],counts[cell]=value,True,spread,len(at)
    meta.update(rgb=ref,valid=valid,spread=spreads,clear_source_count=counts)
    assets['shadow_reference.npz']=put('shadow_reference.npz',**meta)
    unique=(hit>.3).sum(1)==1
    owner=meta['actor_ids'][hit.argmax(1)]
    temporal_ratio=np.clip(lum(rgb)/np.maximum(lum(ref[ids]),.01),.2,1)
    temporal=valid[ids]&(np.max(abs(rgb-ref[ids]*temporal_ratio[:,None]),1)<.03)
    temporal&=lum(rgb)<lum(ref[ids])+.03
    use_spatial=~temporal&(conf>0)&unique
    at=np.flatnonzero(temporal|use_spatial)
    types=use_spatial[at].astype(np.uint8)
    target=np.where(types[:,None],spatial[at],ref[ids[at]])
    confidence=np.where(types,conf[at],(1-spreads[ids[at]]/.05).clip(0,1))
    ratio=np.clip(lum(rgb[at])/np.maximum(lum(target),.01),.2,1)
    dark=(ratio<.9)&((lum(target)-lum(rgb[at]))>.015)&unique[at]
    assert np.isfinite(target).all() and np.isfinite(ratio).all() and (confidence>0).all()
    assert (confidence[types==1]<=.250001).all() and (raws[at]%5!=4).all()
    for raw in TRAIN:
        mask=raws[at]==raw
        ix=at[mask]
        name=f'shadow_targets/{raw:03d}.npz'
        assets[name]=put(name,ids=ids[ix],xy=xy[ix],reference_rgb=target[mask],
            illumination=ratio[mask],confidence=confidence[mask].astype(np.float32),
            dark=dark[mask],caster=owner[ix],reference_type=types[mask])
    return dict(clear_cells=int(valid.sum()),temporal=int(temporal.sum()),
                spatial=int(use_spatial.sum()),dark=int(dark.sum()))


def main():
    src=[D/f'obs/065/{r:03d}_1.npz' for r in range(199)]
    missing=[p.name for p in src if not p.is_file()]
    if missing:
        raise ValueError(f'Incomplete front observations: {len(missing)}, e.g. {missing[:3]}')
    assert not CACHE.is_symlink() and CACHE.resolve()==D/'runtime/cache'
    for name in ['shadow_domains','shadow_targets']:
        (CACHE/name).mkdir(exist_ok=True,parents=True)
    frozen={B/'cache/road_map.npz':'1ec93315e3d2dfb0239a2b6c55bb2528289c8a4c108ab0be78bd46b80b505777',
            B/'cache/shadow_reference.npz':'d5e450c1b59139a630a4d5b1fa95c397d1ab61130248a7dc2864b6939419b4d9',
            B/'inputs/transform_matrix.txt':'0c4731e2d3b60d88570ec9e9744fa5b518654fc9afcfe3afa20d2c5e3d700ce6'}
    assert all(digest(p)==h for p,h in frozen.items())
    road_path=CACHE/'road_map.npz'
    if not road_path.exists():
        road_path.symlink_to(B/'cache/road_map.npz')
    assert road_path.samefile(B/'cache/road_map.npz')
    assets={'road_map.npz':digest(road_path)}
    road=load(road_path)
    meta=load(B/'cache/shadow_reference.npz')
    transform=np.loadtxt(B/'inputs/transform_matrix.txt')
    s=float(road['scale'])
    assert abs(np.linalg.norm(transform[:3,0])-s)<1e-10
    assert np.all(np.isin(road['source_raw'],TRAIN))
    tree=cKDTree(road['xyz'])
    manifest={}
    counts=dict(visible=0,hidden=0,a9=0,a20=0,unknown_accepted=0)
    samples=[]
    for raw,p in enumerate(src):
        c=load(p)
        assert c['raw']==raw and c['camera']==1
        labels,valid,sky=c['labels'],c['valid'],c['sky']
        assert labels.shape==(H,WID) and np.array_equal(labels!=255,valid)
        assert np.isin(labels,[0,255,*meta['actor_ids']]).all()
        K=c['K']
        c2w=transform@c['c2w']
        c2w[:3,:3]/=s
        w2c=np.linalg.inv(c2w)
        assert np.allclose(c2w[:3,:3].T@c2w[:3,:3],np.eye(3),rtol=0,atol=1e-6)
        # Keep the raw roster and use the same surface-time offset as TrackBank.
        offset=c['offset_world'][meta['actor_ids']]@transform[:3,:3].T
        meta['positions'][raw]+=offset*meta['available'][raw,:,None]
        veh=(labels>0)&valid
        edge=(dilate(veh,25)&dilate(labels==0,25))&valid
        name=f'camera_{raw:03d}.npz'
        lab=labels.astype(np.int16)
        assets[name]=put(name,labels=lab,accepted_labels=lab,edge=edge,valid=valid,raw=raw,t=c['t'])
        domain=domains(tree,road,meta,raw,c2w,K,labels,sky)
        name=f'shadow_domains/{raw:03d}.npz'
        assets[name]=put(name,**domain)
        row=dict(sha256=digest(p),a9=int(domain['actor10'].sum()),a20=int(domain['actor21'].sum()))
        if raw in TRAIN:
            targets=road_targets(road,w2c,K,labels,sky,c['depth'])
            name=f'road_target_{raw:03d}.npz'
            assets[name]=put(name,**targets)
            xy=targets['xy']
            assert valid[xy[:,1],xy[:,0]].all() and len(xy)
            # Independent check of projection in camera metres, not normalized world.
            points=road['xyz'][targets['ids']].astype(float)
            world=(points-transform[:3,3])@np.linalg.inv(transform[:3,:3]).T
            pc=(world-c['c2w'][:3,3])@c['c2w'][:3,:3]
            uv=(pc@K.T)[:,:2]/pc[:,2,None]
            assert np.max(abs(uv-xy))<=.50001 and (pc[:,2]>0).all()
            row.update(visible=int(targets['visible'].sum()),hidden=int(targets['hidden'].sum()))
            samples.append(sample(road,meta,raw,targets,labels,c['rgb']))
        row['unknown_accepted']=int(np.count_nonzero((domain['actor10']|domain['actor21'])&~valid))
        if raw in TRAIN:
            row['unknown_accepted']+=int(np.count_nonzero(~valid[xy[:,1],xy[:,0]]))
        assert row['unknown_accepted']==0
        for k in counts:
            counts[k]+=row.get(k,0)
        manifest[str(raw)]=row
        if raw%40==0:
            print('front',raw,counts,flush=True)
    assert all(counts[k]>0 for k in ('visible','hidden','a9','a20'))
    stats=material(samples,meta,assets)
    assert stats['temporal']>0 and stats['spatial']>0
    assert len(assets)==720 and all(digest(CACHE/k)==v for k,v in assets.items())
    for k in ('shadow_targets/{:03d}.npz','road_target_{:03d}.npz'):
        assert all((CACHE/k.format(raw)).is_file()==(raw in TRAIN) for raw in range(199))
    record=dict(status='CPU_PHYSICAL_FRONT_PRIORS_VERIFIED',source=digest(Path(__file__)),
        input_sha256={str(p):v for p,v in frozen.items()},training_frames=TRAIN,
        frames=manifest,summary=counts,material=stats,validation_RGB_used=False,
        pixels='480x320 integer centres, labels 255 excluded, z-buffered road, hidden geometry only',
        world='original normalized road seed map and light direction, immutable',
        clock='raw membership and orientation, translation at exposure from offset_world',
        camera_fields='labels, accepted_labels, edge for SceneFacade. RGB and Z stay in obs/065.',
        domain='a9 and a20, measured road proximity within .75 m, retained vehicles excluded',
        material_use='SH/domain does not train handoff material. Spatial confidence <= .25.',
        asset_sha256={'cache/'+k:v for k,v in assets.items()},gpu_used=False)
    dest=D/'priors.json'
    temp=dest.with_suffix('.tmp')
    temp.write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
    temp.replace(dest)
    print(record['status'],counts,stats,len(assets),digest(dest))


if __name__=='__main__':
    main()

