"""Rebuild only the active SH/domain evidence. CPU, original spatial light estimator.
The formulas below follow prepare_shadow_evidence.py, prepare_spatial_material.py
and prepare_domain_points.py in the frozen 20261201 shadow takeover source.
The first temporal light grid is superseded by the spatial grid. The inactive
handoff targets and the old duplicate first-pass domains are not generated.
"""
from target_paths import *
cpu()
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter
from scipy.optimize import nnls
ACTORS=[2,3,4,8,10,11,12,13,14,18,19,20,21,23,24,26]
BASE=read(check(D/'evidence/shadow_evidence.json','68623b6ae247ed8e7f0c3ea52be97b757b33f881480fc1d695bf3d8b3708c009'))
ROSTER=check(D/'evidence/actor_roster.json','f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db')
def load(p,names=None):
    with np.load(p,allow_pickle=False) as a:return {x:a[x] for x in (names or a.files)}
def emit(path,data):
    if not path.exists():
        tmp=path.with_suffix('.tmp.'+str(os.getpid()))
        with tmp.open('xb') as f:np.savez_compressed(f,**data)
        os.replace(tmp,path)
    with np.load(path,allow_pickle=False) as f:
        assert set(data)==set(f.files)
        for name,v in data.items():assert np.array_equal(f[name],v),name
    return sha(path)
def lum(c):return c@np.array([.2126,.7152,.0722],np.float32)
def hits(origin,direction,half,soft):
    parallel=abs(direction)<1e-6;den=np.where(parallel,1,direction)
    t0=(-half-origin)/den;t1=(half-origin)/den
    lo=np.where(parallel,-1e6,np.minimum(t0,t1));hi=np.where(parallel,1e6,np.maximum(t0,t1))
    gap=hi.min(-1)-np.maximum(lo.max(-1),0)
    outside=(parallel&(abs(origin)>half)).any(-1)
    return (1/(1+np.exp(-np.clip(gap/soft,-50,50))))*~outside
def direction(a,b,normal,axis):
    l=normal+a*axis+b*np.cross(normal,axis);return l/np.linalg.norm(l)

def metadata(obs_root,transform,scale,inputs):
    roster=read(ROSTER)
    positions=np.zeros((199,len(ACTORS),3));rots=np.tile(np.eye(3),(199,len(ACTORS),1,1));dims=np.zeros((199,len(ACTORS),3));available=np.zeros((199,len(ACTORS)),bool)
    
    for raw in range(199):
        p=obs_root/f'observations/{raw:03d}.json'
        obs=json.loads(p.read_text());boxes={b['track']:b for b in obs['boxes']}
        for j,a in enumerate(ACTORS):
            b=boxes.get(roster[str(a)])
            if b is None:continue
            m=transform@np.array(b['world_from_actor']).reshape(4,4)
            positions[raw,j]=m[:3,3];rots[raw,j]=Rotation.from_matrix(m[:3,:3]/scale).as_matrix()
            dims[raw,j]=np.asarray(b['dimensions'])*scale;available[raw,j]=True
        inputs[str(p)]=sha(p)
    half=np.stack([np.median(dims[TRAIN,j][available[TRAIN,j]],0)/2 for j in range(len(ACTORS))])
    # Use training frames only for shared dimensions. Metadata for held
    # timestamps is retained only to export independent edit envelopes.
    result=dict(positions=positions.astype('f'),rotations=rots.astype('f'),half_dims=half.astype('f'),
                actor_ids=np.array(ACTORS),available=available)
    return result

def basis(road):
    normal=road['plane'][:3].astype(float)
    axis=np.array([1.,0,0]);axis-=normal*(axis@normal);axis/=np.linalg.norm(axis)
    return normal,axis
def estimate(cache,road,s):
    normal,axis=basis(road)
    scale=float(road['scale'])
    allids=[];allraw=[];allxy=[];allrgb=[];allref=[];allconf=[]
    
    for raw in TRAIN:
        c=load(cache/f'camera_{raw:03d}.npz',('labels','gt'));t=load(cache/f'road_target_{raw:03d}.npz')
        good=t['visible']&(road['rmse_m'][t['ids']]<.12)
        ids=t['ids'][good].astype(int);xy=t['xy'][good].astype(int);rgb=c['gt'][:,xy[:,1],xy[:,0]].T
        # Reference neighbours must be neutral asphalt-like material, no instance boundaries.
        from scipy.ndimage import maximum_filter
        far=~maximum_filter((c['labels']!=0).astype(np.uint8),7).astype(bool)
        keep=far[xy[:,1],xy[:,0]];ids=ids[keep];xy=xy[keep];rgb=rgb[keep]
        xyz=road['xyz'][ids];l=lum(rgb);neutral=(rgb.max(1)-rgb.min(1)<.12)&(l>.10)&(l<.65)
        if neutral.sum()<8:continue
        source=np.flatnonzero(neutral);dist,nn=cKDTree(xyz[source]).query(xyz,k=min(24,len(source)),workers=1);nn=source[nn]
        valid=(dist<=1.5*scale)&(dist>=.20*scale)
        # Upper half, robustly aggregated: a material assumption, never labelled same-point truth.
        vals=np.where(valid,lum(rgb[nn]),np.nan)
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                median=np.nanmedian(vals,axis=1);bright=valid&(lum(rgb[nn])>=median[:,None])
                ref=np.nanmedian(np.where(bright[:,:,None],rgb[nn],np.nan),axis=1)
                spread=np.nanmedian(np.where(bright,np.max(abs(rgb[nn]-ref[:,None]),2),np.nan),axis=1)
        confidence=.25*(1-np.nan_to_num(spread,nan=1)/.04).clip(0,1)*(bright.sum(1)>=3)
        confidence*=np.isfinite(ref).all(1)
        ref=np.nan_to_num(ref);ref_l=lum(ref);ratio=np.clip(l/np.maximum(ref_l,.01),.2,1)
        chroma=np.max(abs(rgb-ref*ratio[:,None]),1)
        confidence*=neutral&(chroma<.025)&(ref_l-l>.015)&(ratio<.92)
        allids.append(ids);allraw.append(np.full(len(ids),raw,np.int16));allxy.append(xy);allrgb.append(rgb);allref.append(ref);allconf.append(confidence)
    ids=np.concatenate(allids).astype(np.int32);raws=np.concatenate(allraw);xy=np.concatenate(allxy).astype(np.int16)
    rgb=np.concatenate(allrgb);reference=np.concatenate(allref).astype(np.float32);confidence=np.concatenate(allconf).astype(np.float32)
    xyz=road['xyz'][ids];ratio=np.clip(lum(rgb)/np.maximum(lum(reference),.01),.2,1)
    # A measured neighbour can itself be in a shadow. Fit only directions with clear source support.
    # Include nearby neutral lit points as fixed negatives, while the material prior stays low weight.
    pos=np.flatnonzero(confidence>0);negative=np.flatnonzero((confidence==0)&(rgb.max(1)-rgb.min(1)<.10)&(lum(rgb)>.15)&(lum(rgb)<.5))
    negative=negative[np.linspace(0,len(negative)-1,min(len(pos),len(negative))).astype(int)] if len(negative) else negative
    fit=np.r_[pos,negative];fit=fit[np.linspace(0,len(fit)-1,min(40000,len(fit))).astype(int)]
    desired=np.where(confidence[fit]>0,1-ratio[fit],0);weights=np.where(confidence[fit]>0,1.,.25)
    origins=[np.einsum('ni,nij->nj',xyz[fit]-s['positions'][raws[fit],j],s['rotations'][raws[fit],j]) for j in range(len(ACTORS))]
    best=None;grid=[]
    for a in np.linspace(-1.8,1.8,7):
        for b in np.linspace(-1.8,1.8,7):
            light=direction(a,b,normal,axis);matrix=[]
            for j in range(len(ACTORS)):
                d=np.einsum('i,nij->nj',light,s['rotations'][raws[fit],j])
                matrix.append(.8*hits(origins[j],d,s['half_dims'][j],.07*scale)*s['available'][raws[fit],j])
            matrix=np.stack(matrix,1);strength,_=nnls(matrix*weights[:,None]**.5,desired*weights**.5);strength=strength.clip(0,.85)
            error=float(np.average(np.minimum((matrix@strength-desired)**2,.04),weights=weights))
            row={'tangent':[float(a),float(b)],'error':error,'strength':strength.tolist()};grid.append(row)
            if best is None or error<best['error']:best=row
        print('SPATIAL_LIGHT_GRID',float(a),best['error'],flush=True)
    assert np.isfinite(best['error']) and len(grid)==49 and len(fit)>0
    light=direction(*best['tangent'],normal,axis)
    s.update(light_tangent=np.array(best['tangent'],'f'),light_direction=light.astype('f'))
    return best,grid,dict(observations=len(ids),fit=len(fit),positive=len(pos),negative=len(negative))

def envelope(cache,road,meta,tree,raw):
    normal,axis=basis(road)
    scale=float(road['scale'])
    plane=road['plane'].astype(float)
    with np.load(cache/f'camera_{raw:03d}.npz') as c:
        yy,xx=np.mgrid[:320,:480];pix=np.stack((xx,yy,np.ones_like(xx)),-1).reshape(-1,3)
        cw=np.linalg.inv(c['w2c']);rays=pix@np.linalg.inv(c['k']).T@cw[:3,:3].T;origin=cw[:3,3]
        den=rays@normal;den=np.where(abs(den)<1e-9,np.nan,den);t=-(origin@normal+plane[3])/den
        points=origin+rays*t[:,None];finite=np.isfinite(points).all(1)&(t>.5*scale)&(t<80*scale)
        dist=np.full(len(points),np.inf);dist[finite]=tree.query(points[finite],workers=1)[0]
        base=finite&(dist<.75*scale)&~c['sky'].reshape(-1);labels=c['labels']
    item={};at=np.flatnonzero(base)
    for actor in [10,21]:
        j=meta['actor_ids'].tolist().index(actor);hit=np.zeros(len(at),bool)
        if meta['available'][raw,j]:
            orig=(points[at]-meta['positions'][raw,j])@meta['rotations'][raw,j]
            for a in [-2.,0.,2.]:
                for b in [-2.,0.,2.]:hit|=hits(orig,direction(a,b,normal,axis)@meta['rotations'][raw,j],meta['half_dims'][j]+.30*scale,.1*scale)>.02
        mask=np.zeros((320,480),bool);mask.reshape(-1)[at[hit]]=True
        allowed=base.reshape(320,480)&((labels==0)|(labels==actor))
        item['actor'+str(actor)]=maximum_filter(mask.astype(np.uint8),7).astype(bool)&allowed
        assert not (item['actor'+str(actor)]&((labels!=0)&(labels!=actor))).any()
    y,x=np.nonzero(item['actor10']|item['actor21']);xy=np.stack((x,y),1)
    item.update(xy=xy.astype(np.int16),xyz=points[y*480+x].astype(np.float32))
    assert np.isfinite(item['xyz']).all()
    return item

def main(mode):
    test=mode=='check'
    assert mode in ('check','build')
    root=D if test else S
    cache=root/'cache'
    dz=offsets()
    transform=root/'inputs/transform_matrix.txt'
    assert sha(transform)==sha(D/'inputs/transform_matrix.txt')
    obs=Path(read(D/'config_C.json')['editable_observations']) if test else S/'observations'
    inputs={str(x):sha(x) for x in (cache/'road_map.npz',ROSTER,transform)}
    road=load(cache/'road_map.npz')
    assert len(road['xyz'])==(65100 if test else 75328)
    scale=float(road['scale'])
    meta=metadata(obs,np.loadtxt(transform),scale,inputs)
    # Verify the unchanged orientation/availability and same-time translation.
    origin=load(D/'cache/shadow_reference.npz')
    for name in ('actor_ids','available','rotations','half_dims'):
        np.testing.assert_array_equal(meta[name],origin[name])
    expected=origin['positions'].astype('d')
    if not test:expected+=dz[:,None,None]*np.loadtxt(transform)[:3,2]*meta['available'][:,:,None]
    np.testing.assert_allclose(meta['positions'],expected,rtol=0.,atol=1.e-6)
    for raw in TRAIN:
        p=cache/f'road_target_{raw:03}.npz';inputs[str(p)]=sha(p)
    best,grid,fit=estimate(cache,road,meta)
    if test:
        assert best['tangent']==BASE['light_calibration']['tangent']
        for name in ('light_direction','light_tangent'):np.testing.assert_array_equal(meta[name],origin[name])
        assert abs(best['error']-BASE['light_calibration']['error'])<1.e-6
    tree=cKDTree(road['xyz'])
    cams=(0,30,44,69,119,194,198) if test else range(199)
    out=O/'cache'
    assets={};counts={}
    if not test:
        (out/'shadow_domains').mkdir(parents=True,exist_ok=True)
        assets['cache/shadow_reference.npz']=emit(out/'shadow_reference.npz',meta)
    for raw in cams:
        p=cache/f'camera_{raw:03}.npz'
        inputs[str(p)]=sha(p)
        item=envelope(cache,road,meta,tree,raw)
        key=f'cache/shadow_domains/{raw:03}.npz'
        if test:
            old=load(check(D/key,BASE['asset_sha256'][key]))
            for name,q in item.items():np.testing.assert_array_equal(old[name],q)
        else:assets[key]=emit(O/key,item)
        counts[raw]=[int(item['actor'+str(a)].sum()) for a in (10,21)]
        if raw%40==0:print('SHADOW_DOMAINS',raw,counts[raw],flush=True)
    print('SPATIAL',best['tangent'],best['error'],fit,len(counts),flush=True)
    if test:return
    assert len(assets)==200
    assert all(sha(q)==h for q,h in inputs.items())
    save(O/'evidence/spatial_light_grid.json',grid)
    proof=dict(status='CPU_SH_DOMAIN_READY',training_frames=TRAIN,validation_RGB_used=False,offsets=OFF,views=VIEWS,
        source=sha(__file__),GPU_used=False,new_scene_updates=0,light_grid_trials=len(grid),light_calibration=best,
        world_road_cells=len(road['xyz']),fit=fit,domain=BASE['domain'],runtime_edit_domain=BASE['runtime_edit_domain'],
        domain_pixels={actor:dict(total=sum(v[j] for v in counts.values()),train=sum(counts[i][j] for i in TRAIN))
           for j,actor in enumerate(('10','21'))},input_sha256=inputs,asset_sha256=assets,
        protocol='SH, R, domain only. The active spatial calibration uses 160 training images. All 199 geometric envelopes are separate per time. No handoff loss targets are bound.')
    dst=O/'evidence/shadow_evidence.json'
    save(dst,proof)
    save(HERE/'records/shadow.json',dict(status='PASS',manifest=sha(dst),source=sha(__file__),offsets=OFF,views=VIEWS,
        baseline_tangent=BASE['light_calibration']['tangent'],calibration=best,counts=proof['domain_pixels'],fit=fit,
        domains=len(counts),assets=len(assets),road_cells=len(road['xyz'])))
    print('PASS',dst,sha(dst))
if __name__=='__main__':main(sys.argv[1])

