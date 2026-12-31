"""Freeze sensor-only support before comparing edits. No learnable input.
The 480 grid uses exact even samples of the 960 render. No RGB render determines eligibility.
Usage: drivingeditor/bin/python -IBu editgeo_support.py [--verify]
"""
import sys,os,json,argparse,tempfile,io
from pathlib import Path
from functools import lru_cache
SRC=Path(__file__).resolve()
HERE=SRC.parent
BASE=HERE.parent/'s1_scan_20261230'
sys.path.insert(0,str(BASE))
import edit_score as s
from edit_score import np,cv2,e,photo,GRID,CAMS,OPS,project,camera,exposure_box,morph,hit_rays
OUT=e.W/HERE.name/'editgeo'
MASK=OUT/'support'
assert e.sha(s.__file__)=='79f2b85991d663417f0fc04df982a59b6e029608d7b0753a3b175ad623b45c55'
def save(path,b,verify):
    assert path.resolve()==path and path.is_relative_to(OUT)
    if verify:
        assert path.read_bytes()==b,path
    else:
        tmp=path.with_suffix('.tmp')
        assert not tmp.is_symlink()
        tmp.write_bytes(b)
        tmp.replace(path)
    return e.digest(b)

def sweep(a,b,d):
    """Exact separating-axis interval for a translating OBB, fixed orientation."""
    p,A,h=a;q,B,g=b
    axes=np.vstack((A.T,B.T,np.cross(A.T[:,None,:],B.T[None,:,:]).reshape(-1,3)))
    axes=axes[np.linalg.norm(axes,axis=1)>1e-9]
    r=np.abs(axes@A)@h+np.abs(axes@B)@g
    x=axes@(p-q);v=axes@d;still=np.abs(v)<1e-10
    if (np.abs(x[still])>=r[still]).any():return None
    lo,hi=(-r-x)[~still]/v[~still],(r-x)[~still]/v[~still]
    start=max(0.,np.minimum(lo,hi).max(initial=-np.inf))
    stop=min(1.,np.maximum(lo,hi).min(initial=np.inf))
    return [float(start),float(stop)] if start<stop else None

def require_clear(box,others,shift):
    """Public editing preflight. Reject contact with any annotated box en route."""
    if np.shape(shift)!=(3,) or not np.isfinite(shift).all():raise ValueError('Invalid translation')
    hits={track:span for track,other in others if (span:=sweep(box,other,shift)) is not None}
    if hits:raise ValueError(dict(reason='translation intersects annotation',intervals=hits))
    return True

def other_depth(cam,boxes,area):
    depth=np.full(GRID,np.inf,'f')
    for _,box in boxes:
        hull,_=s.polygon(box[0]+s.BITS*box[2]@box[1].T,cam)
        if not (hull&area).any():
            # A box just behind a camera may span its near clipping plane.
            z=project(box[0]+s.BITS*box[2]@box[1].T,cam)[1]
            if z.min()>.1 or z.max()<=.1:continue
        y,x,_,z,_=hit_rays(area,box,cam)
        depth[y,x]=np.minimum(depth[y,x],z)
    return depth

def donors(data):
    @lru_cache(maxsize=600)
    def get(t,c):
        k=t,c
        ids,sem,d,val=s.sensor(data,k)
        mask=morph((ids==0)&(sem<=9)&val[::2,::2],3,True)&(d>.1)
        # Reject background visible through a nearby depth discontinuity.
        nearest=cv2.erode(np.where(d>0,d,1e5).astype('f'),np.ones((3,3),'u1'))
        y,x=np.nonzero(mask&(nearest>=d-.25-.01*d))
        p,U,K=camera(data,data['views'][k])
        xyz=p+(np.stack([x,y,np.ones_like(x)],1)@np.linalg.inv(K).T*d[y,x,None])@U.T
        rgb=e.gt_at(data['scene'],k)[2*y,2*x]
        return xyz,rgb
    return get

def witnesses(i,c,cam,get,area,far,blocker,local):
    # The nearest return in any donor frame must recur in at least one
    # independent time. Multiple cameras at one raw time supply at most one vote.
    # Current-time depth if present must agree. A different known object or a
    # closer return vetoes the putative background.
    n=int(area.sum())
    idx=np.full(GRID,-1,'i4')
    idx[area]=np.arange(n,dtype='i4')
    zs=[];cs=[]
    ticks=[1,2,4,7,10,15,20,25,30,40,50,60,75,90,110,130,150,170]
    for dt in ticks:
        for t in (i-dt,i+dt):
            if not 0<=t<199:continue
            zmin=np.full(n,np.inf,'f')
            rgb=np.zeros((n,3),'u1')
            for camera_name in CAMS:
                xyz,colors=get(t,camera_name)
                uv,z=project(xyz,cam)
                xy=np.rint(uv).astype('i8')
                valid=np.flatnonzero((z>.1)&np.all((xy>=0)&(xy<[480,320]),axis=1))
                u,v=xy[valid].T
                j=idx[v,u];on=j>=0
                if not on.any():continue
                valid=valid[on];j=j[on];zz=z[valid].astype('f')
                np.minimum.at(zmin,j,zz)
                choose=zz==zmin[j]
                rgb[j[choose]]=colors[valid[choose]]
            if np.isfinite(zmin).any():zs.append(zmin);cs.append(rgb)
    out=np.zeros(GRID,bool)
    if len(zs)<2:return out,np.zeros(0,'f'),np.zeros((0,3),'u1')
    Z=np.stack(zs);C=np.stack(cs)
    nearest=Z.min(0)
    tol=.25+.01*nearest
    agree=np.isfinite(Z)&(Z<=nearest+tol)
    count=agree.sum(0)
    loc=local[area]
    consistent=(loc==0)|(np.abs(loc-nearest)<tol)
    ok=(count>=2)&consistent&(nearest>far[area]+.35)&(blocker[area]>nearest+tol)
    lo=np.where(agree[:,:,None],C,255).min(0).astype(int)
    hi=np.where(agree[:,:,None],C,0).max(0).astype(int)
    ok&=(hi-lo).max(1)<=32
    colors=(C*agree[:,:,None]).sum(0)[ok]/count[ok,None]
    out[area]=ok
    return out,nearest[ok],np.rint(colors).astype('u1')

def raster(xyz,cam):
    uv,z=project(xyz,cam)
    xy=np.rint(uv).astype('i8')
    valid=(z>.1)&np.all((xy>=0)&(xy<[480,320]),axis=1)
    out=np.full(GRID,np.inf,'f')
    u,v=xy[valid].T
    np.minimum.at(out,(v,u),z[valid])
    return out

def plan(data,get,req,key):
    actor,owner=req['actor'],req['ours_owner']
    track=req['track'];i,c=key['raw'],key['camera'];v=data['views'][i,c]
    cam=camera(data,v);valid=data['scene']['valid'][c][::2,::2]
    ids,sem,depth,_=s.sensor(data,(i,c))
    source=ids==owner
    assert int(source.sum())==key['mask_480']
    core=morph(source,5,True)&valid
    if source.sum()<128 or core.sum()<8:return None
    p,A,h,synced=exposure_box(data,v,track)
    box=(p,A,h)
    others=[(t,exposure_box(data,v,t)[:3]) for t in data['objects'][i] if t!=track]
    y,x,rays,near,far=hit_rays(core,box,cam)
    front=np.full(GRID,np.inf,'f');back=np.full(GRID,-np.inf,'f')
    front[y,x]=near;back[y,x]=far
    path=s.LASER/f'{i:03}_{CAMS.index(c)}.npz'
    assert e.sha(path)==data['laser'][path.name]
    dynamic=np.full(GRID,np.inf,'f');vehicles=dynamic.copy()
    with np.load(path,allow_pickle=False) as f:
        mask=f['ev_track']==owner
        X,Y,Z=f['ev_x'],f['ev_y'],f['ev_z']
        np.minimum.at(dynamic,(Y[mask],X[mask]),Z[mask])
        np.minimum.at(vehicles,(Y[~mask],X[~mask]),Z[~mask])
    d=dynamic[y,x]
    ok=(d>near-.25)&(d<far+.25)
    cloud=cam[0]+rays[ok]*d[ok,None]
    source_roi=core&np.isfinite(front)
    moves={op:np.asarray(req['offsets_world_m'][op]) for op in OPS[2:]}
    polygons={op:s.polygon(p+shift+(s.BITS*h)@A.T,cam)[0] for op,shift in moves.items()}
    area=source_roi|morph(polygons['left']|polygons['right'],5)
    blocker=other_depth(cam,others,area)
    direct=np.minimum(vehicles,np.where(depth>0,depth,np.inf))
    nearest=cv2.erode(direct,np.ones((3,3),'u1'))
    reveal,zref,rgb=witnesses(i,c,cam,get,source_roi,back,np.minimum(blocker,vehicles),depth)
    arrays=dict(ref_z=zref,ref_rgb=rgb,core_near=front[source_roi],core_far=back[source_roi])
    layers=dict(core=source_roi,reveal=reveal)
    checks={}
    for op,shift in moves.items():
        hull=polygons[op]
        try:
            require_clear(box,others,shift)
            collision={}
        except ValueError as problem:
            collision=problem.args[0]['intervals']
        move_box=(p+shift,A,h)
        z=raster(cloud+shift,cam)
        # A positive must begin at a measured, interior source surface and end
        # in a new pixel with a measured background. A foreground witness must
        # lie ahead of the entire shifted volume, not merely its back face.
        dest=np.isfinite(z)&valid&~morph(source,3)&hull
        inside=hull&valid&~morph(source,3)
        v0,u0,_,n0,f0=hit_rays(inside,move_box,cam)
        target_near=np.full(GRID,-np.inf,'f');target_near[v0,u0]=n0
        dest&=np.isfinite(target_near)
        free=dest&np.isfinite(nearest)&(nearest>z+.35)&(blocker>z+.35)
        # Foreground is protected anywhere before the shifted volume,
        # even where the original car had no observed LiDAR surface.
        blocked=inside&(direct<target_near-.35)
        old=source_roi&~morph(hull,5)
        if not synced:free[:]=False;blocked[:]=False;old[:]=False
        assert not (free&blocked).any() and not (free&source).any()
        layers.update({op+'_old':old,op+'_arrive':free,op+'_blocked':blocked,
                       op+'_unknown':free&(ids==255),op+'_known':free&(ids!=255),
                       op+'_reveal':old&reveal})
        arrays[op+'_z']=z[free]
        checks[op]=dict(sweep=collision,synced=synced,
             finish_overlap=sum(s.collide(move_box,q) for _,q in others),
             status='BLOCK' if collision else ('UNSYNCHRONIZED' if not synced else 'CLEAR_ANNOTATED_BOXES'))
    arrays.update({name:np.flatnonzero(a).astype('i4') for name,a in layers.items()})
    return dict(actor=actor,raw=i,camera=c,checks=checks,
                samples={name:int(a.sum()) for name,a in layers.items()}),arrays

def check():
    box=np.zeros(3),np.eye(3),np.ones(3)
    def other(d):return np.array([d,0.,0.]),*box[1:]
    assert sweep(box,other(3.),np.array([8.,0.,0.]))==[.125,.625]
    assert sweep(box,other(3.),np.array([-8.,0.,0.])) is None
    assert sweep(box,other(2.),np.array([0.,0.,0.])) is None
    assert sweep(box,other(1.),np.array([0.,0.,0.]))==[0.,1.]
    assert not s.collide(box,other(3.))
    assert require_clear(box,[('test',other(3.))],np.array([-8.,0.,0.]))
    try:require_clear(box,[('test',other(3.))],np.array([8.,0.,0.]))
    except ValueError as exc:assert exc.args[0]['intervals']['test']==[.125,.625]
    else:raise AssertionError('Missing collision veto')
    cam=np.zeros(3),np.eye(3),np.eye(3)
    assert raster(np.array([[4.,4.,4.],[2.,2.,2.]]),cam)[1,1]==2
    assert raster(np.array([[-1.,-1.,-1.]]),cam).min()==np.inf

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    opt=parser.parse_args()
    check();s.check()
    data=s.load_setup();get=donors(data)
    if not opt.verify:MASK.mkdir(exist_ok=True)
    rows=[]
    for req in data['plan']['requests']:
        for key in req['keys']:
            item=plan(data,get,req,key)
            if item is None:continue
            row,arrays=item
            filename='%s_%03d_%s.npz'%s.viewkey(row)
            b=io.BytesIO();np.savez(b,**arrays)
            row['file']=filename
            row['sha256']=save(MASK/filename,b.getvalue(),opt.verify)
            rows.append(row)
        print(req['actor'],len(rows),photo.resources(),flush=True)
    assert len(rows)==83 and len(set(s.viewkey(r) for r in rows))==83
    counts={k:dict(views=sum(r['samples'][k]>=8 for r in rows),
                      actors=len({r['actor'] for r in rows if r['samples'][k]>=8}),
                      pixels=sum(r['samples'][k] for r in rows)) for k in rows[0]['samples']}
    collisions=[dict(key=s.viewkey(r),op=op,check=q) for r in rows for op,q in r['checks'].items()
                 if q['sweep'] or q['finish_overlap']]
    info=dict(samples=counts,sweep_conflicts=collisions,plan=s.LOCK,views=83,actor_views=210,script=e.sha(SRC),
          laser=s.LPIN,static=s.SPIN,masks=photo.MASKS,dz=s.ZPIN,rows=rows)
    print(save(MASK/'manifest.json',(json.dumps(info,sort_keys=True,allow_nan=False)+'\n').encode(),opt.verify),
          counts,collisions,flush=True)

if __name__=='__main__':main()
