"""CPU-only labels on the native 480x320 side raster. No changes to the original camera/cache."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import os,sys,io,ast,hashlib,struct,json,inspect
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'s1_h35_20261227/diagnosis/planning/side'
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(OLD/'train_side.py')=='5d3d99196d2e2adb99a19c6f5ad2b2c34586cba44d88d80939a8625e30cdbf0b'
assert digest(OLD/'train_side.json')=='22094c6c9649f158fedabc7f1eaabb00c97f88ce55d0a288c83bbf9e4697c209'
sys.path.insert(0,str(OLD))
import train_side as a
from train_side import g,cv2,np,R,sha,views,train,actors,fac
OUT=g.W/HERE.parent.name/'side'
old=g.read(OLD/'train_side.json')
assert train==old['training_raw'] and all(r%5!=4 for r in train)
assert all(sha(p)==v for p,v in old['pins'].items())
assert a.cfg['neg_fov'] is False
size=np.array([480,320])
kernel=np.ones((3,3),'B')
raster=Path('/root/autodl-tmp/drivingeditor_repro/deps/diff-gaussian-rasterization/cuda_rasterizer')
aux=raster/'auxiliary.h'
forward=raster/'forward.cu'
assert 'return ((v + 1.0) * S - 1.0) * 0.5;' in aux.read_text()
assert 'ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H)' in forward.read_text()
assert 'p_hom.w + 0.0000001f' in forward.read_text()
gfx=R/'engine/utils/graphics_utils.py'
cam_module=R/'engine/scene/cameras.py'
pair=R/'base_code/pair_render.py'
prep=g.S/'code/prepare_views.py'
cal=g.S/'data/calibration.json'
assert 'getProjectionMatrixCenterShift(self.znear, self.zfar, cx, cy, fx, fy' in cam_module.read_text()
assert 'projection=view@cam.projection_matrix' in pair.read_text()
assert 'cv2.initUndistortRectifyMap(K,intr[4:],None,Kout,(W,H)' in prep.read_text()
# Use the same matrix construction. Just replace torch.zeros with numpy float32 allocation.
node,=[d for d in ast.parse(gfx.read_text()).body if isinstance(d,ast.FunctionDef) and d.name=='getProjectionMatrixCenterShift']
ns=dict(torch=SimpleNamespace(zeros=lambda *args:np.zeros(args,'f')))
exec(compile(ast.Module([node],[]),str(gfx),'exec'),ns)
# Retain native CP calibration, acquisition clocks and per-point motion from the archived scorer.
# Fork before rounding/crop, to include all in-grid returns in the new z-buffer.
src=inspect.getsource(g.project).split('    pix=np.floor(uv+.5).astype(int)')[0]
assert src.endswith('    z=q[:,2]\n')
scope=dict(vars(g))
exec(src+'    return idx,uv,z,err1\n',scope)
project=scope['project']
def matrix(K):
    return ns['getProjectionMatrixCenterShift'](.01,1000.,float(K[0,2]),float(K[1,2]),
                  float(K[0,0]),float(K[1,1]),480,320)
def replay(K,uv,z):
    # Backproject CP-anchored continuous rays at metric Z. Check via the camera projection matrix
    # and the native rasterizer's homogeneous denominator and ndc2Pix, independent of quantization.
    xyz=(np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T)*z[:,None]
    clip=np.c_[xyz,np.ones(len(uv))].astype('f')@matrix(K).T
    ndc=clip[:,:2]*(1./(clip[:,3:]+np.float32(1.e-7)))
    projected=((ndc+np.float32(1))*size.astype('f')-np.float32(1))*np.float32(.5)
    return projected
def pixel_test(name):
    meta=g.read(cal)[name]
    K=np.asarray(meta['K'])
    assert all(np.array_equal(K,views[i,name]['K']) for i in train)
    xy=np.indices((320,480))[::-1].reshape(2,-1).T
    center=xy+.5
    peak=0.
    for depth in [1.,5.,40.,80.]:
        p=replay(K,center,np.full(len(xy),depth))
        assert np.array_equal(np.floor(p+.5),xy)
        peak=max(peak,float(abs(p-xy).max()))
    assert peak<1.e-4
    assert meta['source_size']==[1920,1280]
    full=np.diag([4,4,1])@K
    d=np.asarray(meta['source_distortion'])
    mx,my=cv2.initUndistortRectifyMap(full,d,None,K,(480,320),cv2.CV_32FC1)
    xyz=np.c_[xy,np.ones(len(xy))]@np.linalg.inv(K).T
    ref=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),full,d)[0][:,0,:]
    maxerr=float(abs(np.stack((mx.ravel(),my.ravel()),axis=-1)-ref).max())
    assert maxerr<1.5e-4
    return dict(cells=len(xy),depths_m=[1,5,40,80],raster_center_max_px=peak,raster_wrong_pixels=0,
                native_brown_remap_max_px=maxerr)
def nearest_grid(uv,offset,z,ids,label,core,nearest_static,err):
    coords=np.floor(uv+offset).astype(np.int64)
    ok=((coords>=0)&(coords<size)).all(1)&(z>1)&(z<80)
    i=np.flatnonzero(ok)
    x,y=coords[i].T
    pixel=y*480+x
    zz=z[i]
    # All depths first. Confidence, ownership, and valid-lens support cannot hide a closer return.
    rank=a.nearest(np.arange(len(i)),pixel,zz)
    zbuf=np.full(320*480,1.e4)
    zbuf[pixel[rank]]=zz[rank]
    other=(ids[i]!=label[y,x])&(zz<=zbuf[pixel]+.15+.025*zz)
    mixed=np.zeros(320*480,bool)
    mixed[pixel[other]]=True
    low=cv2.erode(zbuf.reshape(320,480),kernel)
    good=np.zeros(len(z),bool)
    tol=.15+.025*zz
    correct=(ids[i]>0)&(ids[i]==label[y,x])&core[y,x]
    clear=(zz<=low[y,x]+tol)&(err[i]<1.25)&~mixed[pixel]&(nearest_static[y,x]>=zz-tol)
    good[i[rank]]=(correct&clear)[rank]
    return good,coords
def prepare(raw,frame,c,xyz,cp,t,owner,vel,write):
    name=g.CAM[c.name]
    view=views[raw,name]
    ref=g.V[raw,name]
    assert raw in train and a.visits[raw,name]>0
    assert all(view[k]==ref[k] for k in ['K','depth','semantic','instance','valid','image','timestamp_s','model_timestamp'])
    shift=np.array([0,0,a.shift['dz_m'][raw]])
    new=np.asarray(view['T_source_world_from_camera'])
    orig=np.asarray(ref['T_source_world_from_camera']).copy()
    orig[:3,3]+=shift
    assert np.max(abs(new-orig))<1.e-10
    valid=g.support(ref,'valid')>0
    sem=g.support(ref,'semantic')
    instance=g.support(ref,'instance')
    vehicle=valid&np.isin(instance,actors)&np.isin(sem,np.arange(13,19))
    label=np.where(vehicle,instance,0).astype('B')
    core=vehicle&(cv2.erode(label,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)==label)&(cv2.dilate(label,kernel)==label)
    dep=np.load(io.BytesIO(g.check(view['depth'],ref['input_sha256']['depth'])))['depth']
    assert dep.shape==label.shape==(320,480) and np.isfinite(dep).all() and dep.min()>=0
    nearest_static=cv2.erode(np.where(dep>0,dep,np.float32(1.e4)),kernel)
    ix,uv,z,err=project(raw,frame,c,xyz,cp,t,vel)
    ids=owner[ix]
    assert np.isfinite(uv).all() and np.isfinite(z).all() and np.median(err)<1.0
    rgb,sensor=nearest_grid(uv,.5,z,ids,label,core,nearest_static,err)
    geo,raster_xy=nearest_grid(uv,0.,z,ids,label,core,nearest_static,err)
    both=geo&rgb
    i=np.flatnonzero(both)
    K=np.asarray(view['K'])
    screen=replay(K,uv[i],z[i])
    delta=float(abs(screen-uv[i]+.5).max(initial=0))
    assert delta<1.e-4
    stable=(np.floor(screen+.5)==raster_xy[i]).all(1)
    candidate=i[stable]
    x,y=raster_xy[candidate].T
    prior=dep[y,x]
    target=z[candidate]
    empty=prior==0
    far=prior>target+.15+.025*target
    assert not ((prior>0)&(prior<target-.15-.025*target)).any()
    chosen=candidate[empty|far]
    pixel=raster_xy[chosen]@np.array([1,480])
    order=np.argsort(pixel)
    chosen=chosen[order]
    pix=pixel[order].astype('<i8')
    actor=ids[chosen].astype('<i8')
    zz=z[chosen].astype('<f4')
    old_z=dep.ravel()[pix].astype('<f4')
    assert len(np.unique(pix))==len(pix) and (np.diff(pix)>0).all()
    assert (label.ravel()[pix]==actor).all() and (core.ravel()[pix]).all()
    assert np.isin(actor,actors).all() and ((old_z==0)|(old_z>zz+.15+.025*zz)).all()
    scale_err=float(abs((zz*fac).astype(float)/fac-z[chosen]).max(initial=0))
    assert scale_err<2.e-5
    # Replay the original supervised depth construction and freeze non-targets for each variant.
    valid_src=vehicle|(valid&(instance==0)&(sem<=10))
    orig_depth=np.where(valid_src,dep.astype('f')*fac,0.).ravel()
    assert np.array_equal(orig_depth[pix],old_z*fac)
    keep=np.ones(480*320,bool)
    keep[pix]=False
    alt=orig_depth.copy()
    for values in [np.zeros_like(zz),np.where(old_z==0,zz,0.),zz]:
        alt[pix]=values*fac
        assert np.array_equal(orig_depth[keep],alt[keep])
    key=f'{raw:03d}_{name}.npz'
    if write:
        payload=io.BytesIO()
        np.savez(payload,pix=pix,actor=actor,z=zz,old=old_z)
        commit(OUT/key,payload.getvalue())
    def counts(use):
        m=old_z[use]
        return dict(targets=len(m),empty=int((m==0).sum()),far=int((m>0).sum()),views=int(len(m)>0))
    row=counts(slice(None))
    row.update(sensor=int(rgb.sum()),raster=int(geo.sum()),both=len(i),edge_disagree=int((~stable).sum()),
               equal=int((~(far|empty)).sum()),same_pixel=int((raster_xy[chosen]==sensor[chosen]).all(1).sum()),
               background_unchanged=int((valid_src&~vehicle).sum()))
    assert row['both']==row['edge_disagree']+row['targets']+row['equal']
    actors_row={g.aliases[int(tag)]:counts(actor==tag) for tag in np.unique(actor)}
    return key,row,actors_row,delta,scale_err
def commit(path,body):
    if path.exists():
        assert path.read_bytes()==body,path
    else:
        pending=path.with_suffix(path.suffix+'.part')
        pending.write_bytes(body)
        pending.replace(path)
def main(write):
    OUT.mkdir(parents=True,exist_ok=True)
    days=train if write else [36,50,80,162]
    files={}
    cameras={name:dict(counts=Counter(),actors={},per_raw=[],regression=pixel_test(name),max_projection_error_px=0.,max_scale_error_m=0.) for name in (g.CAM[2],g.CAM[3])}
    h=hashlib.sha256()
    with a.path.open('rb') as f:
        for j,raw in enumerate(days):
            crc=a.meta['frames'][raw]['CRC32C']
            assert raw%5!=4 and a.meta['frames'][raw]['raw']==raw
            f.seek(crc['header_offset'])
            header=f.read(12)
            length=struct.unpack('<QI',header)[0]
            assert length==crc['payload_length'] and length<64_000_000
            block=f.read(length+4)
            assert len(block)==length+4
            h.update(header+block)
            frame=g.pb.Frame.FromString(block[:-4])
            del block
            assert frame.context.name==g.candidates['context_id']
            xyz,cp,beam,t=g.returns(frame,False)
            owner,vel=g.moving(frame,xyz)
            for c in frame.context.camera_calibrations:
                if c.name not in (2,3):continue
                key,row,detail,err,m=prepare(raw,frame,c,xyz,cp,t,owner,vel,write)
                assert key not in files
                files[key]=sha(OUT/key) if write else None
                camera=cameras[g.CAM[c.name]]
                camera['counts'].update(row)
                for k,values in detail.items():camera['actors'].setdefault(k,Counter()).update(values)
                camera['per_raw'].append([raw,row['targets'],row['empty'],row['far']])
                camera['max_projection_error_px']=max(camera['max_projection_error_px'],err)
                camera['max_scale_error_m']=max(camera['max_scale_error_m'],m)
            del xyz,cp,beam,t,owner,vel,frame
            if (j+1)%20==0:print('raw',raw,'files',len(files),'peak KiB',a.resource.getrusage(a.resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert len(files)==2*len(days)
    totals=Counter()
    for name,camera in cameras.items():
        print(name,camera['counts'],camera['regression'],flush=True)
        assert [x[0] for x in camera['per_raw']]==days
        for k in ['targets','far','empty']:
            assert camera['counts'][k]==sum(v[k] for v in camera['actors'].values())
        totals.update(camera['counts'])
    if not write:return
    assert h.hexdigest()==old['source_training_sha256']
    inputs=[Path(__file__),OLD/'train_side.py',OLD/'train_side.json',Path(g.__file__),gfx,cam_module,pair,aux,forward,prep,cal]
    out=dict(views=len(files),training_raw=days,source_training_sha256=h.hexdigest(),files=files,
             per_raw_fields=['raw','targets','empty','far'],actors=g.aliases,cameras=cameras,
             model_units_per_m=fac,combined=totals,pins={str(x):sha(x) for x in inputs},
             rules=['TOP first returns with archived per-laser readout, rolling and moving vehicle compensation.',
                    'Both the native sensor sample floor(uv+.5) and the raster cell floor(uv) must be visible nearest returns of the same tracked vehicle, inside a valid 3x3 semantic and identity core. Rank all in-grid returns before CP and ownership guards on both grids. Exclude mixed ownership and closer static evidence.',
                    'Backproject CP-anchored coordinates at optical Z in meters. CPU matrix and float32 native homogeneous divide and ndc2Pix replay must agree on the raster cell. The recorded depth stays metric until training. Unchanged RGB camera and split.',
                    'Sparse replacement candidates only where old raster target is zero or exceeds measured Z by .15+.025Z. Native int64 actor IDs. Final depth loss uses existing image area.'])
    payload=(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n').encode()
    for target in (OUT,HERE):commit(target/'manifest.json',payload)
    print('OK',sha(OUT/'manifest.json'),len(payload),totals)
if __name__=='__main__':main('--sample' not in sys.argv)

