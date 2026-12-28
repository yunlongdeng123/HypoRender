"""Training-only front gates. CPU replay of the existing 480x320 camera; never rewrites its labels."""
from pathlib import Path
import sys, os, io, ast, resource
HERE=Path(__file__).resolve().parent
B9=HERE.parents[1]/'s1_h35_20261227'
sys.path.insert(0,str(B9/'diagnosis/masks'))
from audit import *
import torch.nn.functional as F
OUT=W/HERE.parent.name/'front'
REF=B9/'diagnosis/planning/train_front.json'
CUDA=Path('/root/autodl-tmp/drivingeditor_repro/deps/diff-gaussian-rasterization/cuda_rasterizer')
T=np.loadtxt(IN/'transform_matrix.txt')
units=float(cfg['editable_raster_unit_scale'])
assert abs(units*scale-1)<1e-6
assert '((v + 1.0) * S - 1.0) * 0.5' in (CUDA/'auxiliary.h').read_text()
assert 'p_hom.w + 0.0000001f' in (CUDA/'forward.cu').read_text()
assert "state['means3D']=state['means3D']*unit_scale" in (base/'pair_render.py').read_text()
graphics=module(D/'engine/utils/graphics_utils.py')
block=next(f for f in ast.parse((base/'pair_losses.py').read_text()).body if getattr(f,'name','')=='erode')
exec(compile(ast.Module(body=[block],type_ignores=[]),str(base/'pair_losses.py'),'exec'))
def persist(path,data):
    if path.exists():
        assert path.read_bytes()==data,path
    else:
        with path.open('xb') as f:f.write(data)
    assert sha(path)==hashlib.sha256(data).hexdigest()

def patch_map():
    c=read(MV/'data/calibration.json')['CAM_FRONT']
    k=np.array(c['K']); d=np.array(c['source_distortion'])
    assert c['source_size']==[1920,1280] and (c['W'],c['H'])==(480,320)
    grid=np.indices((320,480),dtype='f')[::-1].transpose(1,2,0).copy()
    ramp=np.indices((1280,1920),dtype='f')[::-1].transpose(1,2,0).copy()
    coords=cv2.resize(ramp,(480,320))
    assert np.array_equal(coords,4*grid+1.5)
    uv=cv2.undistortPoints((coords/4).reshape(-1,1,2),k,d,P=k).reshape(320,480,2)
    valid=(uv[:,:,0]>=0)&(uv[:,:,0]<479)&(uv[:,:,1]>=0)&(uv[:,:,1]<319)
    native=np.diag([4.,4.,1.])@k
    direct=cv2.undistortPoints(coords.reshape(-1,1,2),native,d,P=k).reshape(320,480,2)
    np.testing.assert_allclose(uv,direct,rtol=0,atol=1e-5)
    xyz=(np.column_stack((uv.reshape(-1,2),np.ones(size)))@np.linalg.inv(k).T)
    back=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),native,d)[0].reshape(320,480,2)
    err=np.abs((back-coords)[valid]).max()/4
    assert err<.001,err
    return k,uv,valid,dict(resize_peak_native_px=float(np.abs(coords-4*grid-1.5).max()),
        brown_native_vs_scaled_peak_px=float(np.abs(uv-direct).max()),brown_roundtrip_peak_px=float(err))

def replay(i,v,pts,selected,k):
    np.testing.assert_allclose(k,v['k'],atol=1e-8,rtol=0)
    P=graphics.getProjectionMatrixCenterShift(.01,1000.,k[0,2],k[1,2],k[0,0],k[1,1],480,320).numpy()
    with np.load(D/f'cache/camera_{i:03}.npz') as data:
        np.testing.assert_allclose(k,data['k'],atol=3.2e-5,rtol=0)
        V=data['w2c'].copy()
    V[:3,3]*=units
    ids=v['source_idx'][selected]
    co=pts[1][ids]
    hom=np.c_[co,np.ones(len(co))]
    q=(hom@v['w2c'].T)[:,:3]
    uv=q@v['k'].T
    uv=uv[:,:2]/uv[:,2:]
    np.testing.assert_allclose(q[:,2],v['z'][selected],atol=1.e-8,rtol=0)
    p=v['xy'][selected]
    cells=np.stack([p%480,p//480],1)
    assert np.array_equal(np.floor(uv),cells)
    norm=(hom@T.T)[:,:3].astype('f')*units
    clip=np.c_[norm,np.ones(len(norm),'f')]@(P@V).T
    ndc=clip[:,:2]/(clip[:,3:4]+np.float32(1e-7))
    px=((ndc+1)*np.array([480,320],'f')-1)*.5
    err=float(abs(px-(uv-.5)).max(initial=0.))
    assert err<.002,(i,err)
    return (np.floor(px+.5)==cells).all(1),err,int((np.floor(uv+.5)==cells).all(1).sum())

def run():
    assert __debug__ and not torch.cuda.is_available()
    ref=read(REF)
    assert ref['train']==[i for i in range(199) if i%5!=4]
    assert ref['audit']==sha(B9/'diagnosis/masks/audit.py') and ref['reader']==sha(B9/'diagnosis/masks/pathways.py')
    assert sha(REF)==read(B9/'diagnosis/planning/contract.json')['inputs']['diagnosis/planning/train_front.json']
    assert {r for r,c in rows if c=='F'}==set(ref['train'])
    cache=loadcache()
    k,remap,valid,test=patch_map()
    H=hashlib.sha256();U=hashlib.sha256();inputs=hashlib.sha256()
    files={};records=[];peak=0.;old_negative=0;old_anchor=0
    groups=defaultdict(Counter)
    OUT.mkdir(parents=True,exist_ok=True)
    for i in ref['train']:
        pts=readframe(i);v=loadview(i,'F',cache,pts)
        m=rows[i,'F']; n=f'{65000+i:07}'
        src=[IN/f'calib/{n}.txt',IN/f'pose/{n}.txt',IN/f'velodyne/{n}.bin',
             IN/f'dynamic_masks/dynamic_mask_0/{n}.png',D/f'cache/camera_{i:03}.npz',
             S/f'observations/observations/{i:03}.json']
        shadow=IN/f'dynamic_masks/shadow_mask_0/{n}.png'
        if shadow.exists():src.append(shadow)
        for key in ['instance','valid','semantic']:
            assert sha(Path(m[key]))==m['input_sha256'][key]
            src.append(Path(m[key]))
        for p in src:inputs.update((str(p)+' '+sha(p)+'\n').encode())
        label=cv2.imread(m['instance'],-1)
        mask=cv2.imread(m['valid'],0)>0
        sem=np.load(m['semantic'])
        rect=np.where(mask&np.isin(sem,[13,14,15,16,17,18])&np.isin(label,actors),label,0).astype('B')
        kernel=np.ones((7,7),'B')
        lo=cv2.erode(rect,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        hi=cv2.dilate(rect,kernel)
        body=cv2.remap(np.where(lo==hi,lo,0).astype('B'),remap,None,cv2.INTER_NEAREST)
        body[~valid]=0
        own=v['ids'];pp=v['xy']
        assert len(np.unique(pp))==len(pp)
        tag=np.isin(own,actors)
        support=np.zeros(len(pp),bool);support[tag]=reference_front(i,pts,v['source_idx'][tag])
        both=tag&support&(body.flat[pp]==own)
        gt=v['dep'].flat[pp]/scale
        original=v['labels']
        checked=both&(gt>0)&(abs(gt-v['z'])<=.30)&((original.flat[pp]==0)|(original.flat[pp]==own))
        selected=checked&~v['md'].flat[pp]
        old_negative+=int(selected.sum())
        mask0=np.zeros(shape,bool);mask0.flat[pp[selected]]=True
        H.update(i.to_bytes(2,'little')+np.packbits(mask0).tobytes())
        static=erode(torch.from_numpy(original==0)[None].float(),2)[0].bool().numpy()
        static&=(v['dep']>.5*scale)&(v['dep']<80*scale)
        old_anchor+=int(static[mask0].sum())
        matched,maximum,wrong_convention=replay(i,v,pts,selected,k)
        peak=max(peak,maximum)
        sel=selected.copy();sel[selected]=matched
        pix=pp[sel].astype(np.int64)
        actor=own[sel].astype(np.int64)
        anchor=static.flat[pix]
        assert (np.diff(pix)>0).all() and np.isin(actor,actors).all() and not v['md'].flat[pix].any()
        assert anchor.dtype==bool and (v['geometry'].flat[pix[anchor]]>0).all()
        gate=np.zeros(shape,bool);gate.flat[pix]=True
        U.update(i.to_bytes(2,'little')+np.packbits(gate).tobytes())
        target=torch.from_numpy(v['md'].astype('f'))[None]
        a=torch.linspace(.1,.9,size).reshape_as(target).requires_grad_()
        t=torch.from_numpy(gate)[None]
        g0,=torch.autograd.grad(hybrid.full_dynamic_opacity_mse(a,target),a)
        g1,=torch.autograd.grad(hybrid.full_dynamic_opacity_mse(a.masked_fill(t,0),target),a)
        assert torch.equal(g0[~t],g1[~t]) and (g1[t]==0).all() and (g0[t]>0).all()
        out=OUT/f'{i:03d}_CAM_FRONT.npz'
        buf=io.BytesIO();np.savez(buf,pix=pix,actor=actor,anchor=anchor)
        persist(out,buf.getvalue())
        with np.load(out,allow_pickle=False) as z:
            for field,arr in dict(pix=pix,actor=actor,anchor=anchor).items():
                assert z[field].ndim==1 and z[field].dtype==arr.dtype and np.array_equal(z[field],arr)
        files[out.name]=sha(out)
        records.append(dict(raw=i,negative=len(pix),anchor=int(anchor.sum()),near_boundary=int((~matched).sum()),would_match_round_uv=wrong_convention))
        for a in [0]+list(np.unique(actor)):
            subset=(actor==a) if a else actor>0
            groups[names[int(a)] if a else 'all'].update(negative=int(subset.sum()),anchor=int((anchor&subset).sum()),views_changed=int(subset.any()),views_anchor=int((anchor&subset).any()))
        if len(files)%40==0:print('completed',len(files),groups['all'],peak,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert set(files)==set(p.name for p in OUT.glob('*.npz'))
    assert H.hexdigest()==ref['mask_sha256'] and old_negative==ref['groups']['all']['negative'] and old_anchor==ref['groups']['all']['also_background_anchor']
    test.update(pixel_agree=groups['all']['negative'],would_match_round_uv=sum(r['would_match_round_uv'] for r in records),peak_reprojection_px=peak,
                rejected_boundary=old_negative-groups['all']['negative'],direct_legacy_negative=old_negative,direct_legacy_anchor=old_anchor)
    pins=[Path(__file__),REF,B9/'diagnosis/planning/contract.json',B9/'diagnosis/masks/audit.py',B9/'diagnosis/masks/pathways.py',B9/'diagnosis/masks/timeline.py',S/'views.json',IN/'transform_matrix.txt',D/'config_C.json',MV/'data/calibration.json',LR/'training_confidence.pt',CUDA/'forward.cu',CUDA/'auxiliary.h',D/'engine/utils/camera_utils.py',D/'engine/utils/graphics_utils.py',D/'engine/utils/paper_masks.py',D/'engine/utils/hybrid30k_losses.py',D/'engine/scene/cameras.py',base/'pair_render.py',base/'pair_losses.py',base/'ablation_models.py']
    report=dict(camera='CAM_FRONT',views=len(files),train=ref['train'],grid_wh=[480,320],groups=groups,checks=test,
                previous_mask_sha256=H.hexdigest(),mask_sha256=U.hexdigest(),source_digest=inputs.hexdigest(),pins={str(k):sha(k) for k in pins},
                files=files,records=records,actor_names=names,protocol=[
                'Same training-only, motion-compensated 5x5 semantic support and 7x7 Brown-transformed same-owner core as planning. Historical front grid, nearest LiDAR plus agreement with active last-return depth within 30 cm and no ID conflict.',
                'CV resize source at 4u+1.5 in 1920x1280. Rectified semantic lookup via scaled intrinsics at u+.375. Independently checked against full-resolution intrinsic unprojection and Brown roundtrip.',
                'Separate CPU raster check via corrected world similarity, cached camera, training meter scaling, getProjectionMatrixCenterShift and ndc2Pix. Require nearest projected pixel to equal historical floor(uv). Do not shift training data.',
                'pix = y*480+x in original front grid. actor = native positive roster ID. anchor is the original eroded background and measured-depth subset with nonzero geometry confidence. F1 masks only negative opacity terms. F2 removes only static anchor terms.'])
    data=(json.dumps(report,indent=1,allow_nan=False,sort_keys=True)+'\n').encode()
    for p in [OUT/'manifest.json',HERE/'manifest.json']:persist(p,data)
    print('verified',test,dict(groups),sha(HERE/'manifest.json'),flush=True)
if __name__=='__main__':run()

