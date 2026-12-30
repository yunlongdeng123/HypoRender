"""Build the new 199-frame native and rectified training tree without editing historical jobs."""
from pathlib import Path
import io,sys,json,hashlib,os,shutil
import cv2,numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'s1_vehicle_full_20261230'
W=Path('/root/autodl-tmp/_wsjob')
F=W/OLD.name
J=W/HERE.name
D=F/'runtime'; R=J/'runtime'; S=J/'seeds'; M=J/'masks'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
ACT=[2,3,4,8,10,11,12,13,14,18,19,20,21,23,24,26]
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def put(p,b):
    assert p.is_relative_to(J) and p.resolve()==p
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def save(p,v):put(p,(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def space():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'bound.json').exists()
    assert min(shutil.disk_usage(p).free for p in ('/',J))>30e9
def base():
    pins=read(F/'bound.json')['files']
    for p in D.rglob('*'):
        if not p.is_file():continue
        q=p.relative_to(D);n=str(q)
        if q.parts[0] not in ('base_code','engine','code','inputs','cache','evidence'):continue
        if n.startswith(('inputs/points3d','inputs/mask/','inputs/dynamic_masks/','cache/camera_','cache/road_')):continue
        if n in ('code/road_masks.py','code/median_depth.py'):continue
        if '__pycache__' in q.parts:continue
        if str(p) in pins:assert sha(p)==pins[str(p)],p
        data=p.read_bytes()
        if n=='base_code/editable_models.py':
            s=replace(data.decode(),'if raw%5!=4:self.seed_body_boxes.append(entry)  # Match the frozen B6 seed filter only.','self.seed_body_boxes.append(entry)')
            data=s.replace('Match the original B6 unscaled seed order.', 'Use the full 199-time seed support.').encode()
        if n=='base_code/pair_witness.py':
            data=replace(data.decode(),'assert not np.any(raw%5==4)  # Frozen B6 PLY acquisition support only.', 'assert set(raw)==set(range(199))').encode()
        if n=='code/models.py':data=replace(data.decode(),'TRAIN160 only','TRAIN199 only').encode()
        if n=='base_code/front3_data.py':
            s=data.decode()
            a=s.index('            # The instance source');b=s.index('            sky = torch',a)
            s=s[:a]+"""            # Instance PNG already combines exposure-aware evidence, front annotations and semantics.
            if not np.isin(labels, [0,255,*self.actors]).all() or ((labels!=255)&~valid).any():
                raise ValueError('Unsafe accepted support')
            valid &= labels!=255
            with np.load(row['quality'],allow_pickle=False) as z:
                static_ok=z['static_ok'].astype(bool)
                if not np.array_equal(z['train'],labels):raise ValueError('Side cache differs')
            optical_z=np.where(static_ok | np.isin(labels,self.actors),optical_z,0)
"""+s[b:]
            s=replace(s,'def add_side_cameras(scene, args, transform):',"""def bind_native(camera,source):
    import torch
    labels=np.asarray(camera.objects).reshape(320,480)
    with np.load(Path(source).parents[1]/'masks'/f'{camera.raw:03d}_0.npz',allow_pickle=False) as records:
        v=records['train']
        static_ok=records['static_ok'].astype(bool)
    if not np.array_equal(labels,v) or (static_ok & (v!=0)).any():raise ValueError('Native label/seed cache differs')
    dyn=(v>0)&(v<255)
    valid=v!=255
    camera.valid_pixels=torch.from_numpy(valid)[None]
    camera.observed_dynamic_mask=torch.from_numpy(dyn.astype(np.float32))[None]
    camera.sky_mask=camera.sky_mask*torch.from_numpy(v==0)[None].to(camera.sky_mask.device)
    camera.pts_depth=camera.pts_depth*torch.from_numpy(static_ok|dyn)[None].to(camera.pts_depth.device)

def add_side_cameras(scene, args, transform):""")
            s=replace(s,'        set_observation(camera, raw_of(camera), CAMERAS[0], legacy_front=True)','        set_observation(camera, raw_of(camera), CAMERAS[0], legacy_front=True)\n        bind_native(camera,args.source_path)')
            data=s.encode()
        if n=='code/train.py':
            s=replace(data.decode(),"safe=erode((info['labels']!=target).float(),3)","safe=erode(((info['labels']!=target)&(info['labels']!=255)).float(),3)")
            s=replace(s,"gt,mask=[x.cuda() for x in witness[cam.raw]]","gt,mask=[x.cuda() for x in witness[cam.raw]];mask=mask*cam.valid_pixels.to(mask.device).reshape_as(mask)")
            s=replace(s,"    if cli.until>25000:", """    from identity_gate import enforce
    enforce(cli.until,cli.phase,Path(cli.output),cli.resume)
    if cli.until>25000:""")
            data=s.encode()
        if p.suffix=='.py':compile(data,str(q),'exec')
        put(R/q,data)
    put(J/'rgb/verified.json',(F/'rgb/verified.json').read_bytes())
    print('BASE_READY',flush=True)
def encoded(obj,pack=None):
    buf=io.BytesIO()
    if pack is not None:np.savez(buf,**pack)
    else:np.save(buf,obj,allow_pickle=False)
    return buf.getvalue()
def png(p,obj):
    ok,b=cv2.imencode('.png',obj,[cv2.IMWRITE_PNG_COMPRESSION,2]);assert ok
    put(p,b.tobytes())
def masks():
    doc=read(M/'manifest.json')
    manifest={(r['raw'],r['index']):r for r in doc['rows']}
    assert len(manifest)==len(doc['rows'])==597
    vs=read(D/'views.json')
    side0=read(F/'side_masks/manifest.json');med0=read(F/'median/records/targets.json')
    side=dict(folder=str(J/'side_masks/files'),model=sha(R/'code/road_rgb.py'),masks={},training_views=597,source=sha(M/'manifest.json'))
    med=dict(folder=str(J/'median/files'),rows={},camera=CAMS[2],train_only=True,source=sha(F/'median/records/targets.json'))
    counts=[0]*4
    for row in vs:
        t=row['raw'];k=CAMS.index(row['camera']);entry=manifest[t,k]
        q=M/f'{t:03d}_{k}.npz'
        assert sha(q)==entry['sha256'] and entry['file']==q.name
        with np.load(q,allow_pickle=False) as z:
            a=z['train'];phys=z['physical']
            for lab in (a,phys):
                assert lab.shape==(320,480) and lab.dtype==np.uint8 and np.isin(lab,[0,255,*ACT]).all()
            ok=z['static_ok'].astype(bool)
            assert ok.shape==a.shape and not (ok&(a!=0)).any()
            if k:road=z['road_ok'].astype(bool)
        file=R/'labels'/q.with_suffix('.png').name
        png(file,phys)
        row['instance']=str(file);row['input_sha256']['instance']=sha(file)
        row['quality']=str(q);row['input_sha256']['quality']=entry['sha256']
        if not k:
            n=f'0065{t:03d}.png'
            png(R/'inputs/mask/mask_0/Annotations'/n,cv2.resize(a,(1920,1280),interpolation=cv2.INTER_NEAREST))
            dyn=((a>0)&(a<255)).astype('uint8')
            png(R/'inputs/dynamic_masks/dynamic_mask_0'/n,255*dyn)
            dist=cv2.distanceTransform(dyn,cv2.DIST_L2,0)+cv2.distanceTransform(1-dyn,cv2.DIST_L2,0)
            p=Path(f'cache/camera_{t:03d}.npz')
            with np.load(D/p,allow_pickle=False) as z:d=dict(z.items())
            d.update(labels=a.astype('i2'),accepted_labels=a.astype('i2'),edge=dist<=12,
                vehicle_region=cv2.dilate(dyn,np.ones((25,25),'uint8'))>0)
            put(R/p,encoded(None,d))
            continue
        assert np.array_equal(a,phys) and not (road&(a!=255)).any()
        key=f'{t:03d}_{row["camera"]}.npy';p=Path(side0['folder'])/key
        assert sha(p)==side0['masks'][key]
        old=np.unpackbits(np.load(p,allow_pickle=False)).reshape(a.shape).astype(bool)
        assert not (road&~old).any()
        counts[0]+=int(old.sum());counts[1]+=int(road.sum())
        f=Path(side['folder'])/key
        put(f,encoded(np.packbits(road)));side['masks'][key]=sha(f)
        if k==2:
            p=Path(med0['folder'])/key;assert sha(p)==med0['rows'][key]['sha']
            vals=np.load(p,allow_pickle=False)
            counts[2]+=len(vals)
            vals=vals[road.ravel()[vals[:,0].astype(int)]]
            counts[3]+=len(vals)
            f=Path(med['folder'])/key;put(f,encoded(vals))
            med['rows'][key]=dict(sha=sha(f),n=len(vals),raw=t)
    save(R/'views.json',vs)
    for key,spec,sub in [('road_masks',side,'side_masks/manifest.json'),('median_depth',med,'median/records/targets.json')]:
        save(J/sub,spec);p=Path('code')/(key+'.py')
        txt=replace((D/p).read_text(),str(F),str(J))
        txt=replace(txt,sha(F/sub),sha(J/sub))
        put(R/p,txt.encode())
    print('MASKS_READY',counts,flush=True)
def seeds():
    sel=read(S/'native_selection.json')
    assert 0<sel['dynamic_count']<997952
    for p in [*(S/'inputs').glob('points3d*.ply'),*(S/'cache').glob('road*.npz')]:
        put(R/p.relative_to(S),p.read_bytes())
    assert len(list((R/'inputs').glob('*.ply')))==17 and len(list((R/'cache').glob('road_target_*.npz')))==199
    cfg=read(D/'config_C.json')
    for k,v in list(cfg.items()):
        if isinstance(v,str):cfg[k]=v.replace(str(F),str(J))
    cfg.update(capture_box_mask=str(S/'native_capture_mask.npz'),capture_box_receipt=str(S/'native_selection.json'),front3_views_sha256=sha(R/'views.json'))
    save(R/'config_C.json',cfg)
    proto=read(D/'protocol.json')
    for k in ('fixed_manifest_sha256','initial_manifest_sha256','original_view_metadata'):proto.pop(k,None)
    proto.update(front='native audited 199',side='exposure-aligned audited 398',views_sha256=sha(R/'views.json'),
        creation=dict(source=str(S),seed_times=199,birth_box_times=199,pose_parameters=199,train_confidence='fresh 597',
        seed_sha256=sha(S/'native_selection.json'),mask_sha256=sha(M/'manifest.json')))
    save(R/'protocol.json',proto)
    print('SEEDS_READY',sel['total_after'],sel['dynamic_count'])
if __name__=='__main__':
    cv2.setNumThreads(1)
    for key in sys.argv[1:]:
        space();dict(base=base,masks=masks,seeds=seeds)[key]()
