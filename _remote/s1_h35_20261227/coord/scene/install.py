"""Install only into the new coordinate runtime; no prior experiment may be modified."""
from scene_inputs import *
import ast
E='base_code/editable_models.py'
L='engine/scene/waymo_loader2.py'
def legacy_extent():
    # getNerfppNorm uses float32 transposed w2c matrices. Native cache stores the same front cameras.
    old=np.stack([np.load(R/f'cache/camera_{i:03}.npz')['w2c'] for i in TRAIN])
    xyz=np.linalg.inv(old)[:,:3,3].T.copy()
    return float(1./(1.1*np.max(np.linalg.norm(xyz-xyz.mean(1,keepdims=True),axis=0))))
def replace(s,p,q):
    assert s.count(p)==1,(p,s.count(p))
    return s.replace(p,q)
def amended(name,src):
    if name==L:
        src=replace(src,'    c2ws, transform, scale_factor = transform_poses_pca(c2ws, fix_radius=args.fix_radius)',"""    # Coordinates are already corrected in pose/*.txt and source PLY. Freeze the previous similarity.
    transform = np.loadtxt(os.path.join(args.source_path, 'transform_matrix.txt'))
    scale_factor = float(np.linalg.norm(transform[:3,0]))
    c2ws = unpad_poses(transform @ pad_poses(c2ws))
    c2ws[:, :3, :3] /= scale_factor""")
        src=replace(src,"nerf_normalization['radius'] = 1 / nerf_normalization['radius']","nerf_normalization['radius'] = "+repr(legacy_extent())+"  # freeze the original topology thresholds")
        src=replace(src,'distance_upper_bound=0.1, workers=4','distance_upper_bound=0.1, workers=2')
    if name==E:
        src=replace(src,'        pos=np.zeros((199,',"""        # Source observations already carry the single per-raw translation.
        _table=json.loads((Path(args.source_path)/'s1_dz.json').read_bytes())
        shifts=np.asarray(_table['dz_m'],dtype=np.float64)[:,None]*self.transform[:3,2]
        assert shifts.shape==(199,3) and np.array_equal(shifts,np.asarray(_table['delta_model']))
        self.register_buffer('_frame_delta',torch.tensor(shifts,dtype=torch.float32,device='cuda'),persistent=False)
        pos=np.zeros((199,""")
        src=replace(src,'pos[raw,j]=pos[near,j];qs','pos[raw,j]=pos[near,j]-shifts[near]+shifts[raw];qs')
        src=replace(src,'    def residual_at(self,raw):',"""    def _raw_correction(self,cam,timestamp):
        # Moving-state interpolation stays in the same observed raw frame as this camera.
        raw=int(cam.raw)
        f=max(0.,min(198.,(float(timestamp)+1.98)/.02));lo=int(math.floor(f));hi=min(198,lo+1);w=f-lo
        d=self._frame_delta
        return d[raw]-(d[lo]*(1-w)+d[hi]*w)

    def pose_for(self,cam,timestamp=None):
        t=cam.timestamp if timestamp is None else timestamp
        p,q,av=self.pose(t)
        return p+self._raw_correction(cam,t),q,av

    def base_pose_for(self,cam):
        p,q=self.base_pose(cam.timestamp)
        return p+self._raw_correction(cam,cam.timestamp),q

    def residual_at(self,raw):""")
        src=replace(src,'self.bank.pose(cam.timestamp)','self.bank.pose_for(cam)')
        src=replace(src,'self.bank.pose(min(1.98,float(cam.timestamp)+dt))','self.bank.pose_for(cam,min(1.98,float(cam.timestamp)+dt))')
        src=replace(src,'self.bank.pose(max(-1.98,float(cam.timestamp)-dt))','self.bank.pose_for(cam,max(-1.98,float(cam.timestamp)-dt))')
    if name in ('base_code/ablation_models.py','base_code/confidence.py'):src=replace(src,'bank.base_pose(camera.timestamp)','bank.base_pose_for(camera)')
    if name in ('code/components.py','code/handoff.py','base_code/confidence.py'):src=replace(src,'bank.pose(camera.timestamp)','bank.pose_for(camera)')
    if name in ('code/handoff.py','code/shadow_objectives.py'):src=replace(src,'bundle.bank.pose(cam.timestamp)','bundle.bank.pose_for(cam)')
    if name=='code/rendering.py':
        src=replace(src,'self.bank.pose(timestamp)','self.bank.pose_for(cam,timestamp)')
        src=replace(src,'self.bank.pose(hi);pm,_,_=self.bank.pose(lo)','self.bank.pose_for(cam,hi);pm,_,_=self.bank.pose_for(cam,lo)')
    ast.parse(src)
    return src
patches=[E,L,'base_code/ablation_models.py','base_code/confidence.py','code/components.py','code/handoff.py','code/shadow_objectives.py','code/rendering.py']
def source_text():
    return {f:amended(f,(R/f).read_text()) for f in patches}
def checks():
    s=read(D/'sources.json')
    assert s['offsets']==sha(D/'offsets.json') and s['views']==sha(D/'views.json')
    for f,v in s['ply'].items():assert sha(O/f)==v['new']
    for f,v in s['observations'].items():assert sha(D/'observations'/f)==v
    for f,v in s['poses'].items():assert sha(O/'pose'/f)==v
    assert sha(O/'transform_matrix.txt')==sha(P/'transform_matrix.txt')
    info=read(D/'geometry.json')
    assert info['inputs']==sha(D/'sources.json')
    for f,v in info['files'].items():assert sha(C/f)==v
    r=read(D/'native_selection.json')
    assert r['native_mask_sha256']==sha(D/'native_capture_mask.npz') and r['road_map_sha256']==sha(C/'road_map.npz')
    return info
def install(runtime):
    dst=Path(runtime)
    assert dst.resolve()==D.parent/'D/runtime' and dst!=R and all((dst/k).resolve()==dst/k for k in ['inputs','cache','base_code','engine','code'])
    data=checks()
    source=source_text()
    settings=read(dst/'config_C.json')
    assert Path(settings['source_path'])==dst/'inputs'
    for f,s in source.items():
        target=dst/f
        assert not target.is_symlink() and not target.samefile(R/f)
        assert target.read_text() in [(R/f).read_text(),s],f
    for p in O.iterdir():
        q=dst/'inputs'/p.name
        if p.name=='transform_matrix.txt':
            assert not q.is_symlink()
            if not q.exists():shutil.copyfile(p,q)
            assert sha(p)==sha(q) and not q.samefile(p)
        else:link(p,q)
    link(D/'offsets.json',dst/'inputs/s1_dz.json')
    for name in data['files']:link(C/name,dst/'cache'/name)
    for f,s in source.items():
        target=dst/f
        if target.read_text()!=s:target.write_text(s)
    settings.update(editable_observations=str(D/'observations'),front3_views=str(D/'views.json'),
                    front3_views_sha256=sha(D/'views.json'),capture_box_mask=str(D/'native_capture_mask.npz'),
                    capture_box_receipt=str(D/'native_selection.json'))
    cfg_path=dst/'config_C.json'
    assert not cfg_path.is_symlink() and not cfg_path.samefile(R/'config_C.json')
    tmp=cfg_path.with_suffix('.z.tmp')
    tmp.write_text(json.dumps(settings,indent=1,allow_nan=False)+'\n');tmp.replace(cfg_path)
    print('scene: frozen T, exposure-aware poses, phase-zero mask, training road cache',len(data['files']))
if __name__=='__main__':
    checks()
    x=source_text()
    print('CPU install plan ready',len(x),legacy_extent())
