"""Read-only H15 static UID suppression, physical 960x640 cameras, frozen color.
Example: python -Bu control/capture.py --stage probe --mask /path/mask.npz --out /path/probe
CPU-only validation without checkpoint access: python -Bu control/capture.py --stage check
"""
import argparse,ast,sys,os,time,zipfile,io,hashlib
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent/'s1_d_hires_20261227'
sys.path.insert(0,str(BASE))
from fixed import G,R,W,CAMS,TRAIN,sha,read,save,verify,loaders,boot
import numpy as np,cv2
import native_eval as n
cv2.setNumThreads(1)
JOB=W/HERE.parent.name
CK=G/'15k/job/formal_SH/complete_015000.pt'
H15='1eea6c0cc2b2a48d542d68c899b43fedf537574e65c64bc7bd0c8b24b6cc0209'
COLOR=BASE/'hires_color.py'
HISTORY=BASE/'records/hires_color.json'
PINS={COLOR:'e07839d0455b4fb25ad915c37ac6720238e721f11b8706971df82b79149f8b06',
      HISTORY:'8bc84d1d972bad1da5debf9e3af601b37c2cc7b3a175df9098b5573d26f82e03',
      Path(n.__file__):'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
      R/'code/train.py':TRAIN}
A11,A3=12,4
ROAD=tuple((i,c) for i in (69,79,84,94,119,134,154,174,194)
           for c in ((CAMS[0],CAMS[2]) if i<100 else (CAMS[2],)))
STAGES={'probe':tuple((i,c) for i in (39,44,49,54) for c in CAMS),
        'clip':tuple((i,c) for i in range(39,55) for c in CAMS),
        'road':ROAD,'held':tuple((i,c) for i in n.cap.HELD for c in CAMS)}
def check_sources():
    assert __debug__ and [len(STAGES[k]) for k in ('probe','clip','road','held')]==[12,48,13,117]
    for p,h in PINS.items():assert sha(p)==h,p
    source=read(W/'scene065_edit_20261213/metric/candidates.json')['aliases']
    actors=read(W/'hugsim_alignment_20261206/data/actor_mapping.json')['track_to_owner']
    assert [actors[source[k]] for k in ('a11','a3')]==[A11,A3]
    assert read(G/'15k/job/complete.json')['sha256']==H15
    cert=read(HISTORY)
    assert cert['source']==PINS[COLOR] and cert['checkpoints'][-1]==H15
    fixed={(r['raw'],r['camera']):r['hashes']['H15'] for r in cert['views']}
    assert set(fixed)==set(STAGES['held'])
    return fixed,n.validate(n.ROOT/'H15','H15',H15),n.cap.views()

def color_functions():
    # Use exactly the prior two CPU functions. Importing the entire LPIPS
    # evaluation entry point would hide CUDA before loading the frozen model.
    tree=ast.parse(COLOR.read_bytes())
    ops=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('calibrated','prepare')]
    assert len(ops)==2 and sha(COLOR)==PINS[COLOR]
    ns=dict(np=np,read=read,sha=sha,n=n,CAMS=CAMS)
    exec(compile(ast.Module(body=ops,type_ignores=[]),str(COLOR),'exec'),ns)
    return ns['calibrated'],ns['prepare']

def ids(path):
    with np.load(path,allow_pickle=False) as f:
        u=f['uid']
    if u.ndim!=1 or u.dtype!=np.int64 or not len(u) or u.min()<0 or np.unique(u).size!=len(u):
        raise ValueError('Mask needs distinct nonnegative int64 uid values')
    return u

def indices(static,u):
    import torch
    uid=static.research_uid
    assert uid.dtype==torch.long and uid.ndim==1 and len(uid)==len(static._opacity)
    all_ids=uid.detach().cpu().numpy()
    sort=np.argsort(all_ids)
    flat=all_ids[sort]
    assert (flat[1:]>flat[:-1]).all()
    j=np.searchsorted(flat,u)
    if np.any(j==len(flat)) or not np.array_equal(flat[j],u):
        raise ValueError('Not every UID exists in this H15 static model')
    return torch.as_tensor(sort[j],dtype=torch.long,device=uid.device)

@contextmanager
def mute(static,rows):
    import torch
    p=static._opacity
    assert not torch.is_grad_enabled() and p.ndim==2 and p.shape[1]==1
    saved=p.index_select(0,rows).clone()
    try:
        # Finite logit with exactly zero sigmoid. Original tensor identity,
        # optimizer state, point order, ownership and shadow receivers stay fixed.
        p.index_fill_(0,rows,-10000.)
        assert not static.get_opacity.index_select(0,rows).count_nonzero()
        yield
    finally:
        p.index_copy_(0,rows,saved)
        assert static._opacity is p and torch.equal(p.index_select(0,rows),saved)

def image(pkg):
    x=np.ascontiguousarray(pkg['render'].permute(1,2,0).cpu().numpy())
    t=((1-pkg['alpha'][0])*(pkg['env_rgb']!=.5).any(0)).cpu().numpy()
    assert np.isfinite(x).all() and np.isfinite(t).all() and t.min()>=-1e-4 and t.max()<=1.0001
    return x,t

def render(b,cam,tags,road):
    import torch
    def arr(x):return x.detach().cpu().numpy()
    def z(p,depth='depth',a='alpha'):
        return arr((p[depth]/p[a].clamp_min(1.e-6)/b.scale)[0])
    p=b.render(cam,aux=True)
    f=p['feature']
    assert (f[4:].sum(0)-p['alpha'][0]).abs().max()<.0001
    x,t=image(p)
    d=dict(x=x,t=t,static=arr(f[4]),a11=arr(f[5+tags.index(A11)]),
           z=z(p),alpha=arr(p['alpha'][0]),static_z=z(p,'static_depth','static_alpha'),
           static_alpha=arr(p['static_alpha'][0]))
    del p,f
    if road:
        q=b.render(cam,delete=A3,aux=False)
        assert not q['feature'][5+tags.index(A3)].count_nonzero()
        dx,dt=image(q)
        d.update(delete_x=dx,delete_t=dt,delete_z=z(q),delete_alpha=arr(q['alpha'][0]))
    assert all(np.isfinite(a).all() for a in d.values())
    return d

def encode(pair,row,params,calibrated):
    # The same scene/exposure-specific frozen response is applied to all states.
    for d in pair:
        x,t=d.pop('x'),d.pop('t')
        d['raw_rgb']=n.to8(x)
        d['rgb']=calibrated(row,x,t,*params)
        if 'delete_x' in d:
            d['delete_rgb']=calibrated(row,d.pop('delete_x'),d.pop('delete_t'),*params)
    assert pair[0].keys()==pair[1].keys()
    fields={k:np.stack([a[k] for a in pair]) for k in pair[0]}
    for key,a in fields.items():
        if key.endswith('rgb'): assert a.dtype==np.uint8 and a.shape==(2,640,960,3)
        else: assert a.dtype==np.float32 and a.shape==(2,640,960)
    return fields

def archive(dst,fields):
    # Standard, lossless NPZ. Low deflate level limits compression overhead.
    with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as zf:
        for key,v in fields.items():
            with zf.open(key+'.npy','w',force_zip64=True) as f:
                np.lib.format.write_array(f,v,allow_pickle=False)
    if isinstance(dst,io.BytesIO):dst.seek(0)
    with np.load(dst,allow_pickle=False) as old:
        assert set(old.files)==set(fields)
        assert all(np.array_equal(old[k],v) for k,v in fields.items())

def finish(out,row,pair,params,calibrated,refs,manifest):
    i,c=row['raw'],row['camera']
    stem=f'{i:03}_{c}'
    fields=encode(pair,row,params,calibrated)
    replay={}
    if (i,c) in refs:
        for key,folder,h in [('raw_rgb','pred',manifest['files'][stem+'.npz']['prediction']),
                             ('rgb','corrected',refs[i,c])]:
            path=n.ROOT/'H15'/folder/(stem+'.png')
            assert sha(path)==h
            e=cv2.absdiff(fields[key][0],cv2.imread(str(path),1)[:,:,::-1])
            assert e.max()<=1 and e.mean()<1.e-4,(stem,key,e.max(),e.mean())
            replay[key]=dict(reference=h,max=int(e.max()),mae=float(e.mean()))
    else:
        assert i%5!=4
    p=out/(stem+'.npz')
    archive(p,fields)
    change=np.abs(fields['rgb'][0].astype('i2')-fields['rgb'][1])
    return p.name,dict(raw=i,camera=c,model_timestamp=row['model_timestamp'],held=i%5==4,
        sha256=sha(p),bytes=p.stat().st_size,delete_a3=('delete_z' in fields),
        restored_replay_exact=True,prior_rgb_replay=replay,changed_pixels=int(np.any(change,2).sum()),
        max_change=int(change.max()),mean_change=float(change.mean()))

def init_gpu(work):
    import torch
    assert torch.cuda.is_available() and verify(CK,15000)['sha256']==H15
    sys.path.insert(0,str(R/'code'))
    import train,models
    from common import ACTORS
    from phase_barrier import phase
    assert train.ROOT==R
    # Redirect setup outputs that the original loader would place under inputs
    # and evidence. No save, optimizer step, mutation of checkpoint files or fit.
    loaders(work)
    def audit(path,value):
        assert Path(path)==R/'evidence/road_initialization_latest.json'
        save(work/Path(path).name,value)
    models.atomic=audit
    cli=SimpleNamespace(method='SH',phase='formal',until=15000,resume=str(CK),shared=False,evaluate_only=True,
        shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    _,b,_,counts,_,step,_=train.setup(cli,work,write_restore_probe=False)
    assert step==b.step==15000 and not counts['smoke'] and b.shadow_variant=='domain' and b.handoff is None
    assert not b.args.neg_fov and b.shadow_enabled and b.bank.enabled_residual
    assert read(work/'transform.json')['float32_equal'] and list(b.args.dynamic_actor_ids)==ACTORS
    assert len(b.static.research_uid)==read(G/'15k/job/complete.json')['static']
    return b,ACTORS,phase

def run(stage,path,out):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('GPU required for actual rendering')
    torch.set_num_threads(2)
    t0=time.monotonic()
    refs,manifest,views=check_sources()
    pin=sha(path)
    u=ids(path)
    assert sha(path)==pin
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use an independent empty output directory')
    stream=STAGES[stage]
    assert os.statvfs(out).f_bavail*os.statvfs(out).f_frsize>1_000_000_000+40_000_000*len(stream)
    work=out/'setup'
    work.mkdir()
    calibrated,prepare=color_functions()
    params=prepare(G,H15)
    b,tags,phase=init_gpu(work)
    select=indices(b.static,u)
    before=b.static._opacity.detach().clone()
    uid=b.static.research_uid.clone()
    original=b.topology_token()
    assert torch.isfinite(before).all()
    H,W0=640,960
    grid=torch.stack(torch.meshgrid(torch.arange(H,dtype=torch.float32,device='cuda'),
                     torch.arange(W0,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    files={}
    queue=[]
    def drain():
        name,rec=queue.pop(0).result()
        assert name not in files
        files[name]=rec
        print('PASS_VIEW',name,rec['changed_pixels'],round(time.monotonic()-t0,1),flush=True)
    with torch.no_grad(),phase(True,'nearfield_uid_control'),ThreadPoolExecutor(max_workers=3) as writers:
        for i,c in stream:
            row=views[i,c]
            cam=n.hi_camera(b.scene.get_physical(i,c),grid,row)
            road=(i,c) in ROAD
            baseline=render(b,cam,tags,road)
            with mute(b.static,select):
                changed=render(b,cam,tags,road)
            assert torch.equal(b.static._opacity,before) and torch.equal(b.static.research_uid,uid)
            assert original==b.topology_token()
            # Full replay after each restoration, including depth and identities.
            again=render(b,cam,tags,road)
            for k,a in baseline.items():
                assert np.array_equal(a,again[k]),(i,c,k,'restore failed')
            del again
            queue.append(writers.submit(finish,out,row,[baseline,changed],params,calibrated,refs,manifest))
            if len(queue)>=4:drain()
        while queue:drain()
    assert len(files)==len(stream) and sha(path)==pin
    assert sum(r['delete_a3'] for r in files.values())==len(set(stream)&set(ROAD))
    assert sum(bool(r['prior_rgb_replay']) for r in files.values())==len(set(stream)&set(STAGES['held']))
    assert torch.equal(b.static._opacity,before) and torch.equal(b.static.research_uid,uid)
    opacity_sha=hashlib.sha256(before.cpu().numpy().tobytes()).hexdigest()
    save(out/'manifest.json',dict(status='PASS',stage=stage,source=sha(__file__),checkpoint=H15,step=b.step,
         mask=str(path),mask_sha256=pin,uid_count=len(u),static_count=len(uid),topology=list(original),
         opacity_sha256_before_after=opacity_sha,restored_exact=True,optimizer_updates=0,
         fit=sha(G/'15k/appearance/supported.npz'),color_code=PINS[COLOR],native_code=PINS[Path(n.__file__)],
         order=['H15','suppressed'],cameras=CAMS,resolution=[960,640],actor_tags=dict(a11=A11,a3=A3),
         units='rgb calibrated, raw_rgb before calibration, delete_rgb calibrated, uint8 RGB HWC. static and a11 are visible weights in the joint render. Z is conditional optical depth in metres.',
         gpu=torch.cuda.get_device_name(),boot=boot(),peak_allocated=torch.cuda.max_memory_allocated(),
         elapsed=time.monotonic()-t0,files=files,views=len(files),bytes=sum(v['bytes'] for v in files.values())))
    print('PASS_CONTROL',stage,len(files),sha(out/'manifest.json'),flush=True)

def test(mask):
    # Synthetic opacity changes, synthetic color parameters, in-memory NPZ.
    # No model, trained response arrays or optimizer data are loaded here.
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    refs,manifest,views=check_sources()
    if mask.is_file():print('MASK_SCHEMA',len(ids(mask)),sha(mask))
    class Field:
        research_uid=torch.tensor([6,33,9,15])
        _opacity=torch.nn.Parameter(torch.tensor([[1.],[-3.],[3.],[2.]]))
        @property
        def get_opacity(self):return self._opacity.sigmoid()
    field=Field()
    v=field._opacity.detach().clone()
    idx=indices(field,np.array([15,6],np.int64))
    with torch.no_grad():
        try:
            with mute(field,idx):
                assert torch.equal(field.get_opacity[1:3],torch.sigmoid(v[1:3]))
                assert field.get_opacity[[0,3]].count_nonzero()==0
                raise InterruptedError('intentional test')
        except InterruptedError:pass
    assert torch.equal(v,field._opacity)
    try:indices(field,np.array([123]))
    except ValueError:pass
    else:raise AssertionError('Unknown UID accepted')
    calibrated,_=color_functions()
    params=(np.zeros((n.cap.N,3)),np.vstack([np.eye(3),np.zeros(3)])[None].repeat(3,axis=0))
    class Fake:
        scale=.1
        def render(self,cam,delete=None,aux=True):
            a=torch.full((1,640,960),.5)
            x=a.repeat(3,1,1)*.4
            f=a.new_zeros((7,640,960))
            f[4]=a*.75
            f[6]=a*.25
            return dict(alpha=a,feature=f,depth=a*2,static_depth=a,static_alpha=a,
                        render=x,env_rgb=x)
    q=render(Fake(),None,[4,12],True)
    data=encode([q.copy(),q.copy()],views[69,CAMS[0]],params,calibrated)
    assert (data['a11']==.125).all() and (data['static']==.375).all()
    assert np.array_equal(data['raw_rgb'],data['rgb']) and (data['z']==20).all() and (data['static_z']==10).all()
    assert np.array_equal(data['delete_rgb'],data['rgb'])
    buf=io.BytesIO()
    archive(buf,data)
    print('CPU_PASS',len(refs),sorted(data),{k:len(v) for k,v in STAGES.items()},sha(__file__))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['check',*STAGES],required=True)
    parser.add_argument('--mask',type=Path,default=JOB/'mask.npz')
    parser.add_argument('--out',type=Path)
    cli=parser.parse_args()
    if cli.stage=='check':test(cli.mask)
    elif cli.out is None:parser.error('--out is required for renders')
    else:run(cli.stage,cli.mask.resolve(),cli.out.resolve())

