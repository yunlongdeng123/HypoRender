"""Collect post-stage physical-camera evidence without modifying the checkpoint.
  python -Bu eval/capture.py check
  python -Bu eval/capture.py replay --base /root/autodl-tmp/_wsjob/s1_h35_20261227/scale
  python -Bu eval/capture.py 20000
Use --verify to validate an existing export on a CPU instance. Training is separate.
"""
import sys,os,time,argparse,fcntl,shutil,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
REMOTE=HERE.parents[1]
B6=REMOTE/'s1_d_hires_20261227'
B7=REMOTE/'s1_registration_20261227'
B8=REMOTE/'s1_nearfield_20261227'
sys.path.insert(0,str(B6))
from fixed import W,G,R,LOCK,CAMS,save,sha,read,mod,loaders,verify,boot
import native_eval as n
import numpy as np,cv2
cv2.setNumThreads(1)
ROOT=W/HERE.parent.name
REF=W/B7.name/'ref'
PIN={REF/'index.json':'f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f',
     B7/'capture.py':'c6f6384336dc24742942cd0d40a71ddd9d7fff5c0b6487a6e83631bdc99c859c',
     B8/'control/capture.py':'5f7d156ace8aef56f2bacc59b5f2989405ec9060e79dde915df531fbf85037c3',
     B7/'road/road_960.json':'e05c4341e6b9a9cd34b5c9d20f144ecd8f70030d625e0c5351ca0b8ebfb4c997'}
assert __debug__ and all(sha(p)==h for p,h in PIN.items())
c=mod('uid_evidence',B8/'control/capture.py')
v=mod('registration_evidence',B7/'capture.py')
INDEX=read(REF/'index.json')
CHANGES=read(B7/'road/road_960.json')['changes']
assert len(INDEX['paths'])==73 and len(INDEX['rows'])==54 and len(CHANGES)==27
assert len(c.ROAD)==13 and c.A3==4 and c.A11==12
STEPS={'replay':15111,**{str(s):s for s in (20000,25000,30000,35000)}}
def stages(tag):
    raw=tuple(sorted(set(n.SAMPLE)|{44})) if tag=='replay' else n.cap.HELD
    return [(i,k) for i in raw for k in CAMS]
def packets(tag):
    return {key:h for i,k in stages(tag) for key,h in INDEX['paths'].get(f'{i:03}_{k}',{}).items()}
def expected(tag):
    return ({f'{i:03}_{k}.png' for i,k in stages(tag)},set(packets(tag)),
            {f'{i:03}_{k}.npz' for i,k in stages(tag) if (i,k) in c.ROAD})
def sources():
    return {str(p):h for p,h in {**PIN,**c.PINS}.items()}
def bind(base,tag):
    root=base/tag
    file=root/'run'/f'complete_{STEPS[tag]:06}.pt'
    meta=read(file.with_suffix('.pt.json'))
    evidence=root/'evaluation/result.json'
    proof=read(evidence)
    receipt=read(root/'receipt.json')
    assert receipt['evaluation']==sha(evidence)
    assert proof['checkpoint']==receipt['sha256']==meta['sha256']
    assert STEPS[tag]==receipt['step']==meta['step']==proof['step']
    assert proof['delete_a9_480']>0 and proof['composition_mae_480']<1e-4
    rows={(x['raw'],x['camera']):x for x in proof['views']}
    want={(i,k) for i,k in stages(tag) if tag!='replay' or i!=44}
    assert set(rows)==want and len(rows)==len(proof['views'])
    for (i,k),item in rows.items():
        assert item['file']==f'{i:03}_{k}.png'
        assert sha(evidence.parent/item['file'])==item['sha']
    return file,meta['sha256'],rows,sha(evidence)
@contextmanager
def slot():
    if 'H35_LOCK' in os.environ:
        fd=int(os.environ['H35_LOCK'])
        assert os.path.samefile(fd,LOCK)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    else:
        with LOCK.open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield

def restore(p,step,work):
    # Only the new work directory receives loader scratch files.
    sys.path.insert(0,str(R/'code'))
    import torch,train,models
    from common import ACTORS
    from phase_barrier import phase
    assert train.ROOT==R and torch.cuda.is_available()
    loaders(work)
    def audit(path,value):
        assert Path(path)==R/'evidence/road_initialization_latest.json'
        save(work/Path(path).name,value)
    models.atomic=audit
    cli=SimpleNamespace(method='SH',phase='formal',until=step,resume=str(p),shared=False,evaluate_only=True,
        shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    _,b,_,counts,_,actual,_=train.setup(cli,work,write_restore_probe=False)
    assert actual==b.step==step and not counts['smoke'] and counts['optimizer_updates']==step
    assert b.shadow_variant=='domain' and b.handoff is None and not b.args.neg_fov
    assert b.shadow_enabled and b.bank.enabled_residual and ACTORS==list(b.args.dynamic_actor_ids)
    assert read(work/'transform.json')['float32_equal']
    return b,ACTORS,phase

def ray_spec(key,pin):
    assert sha(REF/key)==pin
    with np.load(REF/key,allow_pickle=False) as f:
        tag=int(f['tag'])
        # Same two pixel conventions as registration/capture.py. Retain all
        # samples, including those later discarded by the ZNCC validity mask.
        xy=np.floor(f['uv'][:,None,:]+np.array([.5,0])[None,:,None]).astype(np.int64)
        assert len(f['valid'])==len(xy) and ((xy>=0)&(xy<[960,640])).all()
    return tag,xy

def rays(b,cam,p,tags,stem,folder):
    import torch
    files={}
    for key,pin in INDEX['paths'].get(stem,{}).items():
        tag,xy=ray_spec(key,pin)
        x,y=torch.as_tensor(xy,device=p['alpha'].device).unbind(-1)
        def sample(t):return t[y,x].cpu().numpy()
        a=sample(p['alpha'][0])
        depth=sample(p['depth'][0])/np.maximum(a,1.e-6)/b.scale
        owner=sample(p['feature'][5+tags.index(tag)])
        static=sample(p['feature'][4])
        assert np.max(owner+static-a)<.0001
        solo=b.independent(cam,tag)
        fields=dict(z=depth,alpha=a,owner=owner,static=static,solo_z=sample(solo['depth'][0])/b.scale,
                    solo_alpha=sample(solo['alpha'][0]))
        assert all(x.shape==xy.shape[:2] and np.isfinite(x).all() for x in fields.values())
        path=folder/key
        with path.open('xb') as out:np.savez(out,**fields)
        with np.load(path,allow_pickle=False) as check:
            assert all(np.array_equal(check[k],arr) for k,arr in fields.items())
        files[key]=sha(path)
        del solo
    return files

def deleted(b,cam,p,tags):
    def arr(x):return x.squeeze(0).cpu().numpy()
    def z(state,k='depth',a='alpha'):
        return arr(state[k]/state[a].clamp_min(1.e-6)/b.scale)
    d=b.render(cam,delete=c.A3,aux=False)
    assert not d['feature'][5+tags.index(c.A3)].count_nonzero()
    data=dict(static_z=z(p,'static_depth','static_alpha'),static_alpha=arr(p['static_alpha']),
              depth=z(p),alpha=arr(p['alpha']),delete_z=z(d),delete_alpha=arr(d['alpha']))
    assert all(q.shape==(640,960) and q.dtype==np.float32 and np.isfinite(q).all() for q in data.values())
    return data,c.image(d)

def road_terms(b,cam,d,label):
    # Replay the 27 exact front/right beams whose D15 and H15 outcomes
    # differed. B7 checks the sum of its bins against this checkpoint.
    side='front' if cam.camera_name==CAMS[0] else 'right'
    batch=[]
    for row in CHANGES:
        if row['raw']!=cam.raw:continue
        q=row[side].copy()
        x,y=q['xy']
        a=float(d['static_alpha'][y,x])
        dz=float(d['static_z'][y,x])-q['gt']
        if a<1.e-6:continue
        q[label]=dict(alpha=a,dz=dz)
        batch.append((row,q))
    stats=v.terms(b,cam,batch,label) if batch else []
    # B7 "direction" records the historical H15 bin. Keep it separate.
    for item,(_,q) in zip(stats,batch):
        item['historical_H15_direction']=item.pop('direction')
        item['historical_pair_state']=item.pop('state')
        item['current']=q[label]
    return stats

def png(file,rgb):
    assert rgb.dtype==np.uint8 and rgb.shape==(640,960,3)
    assert not file.exists()
    assert cv2.imwrite(str(file),rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert np.array_equal(cv2.imread(str(file),1)[:,:,::-1],rgb)
    return sha(file)

def finish(out,evidence,rows,row,frame,dep,calibrate,params,step):
    i,k=row['raw'],row['camera']
    stem=f'{i:03}_{k}';key=stem+'.png'
    rgb=n.to8(frame[0])
    if (i,k) in rows:
        origin=evidence/key
        h=rows[i,k]['sha']
        assert sha(origin)==h
        err=cv2.absdiff(rgb,cv2.imread(str(origin),1)[:,:,::-1])
        assert err.max()<=1 and err.mean()<.0001,(stem,err.max(),err.mean())
        replay=dict(max=int(err.max()),mae=float(err.mean()))
    else:
        # 044 is added only in the 15111 preflight to exercise a11.
        assert i==44 and len(rows)==9
        origin=out/'supplement'/key
        h=png(origin,rgb)
        replay=None
    img=calibrate(row,*frame,*params)
    corrected=png(out/'corrected'/key,img)
    sample=dict(raw=i,camera=k,model_timestamp=row['model_timestamp'],corrected=corrected,
                native=h,native_path=str(origin),replay=replay)
    dh=None
    if dep is not None:
        maps,deleted_rgb=dep
        maps['delete_rgb']=calibrate(row,*deleted_rgb,*params)
        path=out/'depth'/(stem+'.npz')
        c.archive(path,maps)
        dh=sha(path)
        save(path.with_suffix('.json'),dict(stem=stem,sha256=dh,shape=[640,960],step=step,
             delete_a3_max=0,camera=k,time=row['model_timestamp']))
    return key,sample,dh

def check_records(out,rec,tag):
    assert rec['status']=='PASS' and rec['step']==STEPS[tag] and rec['tag']==tag
    assert rec['source']==sha(__file__) and rec['sources']==sources()
    assert rec['ray_index']==PIN[REF/'index.json'] and rec['optimizer_updates']==0
    assert rec['fit']==sha(G/'15k/appearance/supported.npz') and rec['calibration_checkpoint']==c.H15
    assert rec['resolution']==[960,640] and rec['held']==sorted(set(i for i,k in stages(tag)))
    assert rec['views']==len(rec['files'])==len(stages(tag))
    assert (set(rec['files']),set(rec['rays']),set(rec['depth']))==expected(tag)
    assert len(rec['rays'])==(16 if tag=='replay' else 108)
    assert len(rec['depth'])==(2 if tag=='replay' else 13)
    assert sum(x['replay'] is not None for x in rec['files'].values())==(9 if tag=='replay' else 117)
    assert len(rec['road_terms'])+len(rec['road_absent'])==(0 if tag=='replay' else 54)
    for key,r in rec['files'].items():
        assert key==f"{r['raw']:03}_{r['camera']}.png"
        assert sha(out/'corrected'/key)==r['corrected']
        assert sha(r['native_path'])==r['native']
        assert (r['raw']%5==4)
    for folder in ('rays','depth'):
        for key,h in rec[folder].items():
            path=out/folder/key
            assert sha(path)==h
            if folder=='depth':
                receipt=read(path.with_suffix('.json'))
                assert receipt['step']==rec['step'] and receipt['delete_a3_max']==0 and receipt['sha256']==h
    passlog=read(out/'rays/pass.json')
    assert passlog['files']==rec['rays'] and passlog['checkpoint']==rec['checkpoint']
    assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=1_000_000_000

def collect(tag,base,out):
    import torch
    assert torch.cuda.is_available(), 'Real GPU required for capture'
    start=time.monotonic()
    torch.set_num_threads(2)
    p,h,rows,baseline=bind(base,tag)
    if (out/'manifest.json').exists():
        rec=read(out/'manifest.json')
        assert rec['checkpoint']==h and rec['evaluation']==baseline
        check_records(out,rec,tag)
        print('ALREADY_PASS',tag,h)
        return
    assert verify(p,STEPS[tag])['sha256']==h
    _,_,views=c.check_sources()
    calibrate,prepare=c.color_functions()
    params=prepare(G,c.H15)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Preserve incomplete attempt and use --out to select a fresh location')
    assert shutil.disk_usage(out).free>1_100_000_000
    for name in ('setup','corrected','depth','rays','supplement'):(out/name).mkdir()
    b,tags,phase=restore(p,STEPS[tag],out/'setup')
    assert len(b.static.research_uid)==1812464 and len(b.dynamic.research_uid)==997952
    grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
             torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    files={};tracks={};evidence={};terms=[];absent=[]
    tasks=[]
    def completed():
        key,item,dh=tasks.pop(0).result()
        assert key not in files
        files[key]=item
        if dh is not None:evidence[key[:-4]+'.npz']=dh
        if len(files)%12==0 or len(files)==len(stages(tag)):
            print('PROGRESS',tag,len(files),len(tracks),len(evidence),round(time.monotonic()-start,1),flush=True)
    with torch.no_grad(),phase(True,'scale_holdout_evidence'),ThreadPoolExecutor(max_workers=3) as workers:
        for i,k in stages(tag):
            row=views[i,k]
            stem=f'{i:03}_{k}'
            cam=n.hi_camera(b.scene.get_physical(i,k),grid,row)
            assert abs(cam.timestamp-row['model_timestamp'])<1e-7 and cam.raw%5==4
            road=(i,k) in c.ROAD
            pkg=b.render(cam,aux=road)
            frame=c.image(pkg)
            tracks.update(rays(b,cam,pkg,tags,stem,out/'rays'))
            dep=deleted(b,cam,pkg,tags) if road else None
            del pkg
            if road:
                parts=road_terms(b,cam,dep[0],tag)
                terms.extend(parts)
                keep={u['beam'] for u in parts}
                absent.extend(dict(raw=i,camera=k,beam=u['beam']) for u in CHANGES
                              if u['raw']==i and u['beam'] not in keep)
            tasks.append(workers.submit(finish,out,base/tag/'evaluation',rows,row,frame,dep,
                                        calibrate,params,STEPS[tag]))
            if len(tasks)>=5:completed()
        while tasks:completed()
    elapsed=time.monotonic()-start
    proof=dict(files=tracks,source=sha(__file__),checkpoint=h,ray_index=PIN[REF/'index.json'],
       road_terms=terms,road_absent=absent,elapsed=elapsed,optimizer_updates=0,boot=boot(),
       gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    save(out/'rays/pass.json',proof)
    size=sum(q.stat().st_size for q in out.rglob('*') if q.is_file())
    result=dict(proof,status='PASS',sources=sources(),tag=tag,step=STEPS[tag],evaluation=baseline,
        checkpoint_path=str(p),base=str(base),cameras=list(CAMS),resolution=[960,640],
        held=sorted(set(i for i,k in stages(tag))),views=len(files),files=files,rays=tracks,depth=evidence,
        calibration_checkpoint=c.H15,fit=sha(G/'15k/appearance/supported.npz'),payload_bytes=size,
        notes=['Native PNGs are those from the scale cold export. Added replay raw044 is saved in supplement.',
            'Corrected RGB uses a fixed H15 training-only fit without any new calibration or changed geometry.',
            'Each ray file follows the original registration index with two pixel conventions and the original sample order.',
            'Z is conditional optical depth in metres. delete_rgb is calibrated uint8 RGB. a3 deletion is rendered in 13 fixed views for full milestones.',
            'road_terms uses the original 27 D15/H15 change beams as an auxiliary diagnostic.'])
    check_records(out,result,tag)
    save(out/'manifest.json',result)
    print('PASS',tag,len(files),len(tracks),len(evidence),size,sha(out/'manifest.json'),flush=True)

def check_cpu():
    # No model loading. Verify the binding to the previously rendered H15
    # holdout images, both ray conventions and the old calibration arithmetic.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
    refs,manifest,views=c.check_sources()
    calibrate,prepare=c.color_functions()
    params=prepare(G,c.H15)
    originals=read(W/B7.name/'H15/pass.json')
    assert originals['ray_index']==PIN[REF/'index.json'] and originals['checkpoint']==c.H15
    assert len(packets('replay'))==16 and len(packets('35000'))==108
    assert {k:len(expected(k)[0]) for k in STEPS}==dict(replay=12,**{n:117 for n in STEPS if n!='replay'})
    for key,h in packets('35000').items():
        tag,xy=ray_spec(key,h)
        path=W/B7.name/'H15'/key
        assert sha(path)==originals['files'][key]
        with np.load(path,allow_pickle=False) as p:
            assert set(p.files)=={'z','owner','static','alpha','solo_z','solo_alpha'}
            assert all(p[k].shape==xy.shape[:2] for k in p.files)
    for i,k in stages('replay'):
        stem=f'{i:03}_{k}'
        base=n.ROOT/'H15'
        src=base/(stem+'.npz')
        assert sha(src)==manifest['files'][src.name]['sha']
        frame=n.decoded(src.read_bytes())
        img=calibrate(views[i,k],*frame,*params)
        path=base/'corrected'/(stem+'.png')
        assert sha(path)==refs[i,k] and np.array_equal(cv2.imread(str(path),1)[:,:,::-1],img)
    assert not torch.cuda.is_initialized()
    print('CPU_PASS',len(refs),'views',len(packets('35000')),'packets',len(c.ROAD),'road',sha(__file__))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=['check','15111',*STEPS])
    p.add_argument('--base',type=Path,default=ROOT/'scale')
    p.add_argument('--out',type=Path)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if args.tag=='check':return check_cpu()
    tag='replay' if args.tag=='15111' else args.tag
    out=(args.out or ROOT/'eval'/tag).resolve()
    base=args.base.resolve()
    if args.verify:
        _,pin,_,baseline=bind(base,tag)
        rec=read(out/'manifest.json')
        assert rec['checkpoint']==pin and rec['evaluation']==baseline
        check_records(out,rec,tag)
        print('VERIFIED',tag,sha(out/'manifest.json'))
    else:
        with slot():collect(tag,base,out)
if __name__=='__main__':main()

