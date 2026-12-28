"""Raw 5K physical capture with the fixed B7 beam set. Does not fit or apply a color head.
python -Bu init_eval/capture.py check
python -Bu init_eval/capture.py D05
python -Bu init_eval/capture.py I05 --checkpoint /absolute/path/complete_005000.pt
"""
import contract5 as k
from pathlib import Path
import argparse,sys,os,shutil,time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(k.B6))
import fixed as f
e=f.mod('physical_960_capture',k.PROJECT/'eval/capture.py')
import numpy as np,cv2
cv2.setNumThreads(1)
assert k.STAGES==e.stages('20000') and k.ROAD==list(e.c.ROAD)
assert set(k.RAYS)==set(e.packets('20000'))
n=e.n
SAMPLES=(44,119,194)
REF=k.read(k.D/'appearance/capture.json')
assert REF['checkpoint']==k.PIN and REF['capture']==f.sha(n.CAP)
def body(row):
    for key in ('valid','instance','semantic'):
        assert f.sha(row[key])==row['input_sha256'][key]
    labels=cv2.imread(row['instance'],-1)
    valid=cv2.imread(row['valid'],0)>0
    sem=np.load(row['semantic'],allow_pickle=False)
    mask=(labels==12)&valid&(sem>=13)&(sem<=18)
    assert mask.shape==(320,480) and mask.any()
    core=cv2.erode(mask.astype('B'),np.ones((3,3),'B'))>0
    return mask,core
def capture_body(p,actors,row,path):
    # One sample at the even child of each physical 480 mask pixel.
    mask,core=body(row)
    y,x=np.nonzero(mask)
    def take(t):return t.detach().cpu().numpy()[2*y,2*x]
    d=dict(y=y,x=x,core=core[y,x],alpha=take(p['alpha'][0]),static=take(p['feature'][4]),
           owner=take(p['feature'][5+actors.index(12)]))
    assert np.max(d['owner']+d['static']-d['alpha'])<1.e-4
    e.c.archive(path,d)
    return k.sha(path)
def old(i,c):
    name=k.stem(i,c)+'.npz'
    p=k.D/'appearance'/name
    assert k.sha(p)==REF['files'][name]['sha']
    return n.to8(n.cap.decoded(p.read_bytes())[0])
def replay(b,row,tag):
    i,c=row['raw'],row['camera']
    first=n.to8(n.cap.frame(b,row)[0])
    second=old(i,c) if tag=='D05' else n.to8(n.cap.frame(b,row)[0])
    err=cv2.absdiff(first,second)
    obs=dict(raw=i,camera=c,reference='archived_raw480' if tag=='D05' else 'repeat_raw480',
             max=int(err.max()),mae=float(err.mean()),pixels=k.hashlib.sha256(first.tobytes()).hexdigest())
    assert obs['max']<=1 and obs['mae']<.0001,obs
    return obs
def finish(out,row,rgb,dep):
    i,c=row['raw'],row['camera']
    name=k.stem(i,c)
    h=e.png(out/'pred'/(name+'.png'),n.to8(rgb))
    rec=dict(raw=i,camera=c,model_timestamp=row['model_timestamp'],native=h)
    depth=None
    if dep is not None:
        fields,dx=dep
        fields['delete_rgb']=n.to8(dx[0])
        path=out/'depth'/(name+'.npz')
        e.c.archive(path,fields)
        depth=k.sha(path)
        k.save(path.with_suffix('.json'),dict(sha256=depth,step=5000,shape=[640,960],camera=c,stem=name,
                time=row['model_timestamp'],delete_a3_max=0))
    return name,rec,depth
def check():
    k.single()
    rows=n.cap.views()
    for name,h in k.RAYS.items():e.ray_spec(name,h)
    counts=[int(body(rows[q])[0].sum()) for q in k.BODY]
    assert counts==[389,547,516,473,569,513,498,376]
    for i in SAMPLES:
        for c in k.CAMS:
            assert old(i,c).shape==(320,480,3)
    assert 'torch' not in sys.modules or not sys.modules['torch'].cuda.is_initialized()
    print('CHECK',len(k.STAGES),len(k.RAYS),len(k.ROAD),counts,k.sha(__file__))
def collect(tag,path,runtime,out):
    import torch
    from time import monotonic
    start=monotonic()
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    if (out/'manifest.json').exists():
        stamp=k.verify(out,tag,full=True)
        assert stamp['checkpoint']==k.read(path.with_suffix('.pt.json'))['sha256']
        print('ALREADY_PASS',tag,stamp['checkpoint'])
        return
    assert not out.exists() or not any(out.iterdir()), 'Keep prior output and use --out to retry'
    assert k.sha(runtime/'base_code/pair_render.py')=='252ece576d1b3d8574ccdb780685fb904c801791d5827d512602e1669c8978cc'
    pin=f.verify(path,5000)['sha256']
    assert (pin==k.PIN)==(tag=='D05')
    assert k.read(runtime/'config_C.json')['neg_fov']==False
    if tag=='D05':assert runtime==k.D/'runtime'
    if tag=='I05':
        assert k.sha(k.JOB/'init/plan.npz')==k.read(k.PROJECT/'plan.json')['plan']
    out.mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(out).free>1_100_000_000
    for name in ('setup','pred','rays','depth','body'):(out/name).mkdir()
    # Bind the restore loader only to this run. Checkpoint.restore verifies
    # source hashes, original protocol and model configuration before use.
    f.R=e.R=runtime
    b,actors,phase=e.restore(path,5000,out/'setup')
    from pair_render import settings
    assert 12 in actors and 4 in actors
    rows=n.cap.views()
    grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
        torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    files={};rays={};depth={};body_data={};terms=[];absent=[];checks=[];tasks=[]
    def complete():
        name,item,dh=tasks.pop(0).result()
        files[name+'.png']=item
        if dh:depth[name+'.npz']=dh
        if len(files)%21==0 or len(files)==117:
            print('PROGRESS',tag,len(files),len(rays),len(depth),round(monotonic()-start,1),flush=True)
    with phase(True,'init_physical_5k'),torch.no_grad(),ThreadPoolExecutor(max_workers=1) as workers:
        for i,c in k.STAGES:
            name=k.stem(i,c)
            row=rows[i,c]
            if i in SAMPLES:checks.append(replay(b,row,tag))
            cam=n.hi_camera(b.scene.get_physical(i,c),grid,row)
            assert cam.raw%5==4 and abs(cam.timestamp-row['model_timestamp'])<1.e-7
            opt=settings(cam,b.args,b.static.active_sh_degree)
            np.testing.assert_array_equal(np.float32([opt.tanfovx,opt.tanfovy]),np.float32([480/cam.fx,320/cam.fy]))
            road=(i,c) in k.ROAD
            p=b.render(cam,aux=road)
            rgb=e.c.image(p)[0]
            rays.update(e.rays(b,cam,p,actors,name,out/'rays'))
            if (i,c) in k.BODY:
                body_data[name+'.npz']=capture_body(p,actors,row,out/'body'/(name+'.npz'))
            dep=e.deleted(b,cam,p,actors) if road else None
            del p
            if road:
                parts=e.road_terms(b,cam,dep[0],tag)
                terms.extend(parts)
                keep={v['beam'] for v in parts}
                absent.extend(dict(raw=i,camera=c,beam=u['beam']) for u in e.CHANGES if u['raw']==i and u['beam'] not in keep)
            tasks.append(workers.submit(finish,out,row,rgb,dep))
            if len(tasks)>=3:complete()
        while tasks:complete()
    cost=monotonic()-start
    proof=dict(checkpoint=pin,source=k.sha(__file__),contract=k.sha(k.__file__),step=5000,
        ray_index=k.sha(k.REF/'index.json'),optimizer_updates=0,road_terms=terms,road_absent=absent,
        elapsed=cost,boot=f.boot(),gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    k.save(out/'rays/pass.json',dict(proof,files=rays))
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    assert size<=1_000_000_000
    result=dict(proof,status='PASS',tag=tag,camera_response='raw',files=files,rays=rays,depth=depth,body=body_data,
        runtime=str(runtime),protocol=k.sha(runtime/'protocol.json'),config=k.sha(runtime/'config_C.json'),
        checkpoint_path=str(path),resolution=[960,640],held=k.HELD,cameras=k.CAMS,views=len(files),fit=None,
        plan=k.sha(k.JOB/'init/plan.npz') if tag=='I05' else None,payload_bytes=size,replay_480=checks,
        static_points=len(b.static.research_uid),dynamic_points=len(b.dynamic.research_uid),views_sha=n.cap.VIEWS_SHA,
        input_pins={str(p):v for p,v in k.PINS.items()})
    k.verify(out,tag,result,full=True)
    k.save(out/'manifest.json',result)
    print('PASS',tag,len(files),len(rays),len(depth),len(body_data),size,k.sha(out/'manifest.json'),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=['check',*k.EXPERIMENTS])
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--runtime',type=Path,default=k.D/'runtime')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    dst=a.out or k.ROOT/a.tag
    if a.tag=='check':check()
    elif a.verify:
        k.single()
        k.verify(dst,a.tag,full=True)
        print('VERIFIED',a.tag,k.sha(dst/'manifest.json'))
    else:
        if a.tag=='I05' and not a.checkpoint:parser.error('I05 requires --checkpoint')
        with e.slot():collect(a.tag,a.checkpoint or k.SOURCE,a.runtime.resolve(),dst.resolve())

