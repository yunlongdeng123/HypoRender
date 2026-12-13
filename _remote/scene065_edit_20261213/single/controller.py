"""Windowed video inference from one edited variable. Hold the shared GPU lock when invoking this script."""
import argparse,hashlib,json,sys,subprocess,time,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import gpu_queue as q
from scene import SHA,read,save,sha

def inputs():
    return {f:sha(HERE/f) for f in ('../recam_bridge.py','../gpu_backend.py','../gpu_queue.py',
                                   'capture_one.py','native.py','speed.json','window.py')}

def same(gpu):
    assert gpu==q.device(idle=True)
    assert Path('/proc/1/stat').read_text().split()[21]==start

def launch(mode,case,method,offset=0,steps=12):
    same(gpu)
    assert pins==inputs()
    args=[q.RECAM,'-Bu',HERE/'window.py',mode,root,case,'front',method,str(offset)]
    if mode=='smoke':args.extend(['--steps',str(steps)])
    record=root/'logbook'/f'{time.time_ns()}_{case}_{method}_{offset}_{mode}'
    record.mkdir(parents=True)
    info=dict(mode=mode,case=case,method=method,raw_start=offset,command=list(map(str,args)),time=time.time(),hardware=gpu,pins=pins)
    save(record/'command.json',info)
    print('START',record.name,flush=True)
    with (record/'worker.log').open('xb') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=q.env(q.RECAM),stdin=subprocess.DEVNULL)
        save(root/'status.json',dict(info,worker=proc.pid,controller=os.getpid(),state='running',log=str(record/'worker.log')))
        rc=proc.wait()
    if rc!=0:
        print((record/'worker.log').read_text(errors='replace')[-950:],flush=True)
        raise RuntimeError(f'worker exit {rc}')
    path=root/'recam'/case/'front'/method/str(offset)/('entry' if mode=='smoke' and steps==1 else mode)/'complete.json'
    proof=read(path)
    assert proof['identity']['raw_start']==offset and proof['hardware']==gpu and proof['identity']['checkpoint_sha256']==SHA
    assert proof['identity']['code']['single']==pins['window.py'] and proof['identity']['method']==method
    assert proof['identity']['case']==case and proof['identity']['steps']==(50 if mode=='formal' else steps)
    assert proof['phase']==mode and len(proof['frames'])==121
    assert inputs()==pins
    r=dict(path=str(path),sha256=sha(path),cuda=proof['real_cuda_sampling_seconds'])
    save(record/'done.json',r)
    print('VERIFIED',case,mode,offset,r['cuda'],flush=True)
    return r,proof

def smoke():
    prior=root.parents[1]/'gpu_runs/scene065_02'
    assert read(prior/'smoke_gate.json')['requirements']['paired_cuda_seconds']>=600
    r1,a=launch('smoke','a9_speed','native')
    r2,b=launch('restore','a9_speed','native')
    assert b['cold_restore_all_frame_hashes_equal'] and b['cold_restore_receipt_sha256']==r1['sha256']
    assert [f['rgb_sha256'] for f in a['frames']]==[f['rgb_sha256'] for f in b['frames']]
    assert r1['cuda']+r2['cuda']>=600
    r3,d=launch('smoke','ego_right_1','native',steps=1)
    assert d['identity']['offset_m']==1. and b['identity']['offset_m']==0.
    assert all(v['identity']['dependencies']==a['identity']['dependencies'] for v in (b,d))
    save(root/'gate.json',dict(hardware=gpu,start=start,inputs=pins,smoke=r1,replay=r2,entry=r3,checkpoint=SHA,
                                paired_seconds=r1['cuda']+r2['cuda'],identical_frames=121,engineering_steps=25))

def gate():
    v=read(root/'gate.json')
    assert v['paired_seconds']>=600 and v['hardware']==gpu and v['start']==start and v['inputs']==pins
    for key in ('smoke','replay','entry'):
        assert v[key]['sha256']==sha(v[key]['path'])
    return sha(root/'gate.json')

def publish(case,method,count=199):
    import numpy as np
    from PIL import Image
    assert count in (121,199)
    outputs=root/'outputs'/case/'recam/front'
    window_proofs=[]
    windows=[]
    for step in ([0,78] if count==199 else [0]):
        path=root/'recam'/case/'front'/method/str(step)/'formal/complete.json'
        rec=read(path)
        ident=rec['identity']
        assert ident['method']==method and ident['case']==case and ident['camera']=='front'
        assert ident['steps']==50 and ident['seed']==0 and ident['raw_start']==step and rec['hardware']==gpu
        assert ident['code']['single']==pins['window.py'] and ident['checkpoint_sha256']==SHA
        assert rec['phase']=='formal' and len(rec['frames'])==121
        assert rec['video']['frames']==121 and sha(rec['pair_path'])==ident['pair_sha256']
        assert [r['key'] for r in rec['frames']]==[f'raw{i:03d}' for i in range(step,step+121)]
        assert all(sha(r['path'])==r['sha256'] for r in rec['frames'])
        windows.append(rec['frames'])
        window_proofs.append(dict(complete=sha(path),cuda_seconds=rec['real_cuda_sampling_seconds'],
                                  start=step,peak_bytes=rec['peak_reserved_bytes'],pair_sha=ident['pair_sha256']))
    overlap=[]
    def pixels(r):
        with Image.open(r['path']) as im:return np.asarray(im,dtype='f')
    def diff(a,b):return float(abs(pixels(a)-pixels(b)).mean())
    report=None
    if count==199:
        for i in range(78,121):
            overlap.append(diff(windows[0][i],windows[1][i-78]))
        jumps=[diff(windows[0][i-1],windows[1][i-78]) for i in range(79,121)]
        # Select a seam inside the central half of the shared context only.
        seam=min(range(89,111),key=lambda i:jumps[i-79]+.1*abs(99-i))
        report=dict(first_of_second=seam,overlap=43,overlap_mae=overlap,
                    midcut_mae=jumps[99-79],cut_mae=jumps[seam-79],
                    before_mae=diff(windows[0][seam-2],windows[0][seam-1]),
                    after_mae=diff(windows[1][seam-78],windows[1][seam-77]))
        selected=windows[0][:seam]+windows[1][seam-78:]
    else:selected=windows[0]
    rows=[dict(raw=i,path=r['path'],sha256=r['sha256']) for i,r in enumerate(selected)]
    assert len(rows)==count and all(r['key']==f'raw{i:03d}' for i,r in enumerate(selected))
    doc=dict(case=case,method='recam',input_method=method,camera='front',checkpoint=SHA,rows=rows,
             gate_sha256=gate(),windows=window_proofs,join=report,frames=count,training=0)
    if (outputs/'complete.json').exists():
        prev=read(outputs/'complete.json')
        assert prev['input_method']==method
        if prev['frames']>count:return
        if prev['frames']==count:assert prev==doc
    save(outputs/'complete.json',doc)
    print('PUBLISHED',case,count,report and report['first_of_second'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('commands',nargs='+')
    args=p.parse_args()
    assert __debug__
    root=args.root.resolve(strict=True)
    gpu=read(root.parents[1]/'gpu_runs/scene065_02/binding.json')['hardware']
    start=Path('/proc/1/stat').read_text().split()[21]
    pins=inputs()
    try:
        for cmd in args.commands:
            if cmd=='smoke':
                smoke()
                continue
            case,method,step=cmd.split('/')
            gate()
            assert (case,method) in (('a9_speed','native'),('ego_right_1','native'),('a7_delete','candidate'),('a7_delete','qwen'))
            assert step in ('0','78')
            launch('formal',case,method,int(step))
            publish(case,method,121 if step=='0' else 199)
        save(root/'status.json',dict(state='done',commands=args.commands,time=time.time()))
    except BaseException as e:
        save(root/'status.json',dict(state='failure',commands=args.commands,error=repr(e),time=time.time()))
        raise
