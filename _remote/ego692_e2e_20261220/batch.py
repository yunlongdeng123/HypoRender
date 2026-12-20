"""Explicit opt-in GPU probe queue, one independent process per history.
Without --execute this audits every input and never loads a policy or CUDA.
"""
from pathlib import Path
import argparse, sys, subprocess as sp, hashlib, json, os, fcntl, time
from score import BASE, hashfile, read, scores, np
from observation import FRONT, BACK, load

MODELS=('stp3','uniad','vad','sparsedrive')
ANCHORS=(70,80,90,96)
def dump(p,v):
    tmp=p.with_suffix('.writing')
    with tmp.open('w') as f:
        json.dump(v,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def manifest(models,verify=True):
    packet={}
    for raw in range(35,131):
        p=BASE/'full'/f'raw{raw:03d}.json'
        box=json.loads(p.read_bytes())
        assert box['projection']=='full-height-v2' and box['missing']==list(BACK)
        assert box['source']=='91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
        if verify:
            imgs,state=load(raw,BASE/'full')
            assert not any(imgs[c].any() for c in BACK)
            assert all(imgs[c].std()>5 for c in FRONT)
            assert state['command']==2 and min(box['age_s'].values())>=0
        packet[raw]=hashfile(p)
    cfg={}
    for m in models:
        exe=Path((BASE/m/'python.txt').read_text().strip())
        assert exe.is_file() and os.access(exe,os.X_OK)
        files=[BASE/m/'adapter.py']
        if m=='sparsedrive': files.append(BASE/m/'model_runtime.py')
        cfg[m]=dict(executable=str(exe),adapter_files={f.name:hashfile(f) for f in files})
    common={f:hashfile(BASE/f) for f in ['policy.py','score.py','batch.py','observation.py','clocks.json','prepare.py','calibration.json','history_probe.py','crop_probe.py']}
    assert json.loads((BASE/'calibration.json').read_text())['camera_geometry_ok']
    return dict(packets=len(packet),rgb_files=3*len(packet),common=common,models=cfg,
        packet_digest=hashlib.sha256(json.dumps(packet,sort_keys=True).encode()).hexdigest())

def plan_diff(x,y):
    assert x['model']==y['model'] and x['anchor']==y['anchor']
    assert [i['packet'] for i in x['steps']]==[i['packet'] for i in y['steps']]
    return float(np.linalg.norm(np.array(x['steps'][-1]['xy'])-y['steps'][-1]['xy'],axis=1).max())

def gate(bench,replay):
    probes=bench['results']
    assert [r['raw'] for r in probes]==list(ANCHORS)
    issues=[]
    if replay>.05:issues.append('cold replay exceeds 5 cm')
    for row in probes:
        if row['bounded']['first_error']>.5 or row['bounded']['tracking_error']>1.0:
            issues.append('raw%03d: check feasibility and input domain'%row['raw'])
    return issues

def evaluate(name,root,cfg,run_short):
    out=root/name
    out.mkdir(exist_ok=True)
    def one(raw,suffix=''):
        file=out/(str(raw)+suffix+'.json')
        if not file.is_file():
            tag=str(time.time_ns())
            tmp=file.with_suffix('.'+tag+'.partial')
            cmd=[cfg['models'][name]['executable'],'-Bu',str(BASE/'policy.py'),name,
                 str(raw),str(tmp),'--device','cuda']
            if suffix=='_blind':cmd.append('--blind')
            with file.with_suffix('.'+tag+'.log').open('xb') as log:
                sp.run(cmd,cwd=BASE,check=True,stdout=log,stderr=sp.STDOUT)
            read(tmp)
            if manifest(tuple(cfg['models']),False)!=cfg: raise RuntimeError('sources or observations changed')
            tmp.replace(file)
        x=read(file)
        assert (x['device'],x['anchor'],x['model'],x['blind'])==('cuda',raw,name,suffix=='_blind')
        return file
    first=one(70)
    replay=plan_diff(read(first),read(one(70,'_replay')))
    inputs=[first]+[one(r) for r in ANCHORS[1:]]
    probe=scores(inputs)
    issues=gate(probe,replay)
    blind=plan_diff(read(first),read(one(70,'_blind')))
    receipt=dict(probe=probe,issues=issues,cold_replay_max_m=replay,black_image_max_m=blind,
                 sequence_eligible=not issues,sequence=None)
    if name=='vad':
        for variant in ['history_probe','crop_probe']:
            file=out/(variant+'.json')
            if not file.exists():
                tmp=file.with_suffix('.'+str(time.time_ns())+'.partial')
                with tmp.with_suffix('.log').open('xb') as log:
                    sp.run([cfg['models'][name]['executable'],'-Bu',str(BASE/(variant+'.py')),str(tmp),'--device','cuda'],
                           cwd=BASE,check=True,stdout=log,stderr=sp.STDOUT)
                tmp.replace(file)
            control=json.loads(file.read_bytes())
            assert control['adapter']==read(first)['adapter'] and control['device']=='cuda'
            assert control['script']==hashfile(BASE/(variant+'.py'))
            assert control['steps'][-1].get('packet',control['steps'][-1].get('full'))==read(first)['steps'][-1]['packet']
            receipt[variant]=control['steps'][-1]['xy']
    cpu=BASE/('cpu/stp3' if name=='stp3' else name)/'70.json'
    if cpu.is_file():
        receipt['cpu_gpu_max_m']=plan_diff(read(cpu),read(first))
    dump(out/'result.json',receipt)
    if run_short and not issues:
        receipt['sequence']=scores([one(0)])
        dump(out/'result.json',receipt)
    return dict(sequence_run=receipt['sequence'] is not None,issues=issues)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',choices=MODELS,nargs='+',default=MODELS)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--short',action='store_true',help='run 15 consecutive decisions only for eligible policies')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    os.chdir(BASE)
    args.out.mkdir(exist_ok=True,parents=True)
    if sp.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()!='fuse.s3fs':
        raise RuntimeError('mount cloud storage first')
    cfg=manifest(args.models)
    if not args.execute:
        dump(args.out/'preflight.json',dict(mode='cpu-only',anchors=ANCHORS,**cfg))
        print('dry-run OK',cfg['packets'],cfg['rgb_files'],list(cfg['models']))
        return
    devices=sp.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader'],text=True).strip()
    if not devices: raise RuntimeError('no GPU')
    lock=(BASE/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                      PYTHONHASHSEED='692',MALLOC_ARENA_MAX='2')
    contract=args.out/'contract.json'
    if contract.exists():
        assert json.loads(contract.read_bytes())==cfg
    else:dump(contract,cfg)
    summary={'devices':devices,'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'policies':{}}
    failed=False
    for m in args.models:
        try:
            summary['policies'][m]=evaluate(m,args.out,cfg,args.short)
        except Exception as exc:
            summary['policies'][m]=dict(failed=repr(exc))
            failed=True
        dump(args.out/'status.json',summary)
    if failed:raise SystemExit('see status.json and per-attempt logs')

if __name__=='__main__':main()
