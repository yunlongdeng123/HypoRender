"""Real sequential probe. Outputs live in a fresh workspace, original exports are read only."""
from pathlib import Path
import fcntl, os, subprocess, sys, time, json, traceback
A=Path(__file__).resolve().parent
P=A.parent/'temporal_pilot_20261212'
sys.path.insert(0,str(P))
import canonical as c
import temporal as t
import evaluate as e
from temporal import q,v,JOB,SOURCE,JOBS
import numpy as np
from PIL import Image

GPU='GPU-c53e61af-abd6-af9f-0c48-2bfbe5bd6b10'
BOOT='81f72984-0729-4646-82aa-ae9f1494dd76'
PROBE=(96,97,98,99,104,105,111,112,113,114,115,116,58,59,60,158,159,160,161,194,195,196,197,198)
PILOT=tuple(c.FRAMES)
THRESHOLDS=dict(fit_px=1.,bright=.03,gap=.55,tires=.65,p95_aligned=8.,max_aligned=12.,
  boundary_56_57=8.,max_target_mean=3.,min_target_iou=.94,stable_control_allowance=1.,max_target_recam=15.)
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(path)

def state(stage,**fields):
    save(A/(stage+'_state.json'),dict(time=time.time(),pid=os.getpid(),**fields))

def gpu():
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==BOOT
    s=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    assert s.split(',')[0].strip()==GPU
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    return int(s.split(',')[1]),pids

def acquire(stage):
    lock=(JOB/'queue/gpu.lock').open('a+')
    while True:
        free,pids=gpu()
        handoff=Path('/proc/343922/cmdline')
        try:
            waiting=handoff.is_file() and b'after_planner.py' in handoff.read_bytes() and not (JOB.parent/'streetworld_iteration_20261212/visual/live01/receipt.json').exists()
        except FileNotFoundError:
            waiting=False
        state(stage,status='queued',active=pids,handoff=waiting,free=free)
        if not waiting:
            fcntl.flock(lock,fcntl.LOCK_EX)
            free,pids=gpu()
            if not pids and free>=28200:
                print('GPU_LOCK',stage,time.ctime(),free,flush=True)
                return lock
            fcntl.flock(lock,fcntl.LOCK_UN)
        time.sleep(15)

def prepare(folder,ids):
    c.CANONICAL=folder
    c.FRAMES=tuple(ids)
    for i in ids:
        t.audit(i)
    return c.prepare()

def run(folder,ids,lock,timeout=26000):
    gpu()
    model='/root/autodl-tmp/models/Qwen/Qwen-Image-2.1'
    cmd=[q.PY,'-Bu','-m','motion_proj.worldsim_v9.reference_inference','--run',str(folder),
         '--group','C','--limit',str(len(ids)),'--model',model,'--model-receipt',model+'/download_receipt_20261201.json','--cap-gib','27']
    subprocess.run(cmd,env=q.environment(),check=True,timeout=timeout,pass_fds=(lock.fileno(),))

def verify(folder,j):
    pred=folder/j['output']
    record=q.read(pred.with_suffix('.json'))
    actual=record['effective_call']
    orig=q.read((SOURCE/j['output']).with_suffix('.json'))['effective_call']
    for key in ('prompt','seed','sampling','ordered_images','num_inference_steps','model_recipe'):
        assert actual[key]==orig[key],key
    assert actual['actual_image_metadata'][1]==orig['actual_image_metadata'][1]
    assert q.sha(folder/j['primary'])==j['new_source_binding']['primary_sha256']
    assert q.sha(SOURCE/j['primary'])==j['diagnostic_transform']['original_primary_sha256']
    assert np.isfinite(record['seconds']) and record['peak_reserved_gib']<27.1
    return dict(raw=j['raw'],seconds=record['seconds'],peak_gib=record['peak_reserved_gib'],output_sha256=q.sha(pred),
                input_sha256=q.sha(folder/j['primary']),reference_sha256=j['new_source_binding']['fixed_reference_sha256'])

def main():
    stage='smoke'
    save(A/'design.json',dict(probe=PROBE,pilot=PILOT,thresholds=THRESHOLDS,checkpoint=q.EXPECTED,
        plan=['canonical','matched_on_failure','two_sided_medoid_on_failure'],seed=42,steps=40,
        full=list(range(57,199)),original_roi=list(range(57)),start=time.time(),gpu=GPU,boot=BOOT))
    m=prepare(A/'probe',PROBE)
    replay=prepare(A/'cold',PROBE[:1])
    assert m['jobs'][0]==replay['jobs'][0]
    with acquire(stage) as lock:
        state(stage,status='probe',count=len(PROBE))
        run(A/'probe',PROBE,lock)
        items=[verify(A/'probe',j) for j in m['jobs']]
        seconds=sum(x['seconds'] for x in items)
        assert seconds>=600
        state(stage,status='cold',count=len(items))
        run(A/'cold',PROBE[:1],lock)
        cold=verify(A/'cold',replay['jobs'][0])
        assert items[0]['output_sha256']==cold['output_sha256']
        assert np.array_equal(v.rgba(A/'probe'/m['jobs'][0]['output']),v.rgba(A/'cold'/m['jobs'][0]['output']))
        save(A/'cold_complete.json',dict(probe=items,cold=cold,seconds=seconds,bytestream_equal=True,source=q.sha(Path(__file__))))
        state(stage,status='complete',seconds=seconds,cold=cold['seconds'])
        print('COLD_OK',seconds,cold,flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception:
        state('smoke',status='failed',traceback=traceback.format_exc()[-1800:])
        raise
