"""Remote side of the 10K stop. Never powers off the host or schedules training."""
import json,subprocess,sys,os,time,fcntl,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import J,read,sha,save
def main():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    q=J/sys.argv[1]
    assert q.resolve().parent==J and q.name.startswith('q') and q.name[1:].isdigit()
    plan=read(q/'plan.json');hw=plan['hardware']
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if hw['boot']!=boot or sys.argv[2]!=boot:return 'CHANGED_BOOT'
    if not (q/'done.exit').exists():
        if not Path('/proc',str(plan['pid'])).exists():return 'INTERRUPTED'
        return 'WORKING'
    if read(q/'done.exit')!=0:return 'FAILED'
    if Path('/proc',str(plan['pid'])).exists():return 'EXITING'
    if not (J/'READY_FOR_CPU.json').is_file():return 'NO_EXPORT'
    stop=read(J/'STOP_AT_10000.json');done=read(J/'READY_FOR_CPU.json')
    fit=Path(plan['fit'])
    assert stop['fit']==str(fit) and done['queue']==q.name and done['boot']==boot
    assert done['step']==stop['step']==10000 and done['checkpoint']==stop['checkpoint']
    assert hw==stop['hardware'] and hw['pins']==sha(J/'bound.json')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    assert gpu==hw['gpu']
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():return 'BUSY'
    for live in Path('/proc').glob('[0-9]*/comm'):
        try:
            if live.parent.name==str(os.getpid()):continue
            if live.read_text().strip().startswith(('python','jupyter','torchrun','rsync','tar','rclone','scp','sftp','sha256sum','git','ffmpeg','tensorboard')):return 'BUSY'
        except FileNotFoundError:pass
    proof=read(fit/'F10.json')
    assert sha(fit/'F10.json')==done['proof'] and proof['updates']==0 and proof['views']==597
    assert sha(J/'F10/manifest.json')==proof['manifest'] and len(read(J/'F10/manifest.json')['files'])==597
    assert sha(J/'F10_contributions.json')==proof['dense'] and read(J/'F10_contributions.json')['views']==597
    assert not any((fit/k).exists() for k in ('15000','20000','25000'))
    if not (J/'delete_10k.json').is_file():
        if (J/'delete_10k.exit').exists():return 'EXTRA_EXPORT_FAILED'
        if not (J/'delete_10k.log').exists():
            with (J/'delete_10k.log').open('xb') as log:
                gpu_env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',EXPECTED_BOOT=boot,ACTUAL_GPU=gpu)
                subprocess.Popen(['bash','-c','/root/autodl-tmp/envs/drivingeditor/bin/python -IBu deletion_check.py --gpu; echo $? > "$1"','delete',str(J/'delete_10k.exit')],
                     env=gpu_env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,cwd=HERE)
        return 'EXPORTING'
    audit=read(J/'delete_10k.json')
    assert audit['checkpoint']==proof['checkpoint'] and audit['updates']==0 and len(audit['rows'])==16
    assert audit['plan']==sha(J/'delete_plan.json') and audit['code']==sha(HERE/'deletion_check.py')
    assert all(sha(J/'delete_10k'/('a%d.png'%r['actor']))==r['deleted'] for r in audit['rows'])
    key=J/'handoff_verified.json'
    with (J/'sequence.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not key.exists():
            assert sha(fit/'10000/complete_010000.pt')==proof['checkpoint']==done['checkpoint']
            save(key,dict(boot=boot,hardware=hw,step=10000,manifest=proof['manifest'],proof=done['proof'],
                checkpoint=proof['checkpoint'],contributions=proof['dense'],available=shutil.disk_usage(J).free))
        rec=read(key)
        assert rec['boot']==boot and rec['hardware']==hw and rec['checkpoint']==proof['checkpoint']
        if '--reserve' in sys.argv:
            save(J/'PAUSE_AFTER_STAGE',dict(reason='10K reached. No updates before verified GPU-free review.',boot=boot,sha256=sha(key)))
            os.sync()
    return 'VERIFIED'
if __name__=='__main__':print(main())
