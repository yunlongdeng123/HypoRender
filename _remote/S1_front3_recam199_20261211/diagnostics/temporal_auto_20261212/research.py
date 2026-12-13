"""Coordinated research loop for an unchanged 35K scene and fixed appearance references."""
import os,sys,time,subprocess,traceback,fcntl,hashlib,json
from pathlib import Path
import smoke as s
from selection import A,P,q,e,v,np,save,evaluate,source,select,judge,PROBE,PILOT,HOLD,TARGET
from adapt import decide
PY=s.JOB.parent/'NovelView_video_priors_20261209/env/bin/python'
ALL=tuple(range(57,199))
NEW=tuple(i for i in ALL if i not in TARGET)
def stage(status,**fields):
    print(time.ctime(),status,fields,flush=True)
    s.state('research',status=status,**fields)

def done(folder):
    return len(list((folder/'groups/C/03_object').glob('raw*.json')))

def wait():
    pilot=evaluate(P/'canonical_inputs')
    assert sorted(pilot)==sorted(PILOT)
    collected={}
    while True:
        gate=q.read(A/'smoke_state.json')
        if gate['status']=='failed':
            raise RuntimeError(gate)
        if done(A/'probe')>len(collected):
            time.sleep(1)
            collected=evaluate(A/'probe')
            save(A/'progress_probe.json',dict(rows=list(collected.values()),pilot=list(pilot.values())))
        if gate['status']=='complete':
            break
        if not Path('/proc',str(gate['pid'])).is_dir():
            raise RuntimeError('No warmup worker')
        time.sleep(8)
    proof=q.read(A/'cold_complete.json')
    assert proof['seconds']>=600 and proof['bytestream_equal'] and proof['source']==q.sha(A/'smoke.py')
    assert proof['cold']['output_sha256']==proof['probe'][0]['output_sha256']
    collected=evaluate(A/'probe')
    assert sorted(collected)==sorted(PROBE)
    return {**pilot,**collected}

def recam(phase,lock):
    assert not s.gpu()[1]
    stage('recam_'+phase)
    subprocess.run([str(PY),'-Bu',str(A/'recam_full.py'),'--phase',phase],
        cwd=A,env={**os.environ,'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1'},
        check=True,timeout=9600,pass_fds=(lock.fileno(),))
    if phase=='smoke':
        gate=q.read(A/'recam/smoke_complete.json')
        assert gate['status']=='PASSED' and gate['cold_restore_all_frame_hashes_equal']
        assert {96,98,99,100,101,102,103,104,105}.issubset(set(gate['selected_raw']))
    else:
        d=q.read(A/'merged/complete.json')
        assert d['status']=='RECAM_199_COMPLETE' and len(d['rows'])==199

def snapshot(key,rows):
    # Preserve smoke selections if the global test later changes a probe frame.
    link=A/'selected'
    dest=A/('selection_'+key+'_'+hashlib.sha256(json.dumps([r['sha256'] for _,r in sorted(rows.items())]).encode()).hexdigest()[:16])
    dest.mkdir(exist_ok=True)
    if not link.is_symlink() or link.resolve()!=dest:
        assert not link.exists() or link.is_symlink()
        tmp=A/('.selection.'+str(os.getpid()))
        tmp.symlink_to(dest.name,target_is_directory=True)
        tmp.replace(link)
    select(rows)
    save(dest/'manifest.json',dict(rows=[q.read(dest/f'{i:03}/provenance.json') for i in sorted(rows)]))

def batch(dst,ids,lock):
    s.prepare(dst,ids)
    if done(dst)<len(ids):
        worker=subprocess.Popen([sys.executable,'-Bu',str(A/'research.py'),'--score',dst.name,str(os.getpid())],
            cwd=A,stdin=subprocess.DEVNULL)
        try:
            s.run(dst,ids,lock)
        finally:
            if worker.poll() is None and done(dst)<len(ids):
                worker.terminate()
            worker.wait(timeout=600)
    result=evaluate(dst)
    assert sorted(result)==sorted(ids)
    return result

def follow(folder,parent):
    n=len(q.read(folder/'manifest.json')['jobs'])
    count=-1
    while Path('/proc',parent).exists():
        if done(folder)>count:
            time.sleep(1)
            results=evaluate(folder)
            count=len(results)
            save(A/('progress_'+folder.name+'.json'),dict(count=count,total=n,rows=list(results.values())))
            if count==n:
                return
        time.sleep(10)

def main():
    stage('waiting_probe',new_calls=len(PROBE),existing_calls=len(PILOT),holdout=list(HOLD),remaining=len(NEW))
    archive=dict(holdout=HOLD,primary=PROBE,pilot=PILOT,remaining=NEW,strict=s.THRESHOLDS,
        recam=dict(raw095_120_peak=15,transition_172_173=15,seam_full=8.,window_starts=[0,78],cut_after=98),
        sources={p.name:q.sha(p) for p in A.glob('*.py')},pilot_sources={p.name:q.sha(p) for p in P.glob('*.py')})
    save(A/'protocol.json',archive)
    s.prepare(A/'hold',HOLD)
    initial=wait()
    with s.acquire('research') as lock:
        stage('holdout')
        held=batch(A/'hold',HOLD,lock)
        save(A/'initial_audit.json',judge(initial,PROBE+PILOT))
        stage('probe_review')
        probe,audit=decide({**initial,**held},'probe',lock)
        if not audit['passed']:
            stage('probe_requires_revision',errors=audit['errors'],bad=audit['bad'])
            return
        snapshot('probe',probe)
        if not (A/'recam/smoke_complete.json').exists():
            recam('smoke',lock)
        assert q.read(A/'recam/smoke_complete.json')['status']=='PASSED'
        stage('full_qwen',count=len(NEW))
        extra=batch(A/'full',NEW,lock)
        stage('full_review')
        current,audit=decide({**probe,**extra},'full',lock)
        if not audit['passed']:
            stage('full_requires_revision',errors=audit['errors'],bad=audit['bad'])
            return
        allframes={**{i:source(i) for i in range(57)},**current}
        assert sorted(allframes)==list(range(199))
        snapshot('full',allframes)
        recam('full',lock)
    stage('review')
    subprocess.run([sys.executable,'-Bu',str(A/'acceptance.py')],cwd=A,check=True,timeout=1200)
    report=q.read(A/'review/summary.json')
    stage('complete' if report['passed'] else 'recam_requires_revision',errors=report['errors'])

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--score':
        follow(A/sys.argv[2],sys.argv[3])
    else:
        with (A/'research.lock').open('a+') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                main()
            except Exception:
                stage('failed',reason=traceback.format_exc()[-1800:])
                raise
