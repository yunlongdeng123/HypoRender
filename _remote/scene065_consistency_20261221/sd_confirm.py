"""Rerun SD once. Persist the original tolerance checks even on a failed run."""
from pathlib import Path
import sys,os,json,time
A=Path(__file__).resolve().parent
H=Path('/root/autodl-tmp/_wsjob')/A.name/'driving'
U=H.parent.parent/'scene065_cut_20261219/trackerlab/diag'
def worker(dest):
    import driving_probe as bp
    import sweep
    assert bp.sha(Path(bp.__file__))==bp.read(H/'paired_parsers.json')['script']
    original=sweep.agree
    def observe(a,b):
        assert a['bgr']==b['bgr'] and a['raw']==b['raw']
        raw=a['raw']
        x,y=a['a17'],b['a17']
        try:
            checks=original(a,b)
            ok=True
        except AssertionError:
            ok=False
            checks=dict(raw=raw,max_plan_m=float(bp.np.max(bp.np.abs(bp.np.subtract(a['plan'],b['plan'])))),
                        local_abs=abs(x['local']-y['local']))
        checks.update(accepted=ok,primary=(39<=raw<=51),id=[x['id'],y['id']],
                   hit=[x['hit'],y['hit']],score=[x['local'],y['local']],error_m=[x['error_m'],y['error_m']])
        return checks
    sweep.agree=observe
    raw=dest/'repeat_data.json'
    bp.run('cuda','sd',raw)
    checks=[c for phase in bp.read(raw)['phases'] for c in phase['controls']]
    assert len(checks)==23 and len({a['raw'] for a in checks})==23
    failed=[x for x in checks if not x['accepted']]
    status=dict(source=bp.sha(raw),script=bp.sha(Path(__file__)),test=bp.sha(U/'sweep.py'),
               accepted=not failed,failed=failed,total=len(checks),
               max_score=max(c['local_abs'] for c in checks),max_plan=max(c['max_plan_m'] for c in checks))
    bp.write(dest/'validation.json',status)
    print(status,flush=True)
    if not failed:os.link(raw,dest/'sd.json')
def enqueue():
    sys.path.insert(0,str(A/'generation'))
    import dispatch as d,fcntl
    d.out=H/('sd_confirmation_'+str(time.time_ns()))
    d.out.mkdir()
    d.state('queue',gpu=d.identity(),script=d.sha(__file__))
    with (H/'driving.lock').open('a') as lock,(d.J/'controller.lock').open('a') as hold:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(hold,fcntl.LOCK_EX)
        d.ensure(d.sha(U/'run.sh')=='669a533237e795fe07da689111aa313b5a8ca836a35605986375f094b7e3fa04','environment')
        with d.acquire('sd_confirm') as d.fd:
            script=os.path.relpath(A/'sd_confirm',U)
            d.execute('sd','/bin/bash',[str(U/'run.sh'),'cuda','sd',script,str(d.out)],True,2400)
    result=d.read(d.out/'validation.json')
    if result['accepted']:
        d.execute('score',d.P,['action_score.py',str(d.out/'sd.json'),str(d.out/'sd_score.json')],False,300,A)
    d.state('finished',gate_passed=result['accepted'],failed=result['failed'])
if __name__=='__main__':
    if sys.argv[1:] == ['queue']:enqueue()
    elif sys.argv[1:3]==['cuda','sd']:worker(Path(sys.argv[3]))
    else:raise ValueError('mode')
