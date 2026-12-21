"""Bounded serial probes, separate from image generation. Never runs during another GPU job."""
from pathlib import Path
import time,sys,os,subprocess,fcntl,json
import dispatch as d
H=d.D/'driving'
U=d.W/'scene065_cut_20261219/trackerlab/diag'
def main():
    d.ensure(d.sha(U/'run.sh')=='669a533237e795fe07da689111aa313b5a8ca836a35605986375f094b7e3fa04','launcher')
    d.ensure(d.sha(H/'paired_parsers.json')=='e43da64161934a82227737f0979a6baec8626f8e6f54d871221379acc51c8810','paired preprocessing')
    pin=d.read(H/'paired_parsers.json')
    d.ensure(pin['source']==d.sha(H/'paired_inputs.json') and pin['script']==d.sha(d.A.parent/'driving_probe.py'),'binding')
    selected=sys.argv[1:] or ['uniad','vad','sd']
    d.ensure(len(selected)==len(set(selected)) and set(selected)<={'uniad','vad','sd'},'names')
    d.out=H/('trials_'+str(time.time_ns()))
    d.out.mkdir()
    d.state('queue',gpu=d.identity(),stages=selected,inputs=pin['source'])
    print('OUTPUT',d.out,flush=True)
    with (H/'driving.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failures=[]
        start=time.monotonic()
        while True:
            ok,state=d.ready()
            if ok:
                with d.SHARED.open('rb') as gate:
                    try:fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(2)
                        continue
                    time.sleep(1)
                    if not d.ready()[0]:continue
                    d.fd=gate.fileno()
                    d.state('acquired',gpu=d.identity())
                    for name in selected:
                        out=d.out/(name+'.json')
                        try:
                            script=os.path.relpath(d.A.parent/'driving_probe',U)
                            d.execute(name,'/bin/bash',[str(U/'run.sh'),'cuda',name,script,str(out)],True,2400)
                            data=d.read(out)
                            d.ensure(data['calls']==187 and data['model']==name and data['inputs']==pin['source'],'output')
                            d.state('verified',stage=name,sha256=d.sha(out),elapsed=data['elapsed'],peak=data['peak_mib'])
                        except Exception as exc:
                            d.state('failed',stage=name,error=str(exc))
                            failures.append(name)
                            if isinstance(exc,subprocess.TimeoutExpired):raise
                    break
            if time.monotonic()-start>43200:raise TimeoutError('waiting for slot')
            time.sleep(3)
        for name in selected:
            if name in failures:continue
            try:
                d.execute(name+'_score',d.P,['action_score.py',str(d.out/(name+'.json')),
                      str(d.out/(name+'_score.json'))],False,180,d.A.parent)
                d.state('done',stage=name)
            except Exception as exc:
                failures.append(name)
                d.state('failed',stage=name,error=str(exc))
        d.state('finished',failures=failures)
        d.ensure(not failures,'run failures')
if __name__=='__main__':main()
