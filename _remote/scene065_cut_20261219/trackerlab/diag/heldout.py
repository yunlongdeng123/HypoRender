"""Independent single-frame real vs unedited render checks, not intervention results."""
import sys, time, resource
from runtime import Policy, D, T, J, read
from sweep import measure, real, write, sha
def main(device,name):
    assert __debug__ and device=='cpu'
    policy=Policy(name,device)
    seq=real.frames(4)
    rows=[]
    for r in seq:
        raw=r['raw']
        if raw not in (44,54,84,114):continue
        for arm in ('real','native'):
            t0=time.monotonic()
            policy.reset()
            pred=policy.run(r,r['variants'][arm],seq[0])
            gt=real.truth(raw)
            targets=['a17','a3'] if raw<75 else ['a3','a9']
            row=dict(raw=raw,arm=arm,bgr=pred['bgr'],s=time.monotonic()-t0,
                     matches={actor:measure(pred,gt,actor) for actor in targets})
            print(raw,arm,[(k,v['score'],v['error_m'],v['hit']) for k,v in row['matches'].items()],flush=True)
            rows.append(row)
    assert len(rows)==8
    rec=dict(rows=rows,model=name,weights=policy.weight,mode='cpu_cold_heldout',
             inputs=sha(D/'real.json'),files={k:sha(D/k) for k in ['heldout.py','runtime.py','sweep.py','run.sh']},
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(D/('heldout_'+name+'.json'),rec)
if __name__=='__main__':main(*sys.argv[1:])
