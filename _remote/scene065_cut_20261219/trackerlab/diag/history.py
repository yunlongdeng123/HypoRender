"""Small temporal diagnostic with real weights. Use a short, identical prefix."""
import sys,time,resource
from runtime import Policy,D,T,J,read
from sweep import measure, benchmark, world, write, sha, agree
from shift import ShiftAudit

def main(device,name):
    assert device=='cpu' and name in ('vad','sd')
    frames=read(T/'inputs.json')['frames']
    states=read(J/'work/diff115/L1/rollout.json')['states']
    sc=world.Scene()
    p=Policy(name,device)
    audit=ShiftAudit(p.model,name) if name=='vad' else None
    trace=[]
    def call(i,key,arm,split=False,skip=False):
        f=frames[i//5]
        v=next(r['variant'] for r in pixels if r['name']==arm) if i==75 else f['variants']['actual']
        if audit:audit.begin(split)
        o=p.run(f,v,frames[0],skip=skip)
        stats=audit.end() if audit else None
        if stats:
            assert stats['history']==(i!=60 and not skip) and stats['layers']==6
        m=measure(o,benchmark.actors(sc,states[i]),'a17',p.pre)
        row=dict(raw=i,name=key,bgr=o['bgr'],a17=m,plan=o['plan'],temporal=stats)
        trace.append(row)
        print(i,key,m,flush=True)
        return row
    pixels=[r for r in read(D/'pixels.json')['rows'] if r['raw']==75]
    for i in [60,65,70]:call(i,'history','actual')
    saved=p.snapshot()
    cases=['actual','detail','sham','nine']
    if audit:cases+=['split','without_bev','without_bev_split']
    for k in cases+['restore']:
        p.restore(saved)
        call(75,k,k if k in ('detail','sham','nine') else 'actual',k.endswith('split'),k.startswith('without_bev'))
    check=agree(trace[3],trace[-1])
    if audit:audit.close()
    write(D/('history_'+name+'.json'),dict(model=name,weights=p.weight,mode='cpu_short_prefix',
          trace=trace,restore=check,source=sha(D/'pixels.json'),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          files={k:sha(D/k) for k in ['history.py','shift.py','runtime.py','sweep.py','run.sh']}))
if __name__=='__main__':main(*sys.argv[1:])
