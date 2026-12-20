"""CPU, open-loop bounded brake pulses. Run with uniad/venv/bin/python -B trackerlab/gpu20/braking.py."""
from pathlib import Path
import itertools,sys,multiprocessing as mp
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
J=D.parents[1]
sys.path[:0]=[str(D),str(J)]
import world as w
from control_audit import replay,roster,sat_gap,filehash,END
names=['sd_live_native/L1','sd_straight_1/L1']
grid=dict(start=list(range(20,46,5)),decel_mps2=[2,2.5,3,3.5,4],ticks=[10,15,20,25,30,40,None])

def pulse(case):
    name,start,decel,ticks=case
    rows=history[name]
    first=rows[start]
    ego,v=first['actors']['ego'],first['speed']
    acc=rows[start-1]['applied']['accel']
    prev=roster(sc,start,'L1',ego)
    nearest={'a17':1e5,'a0':1e5}
    stop=None
    for i in range(start,END):
        c=rows[min(i,len(rows)-2)]['applied']
        dt=sc.t[i+1]-sc.t[i]
        target=-decel if ticks is None or i<start+ticks else c['accel']
        a=min(acc+6*dt,max(acc-6*dt,target))
        assert -6<=a<=2.5 and abs(a-acc)<=6*dt+1e-10
        ego,v,_=w.advance(ego,v,a,c['steer'],dt)
        acc=a
        if v<=1e-8 and stop is None:stop=i+1
        current=roster(sc,i+1,'L1',ego)
        for k in nearest:
            if k in current:nearest[k]=min(nearest[k],sat_gap(sc,i+1,current,k))
        hits=w.contacts(prev,current,sc.dims[i+1])
        prev=current
        if hits:break
    assert not hits or 'ego' in hits[0][:2]
    partner=next(x for x in hits[0][:2] if x!='ego') if hits else 'clear'
    return dict(start=start,decel_mps2=decel,ticks=ticks,end=i+1,partner=partner,hits=hits,
                end_mps=round(v,5),stop=stop,margin_m={k:round(q,5) if q<1e5 else None for k,q in nearest.items()})

def main():
    global history,sc
    assert __debug__
    sc=w.Scene()
    history={}
    sources={}
    for name in names:
        p=J/'work'/name/'rollout.json'
        history[name]=w.read(p)['states']
        sources[name]=filehash(p)
        check=replay(sc,'L1',history[name])
        print(name,'verified',check['end_raw'])
    for key in ['control_audit.py','../../world.py']:
        sources[key]=filehash(D/key)
    runs={}
    with mp.get_context('fork').Pool(3) as pool:
        for n in names:
            rows=pool.map(pulse,itertools.product([n],*grid.values()),chunksize=3)
            def count(rs):
                return dict(Counter(s['partner'] for s in rs))
            clear=[s for s in rows if s['partner']=='clear']
            runs[n]=dict(counts=count(rows),by_start={i:count(s for s in rows if s['start']==i) for i in grid['start']},rows=rows)
            print(n,runs[n]['counts'],runs[n]['by_start'],clear[:6],flush=True)
    w.write(D/'braking.json',dict(
        scope='Fixed L1 trajectory. Open-loop acceleration only. No rendering, new predictions or traffic reactions.',
        method='Use recorded states until start. Hold the negative target for ticks (null=through raw115), then resume the original acceleration target. Replay original steering. Extend both commands by holding the last recorded values. Enforce 6 m/s^3 slew and [-6,+2.5] m/s^2. world.advance with original timestamps.',
        scoring='First world.contacts event for any actor through raw115. The a17 and a0 margins are sampled separating-axis gaps after the intervention until first contact or raw115. clear means no contact within this finite horizon.',
        grid=grid,sha256=sources,runs=runs))

if __name__=='__main__':main()

