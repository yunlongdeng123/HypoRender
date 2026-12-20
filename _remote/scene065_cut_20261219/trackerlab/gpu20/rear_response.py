"""CPU-only a0 response sensitivity. Run uniad/venv/bin/python -B trackerlab/gpu20/rear_response.py."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
D=Path(__file__).resolve().parent
J=D.parents[1]
W=J.parent/'streetworld_iteration_20261212/wosac'
sys.path[:0]=[str(D),str(J),str(W)]
import idm
import world as w
from control_audit import filehash,roster,sat_gap
NAME='sd_straight_1/L1'
LAST=130
DELAY=5
PARAM=dict(headway=1.38,clearance=2.1,amax=1.8,comfort=2.6)
SWAP={'ego':'a0','a0':'ego'}

def swap(row):
    return None if row is None else {SWAP.get(k,k):v for k,v in row.items()}

def contacts(prev,now,dims):
    standard=w.contacts(prev,now,dims)
    if 'a0' in now:
        extra=w.contacts(swap(prev),swap(now),swap(dims))
        for a,b,t in extra:
            a,b=SWAP.get(a,a),SWAP.get(b,b)
            if 'a0' in [a,b] and not any(set(pair[:2])=={a,b} for pair in standard):
                standard.append([a,b,t])
    return sorted(standard,key=lambda x:x[-1])

def command(param,record):
    # Only a past observation of leader and follower is available to this function.
    rear,v,ego,ev,rear_length=record
    c,s=abs(w.unit(ego[2]-rear[2]))
    gap=(np.asarray(ego[:2])-rear[:2])@w.unit(rear[2])-.5*(rear_length+c*w.EGO[0]+s*w.EGO[1])
    x=np.zeros((1,1,5));x[0,0,4]=v
    return float(idm.IDM.longitudinal(param,x,0,gap,c*ev)[0,0])

def run(sc,rows,case,response):
    start=case['start']
    ego,v=rows[start]['actors']['ego'],rows[start]['speed']
    acc=rows[start-1]['applied']['accel']
    obs={};prev=None;accs=[];rear=None;rv=None
    ego_hash=[];margin=np.inf;stop=None;other=set();changes=[]
    route=[];arc=[];ds=0.
    for i in range(start,LAST+1):
        current=roster(sc,i,'L1',ego)
        ego_hash.append(w.obj_hash([i,ego,v]))
        if i>=50:
            route.append(current['a0'])
            if i==50:
                arc.append(0.)
            else:
                dt=sc.t[i]-sc.t[i-1]
                arc.append(arc[-1]+np.linalg.norm(np.array(route[-1][:2])-route[-2][:2]))
                speed=(arc[-1]-arc[-2])/dt
                if not response or i<=51+DELAY:
                    rear=current['a0'];rv=speed;ds=arc[-1]
                    ra=0.
                else:
                    # i-1 -> i uses observation i-1-DELAY. No actor state at i goes into the command.
                    if not accs:
                        param=SimpleNamespace(**PARAM,desired=1.07*obs[51][1])
                    j=i-1-DELAY
                    ra=command(param,obs[j])
                    assert -6.5<=ra<=3.
                    accs.append(ra)
                    if ra<0 and rv>0:changes.append(i-1)
                    nv=max(0.,rv+ra*dt)
                    dur=min(dt,rv/(-ra)) if ra<0 else dt
                    ds+=.5*(rv+nv)*dur
                    assert ds<=arc[-1]+1e-8
                    rv=nv
                    rear=[float(np.interp(ds,arc,col)) for col in zip(*route)]
                    if rv==0. and stop is None:stop=i
                current['a0']=rear
                obs[i]=(rear,rv,ego,v,sc.dims[i]['a0'][0])
            other.update(set(current)-{'a0'})
            margin=min(margin,sat_gap(sc,i,current,'a0'))
        hits=contacts(prev,current,sc.dims[i])
        prev=current
        if hits or i==LAST:
            return dict(end_raw=i,hits=hits,ego_hashes=ego_hash,
                ego_end_mps=v,a0_end_mps=rv,a0_stop=stop,a0_brake_first=changes[0] if changes else None,
                a0_accel_range=[min(accs),max(accs)] if accs else None,
                a0_lag_m=arc[-1]-ds,a0_vs_ego_min_sampled_sat_m=margin,a0_opponents=len(other))
        dt=sc.t[i+1]-sc.t[i]
        cmd=rows[min(i,len(rows)-2)]['applied']
        target=-case['decel_mps2'] if i<start+case['ticks'] else cmd['accel']
        acc=min(acc+6*dt,max(acc-6*dt,target))
        ego,v,_=w.advance(ego,v,acc,cmd['steer'],dt)

def main():
    assert __debug__
    sc=w.Scene()
    p=J/'work'/NAME/'rollout.json'
    rows=w.read(p)['states']
    old=w.read(D/'braking_tail.json')
    assert old['name']==NAME and len(old['rows'])==4
    assert old['parent']==filehash(D/'braking.json') and old['source']==filehash(D/'braking.py')
    assert w.read(D/'braking.json')['sha256'][NAME]==filehash(p)
    results=[]
    for case in old['rows']:
        log=run(sc,rows,case,False)
        follow=run(sc,rows,case,True)
        assert (log['end_raw'],log['hits'])==(case['end'],case['hits'])
        x=log.pop('ego_hashes');y=follow.pop('ego_hashes')
        assert x==y[:len(x)]
        entry=dict(case={k:case[k] for k in ('start','ticks','decel_mps2')},ego_common_hash=w.obj_hash(x),
                   log=log,response=follow)
        print(entry)
        results.append(entry)
    w.write(D/'rear_response.json',dict(scope='Physical open-loop ego response sensitivity only, no SMART, RGB or policy calls.',
        comparison='Four straight L1 pulse survivors at raw115. Integrate through raw130 or first contact. Original ego controls, a17 cut, all actors except a0 unchanged.',
        method='a0 present from raw050. Original track through raw056. Then IDM.longitudinal with ego leader, both states delayed 5 ticks, speed from observed track for initialization. Arc-length interpolation along observed a0 path. No route extrapolation, stochastic noise or acceleration smoothing.',
        delay_ticks=DELAY,params=dict(**PARAM,desired='1.07 * raw051 speed',acceleration_clip=[-6.5,3.]),
        checks='world.contacts plus full second sweep exchanging a0 and ego keys and dimensions. Original first impacts including fractional time matched. Shared ego state hashes matched through original impact.',
        sha256={'tail':filehash(D/'braking_tail.json'),'idm':filehash(W/'idm.py'),'rollout':filehash(p),'world':filehash(J/'world.py')},rows=results))

if __name__=='__main__':main()

