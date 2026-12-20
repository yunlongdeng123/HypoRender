"""Hold STOP behaviour constant; retime only the pedestrian, then vary restart delay.
No use of a generated frame or an agent action. Do not extrapolate any path.
"""
from screen_tracks import scene,ego,obj,path,bbox_sep
from evaluate import blend,poly,safe_dump
import numpy as np
from pathlib import Path
from math import hypot

TARGET='9tWcSOmR5vZDNsHHEMTrJA'
S=Path('t692')

def run(replay):
    data,r,p,t,s=scene(S)
    assert data['context']=='7458568461947999548_700_000_720_000'
    first,end=(118,180) if replay else (115,197)
    times=np.unique(np.r_[np.arange(t[first],t[end],.01),t[first:end+1]])
    def actor(q,ident):
        k=min(len(t)-2,np.searchsorted(t,q,side='right')-1)
        assert 0<=k and t[k]<=q<=t[k+1]
        return blend(r[k]['objects'][ident]['box'],r[k+1]['objects'][ident]['box'],(q-t[k])/(t[k+1]-t[k]))
    def test(delay,wait):
        if replay:
            ref=path(p,t,np.maximum(t[first],times-wait))
        else:
            # Both arms start stopped at the same measured pose. v=0..3 m/s.
            tau=np.maximum(0,times-t[first]-wait)
            arc=np.minimum(tau,1.5)**2+3*np.maximum(0,tau-1.5)
            ref=np.repeat(p[first:first+1],len(times),axis=0)
            ref[:,0]+=np.cos(p[first,3])*arc
            ref[:,1]+=np.sin(p[first,3])*arc
        hits=[];sep=[];vehicle_gap=[];ped_other_gap=[];other=[];worst=0
        for ix,q in enumerate(times):
            car=ego(ref[ix])
            human=actor(q-delay,TARGET)
            ped=obj(human)
            assert abs(ref[ix,2]+.9-human[2])<.9+human[-1]/2
            a,b=poly(car),poly(ped)
            d=a.distance(b)
            sep.append(d)
            if d==0:hits.append(q-t[first])
            worst=max(worst,-bbox_sep(car,ped))
            k=min(end-1,np.searchsorted(t,q,side='right')-1)
            for key,o in r[k]['objects'].items():
                if key==TARGET:continue
                if key not in r[k+1]['objects']:
                    if abs(q-t[k])>1e-6:continue
                    ob=o['box']
                else:ob=actor(q,key)
                if min(hypot(ob[0]-x[0],ob[1]-x[1]) for x in (ped,car))>ob[4]+18:continue
                c=poly(obj(ob))
                if o['kind']==1:vehicle_gap.append(a.distance(c))
                if a.intersects(c):other.append(key)
                ped_other_gap.append(b.distance(c))
        return dict(ped_delay=delay,extra_wait=wait,hit_after_stop_s=round(min(hits),4) if hits else None,
            min_gap_m=round(min(sep),4),min_vehicle_gap_m=round(min(vehicle_gap),4),
            ped_other_gap_m=round(min(ped_other_gap),4),ego_other_contacts=sorted(set(other)),
            max_axis_penetration_m=round(worst,4),end_travel_m=round(float(np.linalg.norm(ref[-1,:2]-p[first,:2])),4))
    trials=[test(d,w) for d in ((0.,5.5,6.,6.5) if replay else (0.,3.,3.1,3.2)) for w in ((0.,2.) if replay else (0.,1.))]
    report=dict(context=data['context'],target=TARGET,raw_stop=first,raw_end=end,
        reference=('logged trajectory, extend the standstill at raw118 then replay the same ego motion' if replay else
                   'start from rest at raw115, optionally wait, accelerate straight at 2 m/s^2 to 3 m/s then coast'),
        pedestrian='logged trajectory and 3D pose at t minus delay, other actors unchanged, original sensor views do not show this change',
        standstill_max_displacement_m=float(np.max(np.linalg.norm(p[115:122,:2]-p[first,:2],axis=1))),
        max_dt_s=float(np.max(np.diff(times))),trials=trials)
    if not replay:
        assert trials[0]['hit_after_stop_s']==None and trials[2]['hit_after_stop_s'] and not trials[3]['hit_after_stop_s']
        assert all(x['ped_other_gap_m']>0 and not x['ego_other_contacts'] for x in trials)
    safe_dump(S/('rejected_long_delay.json' if replay else 'after_stop.json'),report)
    print(report['standstill_max_displacement_m'])
    for item in trials:print(item)
if __name__=='__main__':run(False)
