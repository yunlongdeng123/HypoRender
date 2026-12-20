"""Matched Waymo ego timing counterfactual. All trajectories use scene coordinates in metres."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon,box as rectangle
from shapely.ops import unary_union
from screen_tracks import scene,speeds,path,ego,obj,bbox_sep,L,W,OFF

def poly(b):
    x,y,a,l,w=b
    c,s=math.cos(a),math.sin(a)
    return Polygon([(x+i*l*c/2-j*w*s/2,y+i*l*s/2+j*w*c/2)
                    for i,j in ((1,1),(-1,1),(-1,-1),(1,-1))])

def blend(a,b,u):
    r=[(1-u)*x+u*y for x,y in zip(a,b)]
    r[3]=a[3]+u*math.atan2(math.sin(b[3]-a[3]),math.cos(b[3]-a[3]))
    return r
def overlaps(o,row):
    rect=o['views'].get('1')
    if not rect:return None
    ped=rectangle(*rect)
    def frac(which):
        obs=[rectangle(*b) for typ,key,b in row['camera']['1'] if which(typ,key)]
        return round(ped.intersection(unary_union(obs)).area/ped.area,5) if obs else 0
    return dict(raw=row['raw'],height=round(rect[3]-rect[1],1),points=o['points'],
                vehicle_overlap=frac(lambda kind,k:kind==1),person_overlap=frac(lambda kind,k:kind==2 and k!=target))

def arctraj(v,dt,acc=0,delay=0):
    tau=np.maximum(0,dt-delay)
    if not acc:return v*dt
    u=np.minimum(tau,v/acc)
    return v*np.minimum(dt,delay)+v*u-.5*acc*u*u

def safe_dump(path,d):
    path.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')

def case(folder,i,end,actor,delay,decel):
    global target
    data,raw,p,t,s=scene(folder)
    target=actor
    v=float(speeds(s,t,i))
    start=p[i]; a=start[3]
    duration=t[end]-t[i]
    assert v*duration<=s[-1]-s[i]
    def norm(b):
        x,y=b[0]-start[0],b[1]-start[1]
        return [round(k,5) for k in (x*math.cos(a)+y*math.sin(a),-x*math.sin(a)+y*math.cos(a),b[2]-a,*b[3:])]
    def positions(dt,spd=v,acc=decel,lag=delay):
        lengths={'log':np.interp(dt+t[i],t,s),'coast':s[i]+spd*dt,'brake':s[i]+arctraj(spd,dt,acc,lag)}
        assert max(float(np.max(z)) for z in lengths.values())<=s[-1]+1e-5
        return {k:path(p,s,z) for k,z in lengths.items()}
    frames=[];views=[]
    delta=t[i:end+1]-t[i]; all_paths=positions(delta)
    for j,dt in enumerate(delta):
        row=raw[i+j];record=row['objects'][target]
        ob=obj(record['box'])
        views.append(overlaps(record,row))
        peers=[];others=[]
        for name,o in row['objects'].items():
            if name==target:continue
            b=norm(obj(o['box']))
            if -8<b[0]<v*duration+13 and abs(b[1])<10:
                (peers if o['kind']==2 else others).append(b)
        obs={k:ego(z[j]) for k,z in all_paths.items()}
        gaps={k:round(poly(b).distance(poly(ob)),5) for k,b in obs.items()}
        frames.append(dict(raw=i+j,t=round(dt,6),**{k:norm(b) for k,b in obs.items()},
            ped=norm(ob),peers=peers,others=others,bbox=record['views'].get('1'),image='c1_%03d.jpg'%(i+j),gaps=gaps))
    # Evaluate all agents at original timestamps and intermediate subdivisions.
    times=np.unique(np.r_[delta,np.arange(0,duration,.01)])
    paths=positions(times)
    stats={key:dict(target_min_m=1e6,target_hit_s=None,first_object=None,first_object_s=None,nearest_vehicle_m=1e6,
                    max_penetration_axis_m=0,other_contacts=[]) for key in paths}
    offgrid=0
    for j,dt in enumerate(times):
        l=min(end-1,i+np.searchsorted(delta,dt,side="right")-1)
        alpha=float((dt-(t[l]-t[i]))/(t[l+1]-t[l]))
        boxes={}
        for key,o in raw[l]['objects'].items():
            if key in raw[l+1]['objects']:
                boxes[key]=(o['kind'],blend(o['box'],raw[l+1]['objects'][key]['box'],alpha))
            elif alpha<1e-5:boxes[key]=(o['kind'],o['box'])
        if alpha>=1-1e-5:
            boxes={key:(o['kind'],o['box']) for key,o in raw[l+1]['objects'].items()}
        for k,values in paths.items():
            z=stats[k];car=ego(values[j]);foot=poly(car)
            for key,(kind,b) in boxes.items():
                test=obj(b)
                sep=bbox_sep(car,test)
                if key!=target and sep>max(2.,z['nearest_vehicle_m'] if kind==1 else 2.):continue
                if abs(values[j,2]+.9-b[2])>.9+b[6]/2:continue
                dist=foot.distance(poly(test))
                assert (sep<=0)==(dist==0) or abs(sep)<1e-6
                if kind==1:z['nearest_vehicle_m']=min(z['nearest_vehicle_m'],dist)
                if key==target:
                    z['target_min_m']=min(z['target_min_m'],dist)
                    z['max_penetration_axis_m']=max(z['max_penetration_axis_m'],-sep)
                if dist>0:continue
                if z['first_object'] is None:z['first_object'],z['first_object_s']=key,dt
                if key==target:
                    if z['target_hit_s'] is None:z['target_hit_s']=dt
                elif key not in z['other_contacts']:z['other_contacts'].append(key)
    def sensitivity(mult,acc,lag,rad=0.,step=.002):
        dt=np.arange(0,min(duration,(s[-1]-s[i])/(mult*v)),step)
        cur=path(p,s,s[i]+arctraj(mult*v,dt,acc,lag))
        for k,x in enumerate(dt):
            l=i+np.searchsorted(delta,x,side='right')-1
            alpha=(x+t[i]-t[l])/(t[l+1]-t[l])
            b=blend(raw[l]['objects'][target]['box'],raw[l+1]['objects'][target]['box'],alpha)
            ped=obj(b);ped[3]+=2*rad;ped[4]+=2*rad
            if bbox_sep(ego(cur[k]),ped)<=0 and abs(b[2]-cur[k,2]-.9)<b[6]/2+.9:return round(float(x),4)
        return None
    check=stats['coast']
    print(folder,stats)
    assert check['first_object']==target and stats['brake']['first_object'] is None and stats['log']['first_object'] is None
    ms=sensitivity(1.,0,0,step=.001)
    assert ms is not None and abs(ms-check['target_hit_s'])<.011
    hit_raw=next(f['raw'] for f in frames if f['gaps']['coast']==0)
    vis=[y for y in views if y]
    extra=dict(coast_speed_factor={str(x):sensitivity(x,0,0) for x in (.9,.95,1.,1.05,1.1)},
      pedestrian_box_edge_offset={str(r):sensitivity(1.,0,0,r) for r in (-.15,-.1,0.,.1)},
      brake_cases=[dict(lag=l,decel=g,hit_s=sensitivity(1.,g,l)) for g in (1.,2.,3.) for l in (.3,.7,1.,1.5)])
    audit=dict(context=data['context'],raw_sha256=data['sha256'],actor=target,raw=[i,end],speed=v,
        method='distance along logged ego path retimed with previous 5 intervals, piecewise-linear labels, shortest yaw, z check + oriented boxes, no extrapolation',
        dimensions=[L,W,1.8],center=[OFF,0,.9],tick_s=.01,subcheck_hit_s=ms,
        visibility=dict(n=len(vis),min_height=min(y['height'] for y in vis),max_height=max(y['height'] for y in vis),
            min_points=min(y['points'] for y in vis),max_vehicle_overlap=max(y['vehicle_overlap'] for y in vis),
            max_person_overlap=max(y['person_overlap'] for y in vis),details=views),
        contact=stats,screen_checks=extra,ego_camera_frames={str(cam):sum(str(cam) in r['images'] for r in raw) for cam in (1,2,3)},
        brake_decel=decel,brake_delay=delay,stop_s=delay+v/decel,
        initial_xy=raw[i]['objects'][target]['xy'],target_displacement_m=float(np.linalg.norm(np.array(frames[0]['ped'][:2])-frames[-1]['ped'][:2])),
        traveled_m={k:float(arctraj(v,duration,decel,delay)) if k=='brake' else (s[end]-s[i] if k=='log' else duration*v) for k in paths})
    print(audit['visibility']['min_points'],audit['visibility']['max_vehicle_overlap'],ms,extra)
    result=dict(scene='waymo-train-'+folder.name[1:],context=data['context'],actor=target,raw0=i,hit_s=ms,hit_raw=hit_raw,
      speed=v,brake=decel,delay=delay,gaps={k:round(v['target_min_m'],5) for k,v in stats.items()},frames=frames)
    safe_dump(folder/'validation.json',audit)
    safe_dump(folder/'case.json',result)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('start',type=int)
    ap.add_argument('end',type=int)
    ap.add_argument('target')
    ap.add_argument('--delay',default=.7,type=float)
    ap.add_argument('--brake',default=2.,type=float)
    a=ap.parse_args()
    case(a.folder,a.start,a.end,a.target,a.delay,a.brake)
