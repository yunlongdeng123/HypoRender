"""Original-time 35K state controls for scene 065.

    p = Plans()
    c = p.commit("a3_left", 70)
    frame, controls = c.read(), p.actions("a3_left",70)
    boxes = footprints(frame)

All controls are absolute at submission, including multi-actor branches. A
single frame is sufficient for all cameras. Queue policies observe the
previous physical leader state, never RGB or a future trajectory. Non-player
traffic always comes from the same raw. Run full_state_audit.py for evidence.
"""
import math
import numpy as np
import full_state as f
from full_state import read,sha,require
import schedule


PINS={
    "longitudinal.json":"8a1e3d87b8d0700f6c70ed32e346b614dfc7242deccbced6ebadf6adf38c5e06",
    "lateral.json":"b43712a7213fadf0541a8b40d048ff90c3e81e7731de3c3b3393fb090c50933d",
    "profiles.json":"2b2568b1d53dd12080ccfc1ed52ab3a75526b43ebda7b81cb890e1832abc1935",
    "speed.json":"67b32dc5c9a633b46fd14c5cc28a53b73e2cf202fcc54265b11d7aba972b35e5",
    "tri_lane_change.json":"3fddfb258c2463b385f60a5ae0fd70f9655f1d6ec2af610e73395e2a99097ccf",
    "causal.json":"a96039c051b5d9bd9e31442bfd4aa16a5f5dc258bd738836ecfccbbd3dad695c"}


def footprints(frame):
    """Active physical occupancy and collision boxes independent of visual owners.

    x,y,heading,length,width for all observed actors. Rear axle -> ego centre.
    A missing measurement is not propagated or interpreted as a removal.
    """
    result={}
    for a,body in frame["actors"].items():
        T=np.asarray(body["pose"])
        xyz=T[:3,3]+(T[:3,:3]@[1.458,0.,.9] if a=="ego" else 0.)
        result[a]=[float(xyz[0]),float(xyz[1]),math.atan2(T[1,0],T[0,0]),*body["dims"][:2]]
    return result


def quint(x):
    t=max(0.,min(float(x),1.))
    return t**3*(10+t*(-15+6*t))


def ramp(s,i,start,end):
    return quint((s.stamps[i]-s.stamps[start])/(s.stamps[end]-s.stamps[start]))


def queue(s,case,triple):
    """Rest from raw132. Leader is the sole exogenous command.

    A clipped proportional/derivative car-following policy uses only the
    preceding observed advances of each pair in their original heading axes.
    Common rest states eliminate log annotation jitter in *all* branches.
    Integrate all actors from one read-only state; no in-loop state updates.
    """
    slots=("a20","a9","ego") if triple else ("a20","a9")
    first=132
    x={a:0. for a in slots}
    v=x.copy()
    rows=[{} for i in range(199)]
    for i in range(first,199):
        dt=(s.stamps[i]-s.stamps[i-1])*1e-6
        nx,nv={},{}
        for k,a in enumerate(slots):
            if k==0:
                command=0. if case=="rest" else (.66 if case=="slow" else 1.27)
                if i<=first or i>=(151 if case=="brake" else 156):command=0.
                acc=min(1.15,max(-4. if case=="brake" else -1.4,(command-v[a])/dt))
                receipt=dict(source="leader_velocity_target",target_mps=command)
            else:
                leader=slots[k-1]
                excess=x[leader]-x[a]
                command=max(0.,excess-.13)
                acc=min(1.3,max(-2.6,2.2*command+.65*v[leader]-2.5*v[a]))
                if v[a]==0. and excess<=.13:acc=0.
                receipt=dict(source="physical_gap_feedback",leader=leader,
                             observed_raw=i-1 if i>first else None,
                             relative_advance_m=excess,leader_mps=v[leader])
            nv[a]=max(0.,v[a]+acc*dt)
            if k and nv[a]<.03 and v[leader]==0. and excess<.155:nv[a]=0.
            nx[a]=x[a]+.5*(v[a]+nv[a])*dt
            receipt.update(advance_m=nx[a],speed_mps=nv[a],accel_mps2=(nv[a]-v[a])/dt)
            rows[i][a]=receipt
        x,v=nx,nv
    return rows


def braking(s,start=28,peak=3.,jerk=10.):
    """Longitudinal hard-stop fixture. Velocity from the most recent interval.

    Begin at measured pose, ramp acceleration down, hold and symmetrically
    return to zero acceleration at rest. Keep final pose fixed after stop.
    """
    T=np.asarray(s.base[start]["a9"])
    last=np.asarray(s.base[start-1]["a9"])
    v=float((T[:2,3]-last[:2,3])@T[:2,0])/((s.stamps[start]-s.stamps[start-1])*1e-6)
    up=peak/jerk
    hold=v/peak-up
    require(hold>=0,"Brake pulse is too long for approach speed")
    end=2*up+hold
    rows=[]
    for i,stamp in enumerate(s.stamps):
        if i<=start:
            rows.append({})
            continue
        t=(stamp-s.stamps[start])*1e-6
        remaining=min(end,t)
        x,u,a=0.,v,0.
        for j,dt in ((-jerk,up),(0.,hold),(jerk,up)):
            h=min(remaining,dt)
            x+=u*h+.5*a*h*h+j*h**3/6
            u+=a*h+.5*j*h*h
            a+=j*h
            remaining-=h
        require(u>=-1e-9 and abs(a)<=peak+1e-9,"Brake dynamics")
        rows.append({"a9":dict(source="jerk_limited_stop",base_raw=start,forward=x,
                     speed_mps=max(0.,u) if t<end else 0.,accel_mps2=a if t<end else 0.,
                     ramp_jerk_mps3=jerk,approach_mps=v,stop_time_s=end)})
    return rows


class Plans:
    def __init__(self,scene=None):
        self.s=scene or f.Scene()
        lane=(schedule.CHECKS.parent/"gpu/checks" if f.na.LOCAL else f.PROG/"lane_render01")
        files=[schedule.CHECKS/"longitudinal.json",schedule.CHECKS/"lateral.json",
               f.na.CHECKS/"profiles.json",f.na.ROOT/"single/speed.json",lane/"tri_lane_change.json",
               f.na.CHECKS/"causal.json"]
        require({p.name:sha(p) for p in files}==PINS,"Check trajectory sources")
        self.cases={}
        self.presets={}
        self.queue={}
        def add(rid,key,actors,rows=None):
            require(key not in self.cases,"Duplicate control")
            self.cases[key]=dict(id=rid,actors=list(actors))
            if rows is None:return
            require(len(rows)==199 and all(row["raw"]==i and
                (row["timestamp_us"]==self.s.stamps[i] if "timestamp_us" in row else
                 abs(row["time_s"]-(self.s.stamps[i]-self.s.stamps[0])*1e-6)<1e-6)
                for i,row in enumerate(rows)),key+" clock mismatch")
            self.presets[key]=rows
        add("R01","log",())
        profiles=read(files[2])["branches"]
        for key in ("slow2","fast2","slow4","fast4"):
            add("R03",key,["ego"],profiles[key]["rows"])
        for key,rows in schedule.load().items():
            if key.startswith("stop"):add("R03",key,["ego"],rows)
            elif key.startswith("creep"):add("R08",key,["a9"],rows)
            elif key!="delete_a3":add("R04",key,["ego"],rows)
        speed=read(files[3])["rows"]
        add("R04","fixed_right10",["ego"],speed)
        add("R05","steer060",["ego"],read(files[4])["branches"]["right060"]["rows"])
        for key in ("ego_yaw4","ego_forward_yaw2"):add("R05",key,["ego"])
        for key,rid,a in [("delete_a9","R06","a9"),("restore_a9","R06","a9"),
                          ("delete_a3","R13","a3"),("delete_a7","R16","a7")]:
            add(rid,key,[a])
        for key in ("a9_slow","a9_fast"):add("R07",key,["a9"],speed)
        add("R07","a9_hard_stop",["a9"])
        self.brake=braking(self.s)
        self.pickup={"a20_start":(100,140,2.),"a20_early":(80,120,2.),
                     "a20_slow":(100,160,2.),"a20_short":(100,140,1.)}
        for key in self.pickup:add("R09",key,["a20"])
        for triple in (False,True):
            for mode in ("rest","slow","normal","brake"):
                key=("three_" if triple else "pair_")+mode
                add("R12" if triple else "R10",key,["a20","a9"]+(["ego"] if triple else []))
                self.queue[key]=queue(self.s,mode,triple)
        for key,case in read(files[5])["branches"].items():
            add("R11",key,["ego","a9"],case["rows"])
        self.a3={"a3_forward":(2.,0.,0.),"a3_left":(0.,.8,0.),
                 "a3_yaw":(0.,0.,8.),"a3_joint":(2.,.8,8.)}
        for key in self.a3:add("R14",key,["a3"])

    def actions(self,key,i):
        """Commands use map axes or object-relative heading, angles in radians."""
        require(key in self.cases and type(i) is int and 0<=i<199,"Unknown operation or raw")
        spec=self.cases[key]
        if key=="log":return {}
        if key=="a9_hard_stop":return {a:dict(row) for a,row in self.brake[i].items()}
        if key.startswith("delete_") or key=="restore_a9":
            if key=="restore_a9" and not (60<=i<=100):return {}
            return {spec["actors"][0]:{"source":"remove"}}
        if key in self.queue:
            return {a:dict(row,base_raw=132,forward=row["advance_m"])
                    for a,row in self.queue[key][i].items()}
        if key in self.pickup:
            start,end,advance=self.pickup[key]
            if i<=start:return {}
            return {"a20":dict(source="quintic",forward=advance*ramp(self.s,i,start,end))}
        if key in self.a3 or key in ("ego_yaw4","ego_forward_yaw2"):
            u=ramp(self.s,i,35,70)-ramp(self.s,i,70,105)
            if u==0.:return {}
            x,y,z=self.a3.get(key,((0.,0.,4.) if key=="ego_yaw4" else (1.,0.,2.)))
            return {spec["actors"][0]:dict(source="heading_pulse",forward=x*u,left=y*u,yaw=math.radians(z*u))}
        row=self.presets[key][i]
        actions={}
        for a in spec["actors"]:
            v=row["ego_right_map_m"] if key=="fixed_right10" else row[a+"_delta_map_m"]
            if key=="a9_fast":v=[-x for x in v]
            yaw=row.get("ego_delta_yaw_rad",0.) if a=="ego" else 0.
            if any(v) or yaw:
                act=dict(source="physical_policy_trace" if spec["id"]=="R11" and a=="ego" else
                         "logged_control",vector=list(v),yaw=yaw)
                if spec["id"]=="R11" and a=="ego":
                    act.update(observed_raw=row["observed_raw"],accel_mps2=row["command_mps2"])
                actions[a]=act
        return actions

    def request(self,key,i):
        req=self.s.request(i)
        for a,action in self.actions(key,i).items():
            if action["source"]=="remove":
                req["actors"][a]=f.removed()
                continue
            T=self.s.base[action.get("base_raw",i)][a]
            fields={k:v for k,v in action.items() if k in ("forward","left","yaw","vector")}
            req["actors"][a]=f.controlled(f.shifted(T,**fields))
        return req

    def commit(self,key,i):
        return self.s.compile(self.request(key,i))

    def fixed_a9(self,distance):
        """R08 static fixture only. +5 m must not enter positive examples."""
        require(distance in (1,3,5),"Unknown fixed-distance check")
        req=self.s.request(70)
        req["actors"]["a9"]=f.controlled(f.shifted(self.s.base[70]["a9"],forward=distance))
        return self.s.compile(req)
