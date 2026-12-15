"""Offline scene-065 slot-reservation experiment, deterministic CPU only.

Call Merge().commit("yield"/"blocked", raw) for a full_state.Commit.
Control changes the longitudinal stop reservations. The two branches receive
the exact same lane-change request. No direct edits of logged A0 or pedestrians.
"""
import math
from itertools import product
import numpy as np
import shapely as sh

import full_state as f
from full_state_cases import footprints,quint
from schedule import require
import lane_change as lane

SLOTS={"ego":-1.30,"a20":2.20}
A9={"blocked":0.,"yield":3.65}
REQUEST={"actor":"a3","source":"186","destination":"182","station_m":5.46,
         "request_raw":0,"timeout_raw":20,"clearance_m":2.}
BINS=20


def value(x):
    return round(float(x),6)


def radius(boxes):
    vec=np.abs(lane.g.unit(boxes[...,2]))
    return (boxes[...,3,None]*vec+boxes[...,4,None]*vec[...,::-1])*.5


def bands(labels):
    return {str(a):lane.ranges(labels==a) for a in np.unique(labels)}


def projected_box(state,cam):
    """Clip the positive-depth 3-D box projection to the 480x320 sensor."""
    view=state["views"][cam]
    body=state["actors"]["a3"]
    corners=np.asarray(list(product((-.5,.5),repeat=3)))*body["dims"]
    T=np.linalg.solve(view["T_map_camera"],body["pose"])
    proj=(corners@T[:3,:3].T+T[:3,3])@np.array(view["K"]).T
    if proj[:,2].min()<=0:
        return "near_plane" if proj[:,2].max()>0 else "behind"
    uv=proj[:,:2]/proj[:,2:]
    lo=uv.min(axis=0)
    hi=uv.max(axis=0)
    if (hi<0).any() or (lo>=[480,320]).any():
        return "outside"
    return "clipped" if (lo<0).any() or (hi>=[480,320]).any() else "contained"


def min_gap(m,boxes,names):
    k=names.index("a3")
    samples,bound=lane.samples(m.boxes(boxes))
    xy=samples[...,:2]-samples[:,k:k+1,:2]
    r=radius(samples)+bound[...,None]
    delta=abs(xy)-r-r[:,k:k+1]
    mask=(delta[...,1]<=0)&np.isfinite(delta[...,0])
    mask[:,k]=False
    def lowest(positive):
        gap=np.where(mask&positive,delta[...,0],np.inf)
        # Time-code the raw and mid-interval measurements for handoff inspection.
        row,j=np.unravel_index(gap.argmin(),gap.shape)
        raw=row if row<199 else (row-199+.5)/BINS
        return dict(actor=names[j],raw=value(raw),m=value(gap[row,j])),gap[:199].min(axis=1)
    front,a=lowest(xy[...,0]>=0)
    rear,b=lowest(xy[...,0]<0)
    return dict(front=front,rear=rear),a,b


def collision(boxes,names):
    controls=("ego","a3","a9","a20")
    combos=sorted({tuple(sorted((names.index(name),j))) for name in controls
                   for j,key in enumerate(names) if key!=name})
    a,b=np.array(combos).T
    x,y=boxes[:,a],boxes[:,b]
    for t in (x,y):
        require(np.nanmax(np.abs(np.diff(t[...,3:],axis=0)))<1.e-6,"Varying box dimensions")
    raw=lane.g.sat(x,y)
    low,mid=lane.g.swept(x,y,bins=BINS)
    i,j=np.unravel_index(np.nanargmin(low),low.shape)
    result=dict(substeps=BINS,controlled=list(controls),observed_pairs=int(np.isfinite(raw).sum()),
        swept_observed_pairs=int(np.isfinite(low).sum()),unresolved=int((low<=0).sum()),
        contacts=int((raw<=0).sum()),substep_contacts=int((mid<=0).sum()),
        low_m=value(low[i,j]),limiting_pair=[names[a[j]],names[b[j]]],interval_start=int(i))
    return result


class Merge:
    def __init__(self,scene=None):
        self.s=scene or f.Scene()
        self.m=m=lane.Map()
        self.t=m.t
        self.anchor=198
        # Reservations are supplied as an offline scenario input. They are
        # derived from the recorded stopping locations, not perception.
        front=self.xy("a9",self.anchor)[0]-self.s.dim[self.anchor]["a9"][0]/2
        rear=self.xy("ego",self.anchor)[0]+self.s.dim[self.anchor]["ego"][0]/2
        length=self.s.dim[0]["a3"][0]
        self.raw_gap=dict(raw=self.anchor,clearance_m=value(front-rear),a3_length_m=value(length),
                          residual_m=value(front-rear-length))
        self.slots={}
        for name,delta in A9.items():
            bumper=front+delta
            tail=rear+SLOTS["ego"]
            fg=bumper-REQUEST["station_m"]-length/2
            rg=REQUEST["station_m"]-length/2-tail
            self.slots[name]=dict(front_m=value(fg),rear_m=value(rg),
                grant=bool(min(fg,rg)>=REQUEST["clearance_m"]),a9_forward_m=delta,
                total_gap_m=value(bumper-tail))
        self.start=x0,y0=self.xy("a3",0)
        speed=(self.xy("a3",1)[0]-x0)/self.t[1]
        self.stop=2*(REQUEST["station_m"]-x0)/speed
        self.v0=speed
        self.slope0=math.tan(m.yaw-self.yaw("a3",0))
        x=REQUEST["station_m"]
        self.slope1=(m.lateral("182",x+1.)-m.lateral("182",x-1.))/2.
        self.y1=m.lateral("182",x)
        self.end_change=4.35

    def xy(self,a,i):
        T=np.asarray(self.s.base[i][a])
        return self.m.local(T[:2,3]+(T[:2,:3]@[1.458,0,.9] if a=="ego" else 0.))

    def yaw(self,a,i):
        T=np.asarray(self.s.base[i][a])
        return math.atan2(T[1,0],T[0,0])

    def command(self,i):
        m=self.m
        t=self.t[i]
        u=min(t/self.stop,1.)
        v=self.v0*(1.-3*u*u+2*u**3)
        x=self.start[0]+self.v0*self.stop*(u-u**3+.5*u**4)
        a=self.start[1]+self.slope0*(x-self.start[0])
        b=self.y1+self.slope1*(x-REQUEST["station_m"])
        p=min(t/self.end_change,1.)
        w=quint(p)
        y=a+w*(b-a)
        dy_dx=self.slope0+w*(self.slope1-self.slope0)
        if p<1.:
            dy_dx+=(b-a)*30*p**2*(1-p)**2/(self.end_change*v)
        T=np.array(self.s.base[i]["a3"])
        T[:2,3]=m.origin+np.array([x,y])@m.axes.T
        return f.shifted(T,yaw=m.yaw-math.atan(dy_dx)-self.yaw("a3",i))

    def commit(self,key,i):
        req=self.s.request(i)
        for a,d in dict(SLOTS,a9=self.slots[key]["a9_forward_m"]).items():
            if not d or a not in req["actors"]:
                continue
            begin,end={"ego":(5,90),"a9":(0,38),"a20":(1,38)}[a]
            scale=quint((self.t[i]-self.t[begin])/(self.t[end]-self.t[begin]))
            if scale>0:
                disp=np.r_[self.m.axes[:,0]*(d*scale),0.]
                req["actors"][a]=f.controlled(f.shifted(self.s.base[i][a],vector=disp))
        if self.slots[key]["grant"] and i:
            req["actors"]["a3"]=f.controlled(self.command(i))
        return self.s.compile(req)

    def inspect(self,key):
        s=self.s
        grant=self.slots[key]["grant"]
        names=sorted({"ego",*s.ids})
        boxes=np.full((199,len(names),5),np.nan)
        hashes=[]
        projection={cam:[] for cam in f.CAM}
        for i in range(199):
            c=self.commit(key,i)
            hashes.append(c.sha256)
            state=c.read()
            require(not state["deleted"] and set(state["actors"])==set(s.base[i]),"Roster drift")
            for cam in projection:
                projection[cam].append(projected_box(state,cam))
            for a,box in footprints(state).items():
                boxes[i,names.index(a)]=box
        m=self.m
        a3=boxes[:,names.index("a3")]
        xy=m.local(a3[:,:2])
        separator=m.lateral("46",xy[:,0])
        lanes=np.where(xy[:,1]>separator,186,182)
        sampled,margin=lane.samples(a3)
        body=lane.footprint(sampled)
        # Record the unmodified map and the seam-sensitive test separately.
        # The dashed interior partition of lanes 186 and 182 has polygon cracks
        # in this station interval. Never buffer a solid line or the road edge.
        inside=sh.covers(m.road,body)
        missing=sh.difference(body[~inside],m.road)
        band=m.lines["46"].buffer(1.e-5)
        require(np.all(sh.covers(band,missing)),"Not an interior divider seam")
        repaired=sh.union(m.road,band)
        road=sh.distance(body,repaired.boundary)-margin
        edge={k:value((sh.distance(body,m.lines[k])-margin).min()) for k in ("26","31","34","35")}
        cross=sh.distance(body,m.lines["46"])<=margin
        yaw=np.rad2deg(a3[:,2]-m.yaw+math.atan(self.slope1))
        centered=np.abs(m.lateral("182",xy[:,0])-xy[:,1])<=.1
        # Require a3 to have cleared the dashed separator and retained the
        # target-lane tangent within 0.5 deg for all remaining observations.
        ok=(lanes==182)&centered&(np.abs(yaw)<.5)&~cross[:199]
        aligned=np.flatnonzero(np.logical_and.accumulate(ok[::-1])[::-1])
        settle=int(aligned[0]) if len(aligned) else None
        gap,fore,aft=min_gap(m,boxes,names)
        contacts=collision(boxes,names)
        if grant:
            decisions=["merge" if settle is None or i<settle else "aligned" for i in range(199)]
        else:
            decisions=["wait" if i<REQUEST["timeout_raw"] else "cancelled" for i in range(199)]
        rows=[]
        for i in range(199):
            rows.append([i,decisions[i],int(lanes[i]),*map(value,xy[i]),value(yaw[i]),
                         value(fore[i]) if np.isfinite(fore[i]) else None,value(aft[i]) if np.isfinite(aft[i]) else None])
        result=dict(slot=self.slots[key],hashes_sha256=f.digest(hashes),states=199,
             geometric_box_only={cam:bands(np.asarray(v)) for cam,v in projection.items()},
             lane_raws=bands(lanes),actions=bands(np.array(decisions)),
             marking_raws=lane.ranges(cross[:199]),aligned_since=settle,
             final_yaw_error_deg=value(yaw[-1]),max_yaw_deg=value(abs(yaw).max()),
             lateral_m=value(xy[0,1]-xy[-1,1]),
             step_max_m=value(np.linalg.norm(np.diff(xy,axis=0),axis=1).max()),
             map_wkb_outside_count=int((~inside).sum()),max_missing_m2=float(np.max(sh.area(missing),initial=0)),
             interior_divider_tolerance_m=1.e-5,exterior_edges_lower_m=edge,
             road_outside_samples=int((~sh.covers(repaired,body)).sum()),road_swept_lower_m=value(road.min()),
             collision=contacts,minimum_gaps=gap,rows=rows)
        require(min(contacts["low_m"],road.min(),min(edge.values()))>0 and
                contacts["contacts"]==contacts["substep_contacts"]==contacts["unresolved"]==0 and
                result["road_outside_samples"]==0,"Unresolved contact")
        if key=="yield":
            require(grant and settle is not None and min(r["m"] for r in gap.values())>=REQUEST["clearance_m"]
                    and lanes[0]==186 and lanes[-1]==182 and np.count_nonzero(np.diff(lanes))==1,"Merge not clear")
        else:
            require(not grant and settle is None and np.all(lanes==186) and not cross.any()
                    and all(np.linalg.norm(a3[i,:2]-np.array(s.base[i]["a3"])[:2,3])==0 for i in range(199)),
                    "Rejected merge must preserve the logged a3 trajectory")
        return result

    def compare(self):
        return dict(source="offline_slot_reservation",checkpoint=f.MODEL,
              identities=self.s.identity,request=REQUEST,request_sha256=f.digest(REQUEST),
              common_final_advance_m=SLOTS,logged_rest=self.raw_gap,
              slot_source_raw=self.anchor,road_sha256=lane.ROAD_SHA,
              yaw_definition="target lane tangent, abs<0.5 deg, centre error <=0.10m, clear of line through raw198",
              cancellation="wait raw000..019, cancel once at raw020, retain original a3 poses through raw198",
              duration_s=value(self.stop),transition_s=self.end_change,
              columns=["raw","decision","lane","station_m","right_m","yaw_error_deg",
                       "front_gap_m","rear_gap_m"],
              branches={key:self.inspect(key) for key in A9})
