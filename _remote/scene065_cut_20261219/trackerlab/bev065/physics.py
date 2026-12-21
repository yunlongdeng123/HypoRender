"""Scene 065: pure object-space tests. No sensors, learned inference or future observations."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import math,sys
from pathlib import Path
import numpy as np
from itertools import combinations
D=Path(__file__).resolve().parent
J=D.parents[1]
sys.path.insert(0,str(J))
import world as w
from run import Tracker

FOCUS={'ego','a17','a3','a0','a4','a28','a9','a20'}
def box_pair(p,q,dp,dq,oldp=None,oldq=None):
    # Oriented rectangles, current dimensions as in world.contacts. Sweep the
    # relative center and both headings; broad phase bounds the entire step.
    x,y=q[0]-p[0],q[1]-p[1]
    born=oldp is None or oldq is None
    r1=math.hypot(*dp[:2])*.5
    r2=math.hypot(*dq[:2])*.5
    if born:oldp,oldq=p,q
    a,b=oldq[0]-oldp[0],oldq[1]-oldp[1]
    vx,vy=x-a,y-b
    dist=math.hypot(vx,vy)
    if math.hypot(a+x,b+y)>2*(r1+r2)+dist: return None
    ap=math.remainder(p[2]-oldp[2],2*math.pi)
    aq=math.remainder(q[2]-oldq[2],2*math.pi)
    limit=dist+r1*abs(ap)+r2*abs(aq)
    l1,t1,l2,t2=dp[0]*.5,dp[1]*.5,dq[0]*.5,dq[1]*.5
    def sep(u):
        h1=oldp[2]+u*ap;h2=oldq[2]+u*aq
        co=abs(math.cos(h1-h2));si=abs(math.sin(h1-h2))
        X=a+vx*u;Y=b+vy*u
        f,g=math.cos(h1),math.sin(h1)
        m,n=math.cos(h2),math.sin(h2)
        return max(abs(X*f+Y*g)-l1-l2*co-t2*si,abs(Y*f-X*g)-t1-l2*si-t2*co,
                   abs(X*m+Y*n)-l2-l1*co-t1*si,abs(Y*m-X*n)-t2-l1*si-t1*co)
    if born:return 1. if sep(1)<=0 else None
    # A separating axis fixed at the left endpoint can lose at most
    # limit * dt of separation. Search chronologically, including brief hits.
    def first(lo,hi,gap):
        if gap<=0:return lo
        if gap>limit*(hi-lo)+1e-12:return None
        if hi-lo<1e-7 and sep(hi)<=0:return hi
        if hi-lo<1e-13:raise ArithmeticError('unresolved grazing contact')
        mid=.5*(lo+hi)
        left=first(lo,mid,gap)
        return left if left is not None else first(mid,hi,sep(mid))
    return first(0.,1.,sep(0.))

def collisions(i,prev,now,dims,focus):
    hits=[]
    for a,b in combinations(now,2):
        if focus and a not in focus and b not in focus:continue
        f=box_pair(now[a],now[b],dims[a],dims[b],prev.get(a),prev.get(b))
        if f is not None:hits.append(dict(raw=i,pair=sorted((a,b)),fraction=f))
    return sorted(hits,key=lambda x:(x['fraction'],x['pair']))

def baseline(sc,i,cut):
    world=sc.log[i].copy()
    if cut:world['a17']=sc.cut[i].tolist()
    return world

def driver(sc,rows,mode,end):
    """Frozen plans or oracle reference plans. Do not extend model outputs past a decision."""
    ctrl=Tracker()
    out=[]
    for i in range(end+1):
        if i<=10 or mode=='log':ego=sc.log[i]['ego'];v=sc.motion(i)[0]
        cmd=None
        if i>=10 and i<end and mode!='log':
            dt=sc.t[i+1]-sc.t[i]
            if i%5==0:
                if mode in ('teacher','teacher_local'):
                    # Offline calibration only, use recorded future rear axle displacements.
                    rear=sc.poses[i,:2,3]
                    if mode=='teacher':rear=np.asarray(ego[:2])-w.ARM*w.unit(ego[2])
                    xy=np.array([sc.poses[j,:2,3]-rear for j in range(i+5,i+31,5)])@w.rot(ego[2] if mode=='teacher' else sc.log[i]['ego'][2])
                    plan=np.column_stack([-xy[:,1],xy[:,0]])
                else:
                    plan=np.array(rows[i]['plan'],float)
                    if mode=='no_lateral':plan[:,0]=0.
                ctrl.set_plan(plan,ego,v)
            cmd=ctrl.command(ego,v,sc.t[i]-sc.t[i-i%5],dt)
            if mode=='straight':cmd['steer']=0.
        out.append(dict(ego=ego,speed=v,applied=cmd))
        if cmd:ego,v,_=w.advance(ego,v,cmd['accel'],cmd['steer'],dt)
    return out

def leader(sc,i,world,vel,k):
    # Same road segment with overtaking/merging. Dynamic lookup, no future IDs.
    x,y,h=world[k]
    c,s=math.cos(h),math.sin(h)
    L,W=sc.dims[i][k][:2]
    top=(1e4,0.,None)
    for n,(X,Y,H) in world.items():
        if n==k:continue
        d=(X-x)*c+(Y-y)*s
        side=abs((Y-y)*c-(X-x)*s)
        l,b=sc.dims[i][n][:2]
        a=abs(math.cos(h-H));z=abs(math.sin(h-H))
        if d<=.2 or d>=100 or side>.5*(W+b*a+l*z)+.1:continue
        gap=d-.5*(L+l*a+b*z)
        if gap<top[0]:top=(gap,vel[n]*math.cos(h-H),n)
    return top

def idm(obs,vdes):
    v,gap,lead_v,tag=obs
    safe=2.1+1.38*v+v*max(v-lead_v,0.)/(2*math.sqrt(1.8*2.6))
    return max(-6.5,min(3.,1.8*(1.-(v/vdes)**4-(safe/max(.25,gap))**2)))

def steer(sc,ego,v,prev,dt):
    # Follow the published lane centerline. No future ego samples.
    p=np.array(ego[:2])-w.ARM*w.unit(ego[2])
    route=sc.lanes['182']
    aim=route[np.argmin(abs((route-p)@w.unit(sc.offset)-max(5.,v*.8+3)))]
    d=aim-p
    angle=math.atan2(2*w.WB*(d@w.unit(ego[2]+math.pi/2)),max(16.,d@d))
    return float(np.clip(angle,max(-.40,prev-.35*dt),min(.40,prev+.35*dt)))

class Rear:
    """IDM acts along the path observed up to this step. No future leader state."""
    def __init__(self,name,delay):
        self.k=name; self.delay=delay; self.arc=[]; self.path=[]; self.obs={}
        self.extra=0.; self.events=[]; self.first=None
    def prepare(self,sc,i,world,vel):
        k=self.k
        if k not in world:return
        self.path.append(world[k])
        if len(self.path)==1:
            self.arc.append(0.)
            return
        dt=sc.t[i]-sc.t[i-1]
        self.arc.append(self.arc[-1]+math.dist(self.path[-1][:2],self.path[-2][:2]))
        if len(self.path)==2:self.desired=max(1.,1.07*vel[k])
        j=i-1-self.delay
        if j not in self.obs:
            self.v=vel[k];self.s=self.arc[-1];return
        obs=self.obs[j];a=idm(obs,self.desired)
        if not self.events or self.events[-1][1]!=obs[3]:self.events.append([i-1,obs[3]])
        if a<0 and self.first is None:self.first=i-1
        v=max(0.,self.v+a*dt)
        self.s+=.5*(v+self.v)*(min(dt,-self.v/a) if a<0 else dt)
        self.v=v;vel[k]=v
        pose=[float(np.interp(self.s,self.arc,col)) for col in zip(*self.path)]
        if self.s>self.arc[-1]:
            extend=self.s-self.arc[-1]
            self.extra=max(self.extra,extend)
            pose[:2]=(np.array(pose[:2])+extend*w.unit(pose[2])).tolist()
        world[k]=pose
    def observe(self,sc,i,world,vel):
        if self.k in world and len(self.path)>=2:
            self.obs[i]=(vel[self.k],*leader(sc,i,world,vel,self.k))

def execute(sc,cut,record=None,rear=0,delay=0,lag=5,prefix=None,takeover=10,cadence=1,axis='both',limit=198):
    """All drivers observe one committed snapshot; first relevant contact terminates."""
    assert 0<=delay<=10 and cadence in (1,5) and (takeover==10 or prefix is not None)
    followers=[Rear(k,lag) for k in ('a0','a4')[:rear]]
    prev={};worlds=[];states=[];obs={};hit=None;acc=ang=0.
    assert axis in ('both','long','lat') and (axis=='both' or limit<len(prefix))
    for i in range(limit+1 if record is None else len(record)):
        now=baseline(sc,i,cut)
        if record is not None:ego=record[i]['ego'];v=record[i]['speed']
        elif i<=10:ego=now['ego'];v=sc.motion(i)[0]
        now['ego']=ego
        vel={k:(math.dist(p[:2],prev[k][:2])/(sc.t[i]-sc.t[i-1]) if k in prev else 0.) for k,p in now.items()}
        vel['ego']=v
        for f in followers:f.prepare(sc,i,now,vel)
        for f in followers:f.observe(sc,i,now,vel)
        obs[i]=(v,*leader(sc,i,now,vel,'ego'))
        hits=collisions(i,prev,now,sc.dims[i],FOCUS)
        cmd=None
        if hits:hit=hits[0]
        elif record is not None:cmd=record[i]['applied']
        elif 10<=i<limit:
            dt=sc.t[i+1]-sc.t[i]
            if i<takeover:
                cmd=prefix[i]['applied']
                acc,ang=cmd['accel'],cmd['steer']
                assert ego==prefix[i]['ego'] and v==prefix[i]['speed']
            else:
                if i==takeover and prefix is not None:assert ego==prefix[i]['ego'] and v==prefix[i]['speed']
                control_obs=obs[i-(i-takeover)%cadence-delay]
                acc=float(np.clip(idm(control_obs,13.4),max(-6.,acc-6*dt),min(2.5,acc+6*dt)))
                ang=steer(sc,ego,v,ang,dt)
                # Hold the archived *actuator sequence* in one channel.
                if axis=='long':ang=prefix[i]['applied']['steer']
                if axis=='lat':acc=prefix[i]['applied']['accel']
                cmd=dict(accel=acc,steer=ang,lead=control_obs[3] if axis!='lat' else None)
        worlds.append(now)
        states.append(dict(ego=ego,speed=v,applied=cmd))
        if hit:break
        if cmd and record is None:ego,v,_=w.advance(ego,v,acc,ang,dt)
        prev=now
    traffic={f.k:dict(first_brake=f.first,leader_changes=f.events,max_extrapolated_m=f.extra) for f in followers}
    return worlds,states,hit,traffic
