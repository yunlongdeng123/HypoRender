"""Extend the four selected CPU action replays to raw198. Intervene only on followers."""
from pathlib import Path
import numpy as np
from types import SimpleNamespace
import rear_response as base
from rear_response import w,roster,filehash,sat_gap,NAME,DELAY,PARAM,D,J

def contacts(before,current,dims):
    # Reuse the same continuous collision routine for each interacting vehicle.
    hits=base.contacts(before,current,dims)
    if 'a4' in current:
        def swap(src):
            keys={'a4':'ego','ego':'a4'}
            return {keys.get(k,k):v for k,v in src.items()} if src is not None else None
        for a,b,t in w.contacts(swap(before),swap(current),swap(dims)):
            k={'a4':'ego','ego':'a4'}
            a,b=k.get(a,a),k.get(b,b)
            if 'a4' in (a,b) and not any({a,b}==set(h[:2]) for h in hits):
                hits.append([a,b,t])
    return sorted(hits,key=lambda v:v[-1])

class Follower:
    def __init__(self,key,lead,init,enabled):
        self.key,self.lead,self.init,self.enabled=key,lead,init,enabled
        self.path=[];self.arc=[];self.obs={};self.actions=[];self.v=None;self.extra=0.
    def step(self,i,current,speeds,sc):
        k=self.key
        if i<self.init:
            assert k not in current
            return
        self.path.append(current[k])
        if i==self.init:
            self.arc.append(0.)
            return
        dt=sc.t[i]-sc.t[i-1]
        self.arc.append(self.arc[-1]+np.linalg.norm(np.asarray(self.path[-1][:2])-self.path[-2][:2]))
        if not self.enabled or i<=self.init+1+DELAY:
            self.v=(self.arc[-1]-self.arc[-2])/dt
            self.s=self.arc[-1]
        else:
            rear,v,leader,lv,length,lead_length=self.obs[i-1-DELAY]
            c,s=abs(w.unit(leader[2]-rear[2]))
            lead_proj=c*lead_length+s*sc.dims[i-1-DELAY][self.lead][1]
            gap=float((np.asarray(leader[:2])-rear[:2])@w.unit(rear[2])-.5*(length+lead_proj))
            x=np.zeros((1,1,5));x[0,0,4]=v
            param=SimpleNamespace(**PARAM,desired=1.07*self.obs[self.init+1][1])
            a=float(base.idm.IDM.longitudinal(param,x,0,gap,c*lv)[0,0])
            assert -6.5<=a<=3.
            nv=max(0.,self.v+a*dt)
            self.s+=.5*(self.v+nv)*(min(dt,self.v/(-a)) if a<0 else dt)
            self.v=nv
            current[k]=[float(np.interp(self.s,self.arc,col)) for col in zip(*self.path)]
            if self.s>self.arc[-1]:
                extra=self.s-self.arc[-1]
                self.extra=max(self.extra,extra)
                current[k][:2]=(np.asarray(self.path[-1][:2])+extra*w.unit(self.path[-1][2])).tolist()
            self.actions.append(a)
        speeds[k]=self.v
        self.obs[i]=(current[k],self.v,current[self.lead],speeds[self.lead],
                     sc.dims[i][k][0],sc.dims[i][self.lead][0])

def simulate(sc,rows,case,active):
    start=case['start']
    ego,v=rows[start]['actors']['ego'],rows[start]['speed']
    acc=rows[start-1]['applied']['accel']
    followers=[Follower('a0','ego',50,active>=1),Follower('a4','a0',100,active>=2)]
    before=None
    trace=[];leader=[];margin=[None,None]
    for i in range(start,199):
        current=roster(sc,i,'L1',ego);speeds={'ego':v}
        for j,r in enumerate(followers):
            r.step(i,current,speeds,sc)
            if r.key in current:
                a,b=[np.array(current[k]+sc.dims[i][k][:2]) for k in (r.key,r.lead)]
                gap=float(w.sat(a,b))
                margin[j]=min(margin[j],gap) if margin[j] is not None else gap
        trace.append([i,ego,v])
        leader.append([i,current.get('a0')])
        hits=contacts(before,current,sc.dims[i])
        if hits or i==198:break
        before=current
        dt=sc.t[i+1]-sc.t[i]
        cmd=rows[min(i,len(rows)-2)]['applied']
        desired=-case['decel_mps2'] if i<start+case['ticks'] else cmd['accel']
        acc=min(acc+6*dt,max(acc-6*dt,desired))
        ego,v,_=w.advance(ego,v,acc,cmd['steer'],dt)
    return dict(end=i,hits=hits,minimum_sampled_separation_m=margin,
                max_tangent_extension_m=[r.extra for r in followers],final_speeds=speeds,ego_sha=w.obj_hash(trace),a0_sha=w.obj_hash(leader)),trace,leader

def main():
    assert __debug__
    sc=w.Scene()
    path=J/'work'/NAME/'rollout.json'
    rows=w.read(path)['states']
    data=w.read(D/'rear_response.json')
    assert data['sha256']['rollout']==filehash(path)
    results=[]
    for item in data['rows']:
        case=item['case']
        a,x,_=simulate(sc,rows,case,0)
        b,y,l=simulate(sc,rows,case,1)
        c,z,m=simulate(sc,rows,case,2)
        assert a['end']==item['log']['end_raw'] and a['hits']==item['log']['hits']
        assert b['end']>=item['response']['end_raw']
        assert x==y[:len(x)] and y==z[:len(y)] and l==m[:len(l)]
        results.append(dict(case=case,log=a,a0=b,a0_a4=c))
        print(case,[(q['end'],q['hits']) for q in (a,b,c)],flush=True)
    w.write(D/'rear_chain.json',dict(
        selected_from=filehash(D/'rear_response.json'),script=filehash(Path(__file__)),source=filehash(D/'rear_response.py'),
        horizon=198,scope='Physical sensitivity only. Same four open-loop ego actions. Neither images nor driver recomputed.',
        method='Follow observed path arc (extend last heading beyond observed arc if necessary) using IDM longitudinal with five ticks delay, a0 follows ego and a4 follows a0. Each uses its own first measured speed times 1.07 as desired. All other traffic replays. Continuous contacts include a0 and a4 against the full roster.',
        preconditions='First log contacts exactly recovered. Identical ego states through common prefix. Identical a0 through common prefix of both IDM cases.',
        separation_order=['a0 to ego','a4 to a0'],rows=results))
if __name__=='__main__':main()
