"""Counterfactuals for physics execution and logging. World geometry never enters the policy."""
from audit import *
from paired import at_contact
from review import check_tracks

def score_plan(s,r):
    # Offline-only. Known scripted a17 future, estimated ego rear path and two yaw assumptions.
    e=r['actors']['ego'];raw=r['raw'];R=rot(e[2])
    p0=np.array(e[:2])-ARM*unit(e[2])
    pred=np.array([[y,-x] for x,y in r['plan']])@R.T
    delta=np.diff(np.vstack(([0.,0.],pred)),axis=0)
    out=[]
    for j,v in enumerate(pred):
        i=raw+5*(j+1);a=s.cut[i]
        B=np.r_[a,s.dims[i]['a17'][:2]]
        row=dict(t_s=round(s.t[i]-s.t[raw],4),raw=i)
        for kind,yaw in [('held',e[2]),('tangent',math.atan2(delta[j][1],delta[j][0]))]:
            A=np.r_[p0+v+ARM*unit(yaw),yaw,EGO[:2]]
            row[kind]=round(float(sat(A,B)),5)
        out.append(row)
    return out

def brake(s,seq,start):
    # Brake-only feasibility control. Same world and state until the intervention.
    r=seq[start];ego=r['actors']['ego'];v=r['speed']
    acc=seq[start-1]['applied']['accel'];steer=seq[start-1]['applied']['steer']
    previous=dict(s.log[start],**r['actors']);gaps=[];last=start
    for i in range(start+1,116):
        dt=s.t[i]-s.t[i-1]
        acc=max(-3.,acc-6.*dt)
        steer=float(np.clip(0.,steer-.35*dt,steer+.35*dt))
        ego,v,_=advance(ego,v,acc,steer,dt)
        a=dict(s.log[i],ego=ego,a17=s.cut[i].tolist())
        hits=contacts(previous,a,s.dims[i])
        gaps.append(s.metrics(i,a)['gap_m'])
        previous=a;last=i
        if hits:break
    return dict(start=start,stop_or_end=last,hit=hits,minimum_gap_m=min(gaps),end_speed=v)

def detail(s,key):
    folder=ROOT/'work'/key/'L1'
    seq=read(folder/'rollout.json')['states']; frames=[]
    for r in seq:
        if 'plan' not in r:continue
        n=r['raw'];u=r['uniad'];m=check_tracks(s,n,r)
        # ID 0 is associated to the actual a17 early in this experiment, not used by the controller.
        z=next((b for b in u['tracks'] if b['id']==0),None)
        proof=None
        if u.get('diffused_front'):
            p=folder/f'raw{n:03}'
            proof=read(p/'diffusion.json')
            assert proof['input_sha256']==[h((folder/f'raw{i:03}'/'front.png').read_bytes()) for i in range(n-16,n+1)]
            assert proof['inputs']==list(range(n-16,n+1)) and h((p/'recam.png').read_bytes())==proof['sha256']==u['diffused_front']
        a=score_plan(s,r)
        frames.append(dict(raw=n,speed=r['speed'],accel=r.get('applied',{}).get('accel'),gap=r['gap_m'],visible_pixels=r['sensor']['px']['a17'],
            first_intersect=next((x['raw'] for x in a if max(x['held'],x['tangent'])<0),None),separation=a,
            fwd=[v[1] for v in r['plan']],track=m,track0_score=z and z['score'],id0_to_motion=0 in u['motion_ids'] if 'motion_ids' in u else None,
            full_input=u['bgr_sha256'],recam=proof))
    return seq,dict(collision=at_contact(seq),decisions=frames,
      braking_tests=[brake(s,seq,i) for i in [60,65,75,80,85,90] if i<len(seq)-1])
def main(names):
    s=Scene();z={};data={};pairs={}
    for name in names:z[name],data[name]=detail(s,name)
    for a,b in [('native115','clean115'),('native115','gate115'),('clean115','diff115')]:
        if a in z and b in z:
            q=compare(z[a],z[b])
            q['driver_first_changed_bgr']=first(list(zip(z[a],z[b])),lambda x,y:'uniad' in x and 'uniad' in y and x['uniad']['bgr_sha256']!=y['uniad']['bgr_sha256'])
            pairs[a+'__'+b]=q
    print(json.dumps(dict(cases=data,contrast=pairs),indent=1,allow_nan=False))
if __name__=='__main__':main(sys.argv[1:])
