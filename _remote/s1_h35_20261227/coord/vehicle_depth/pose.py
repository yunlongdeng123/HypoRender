"""Isolate bounded camera-time actor correction from canonical actor representation.
No poses or camera tables written back. Use python -Bu pose.py 15000.
"""
from replay import *
def foreground(state):
    st=dict(state)
    st['bg']={k:np.empty((0,3) if k=='x' else (0,),dtype=np.float32) for k in ['x','op','size']}
    return st
def only(state,key,raw,cam,part,copy):
    # Evaluate a single actor, preserve own base positions, availability, and coordinate system.
    t=int(part['tag'][0]);index=state['ids'].index(t)
    s=dict(state,bank=dict(state['bank'],r=copy['bank']['r']))
    view=state['views'][raw,b.CAM[cam-1]]
    p,q,avail=actor_pose(s,view)
    enabled=avail[index]
    assert enabled
    empty=s['bank']['available'].copy()
    empty[:,np.arange(empty.shape[1])!=index]=False
    s['bank']['available']=empty
    j=int(cam!=1)
    X=part['uv'][:,j]
    ray,w,z,tags,_=samples(s,X,cam,raw)
    assert (tags==t).all()
    weights=np.zeros(len(w))
    for lo,hi in zip(*(lambda x:(x[:-1],x[1:]))(np.r_[0,np.bincount(ray,minlength=len(X)).cumsum()])):
        if hi<=lo:continue
        trans=np.cumprod(1.-w[lo:hi]);n=int((trans>=1.e-4).sum())
        if n:weights[lo:lo+n]=w[lo:lo+n]*np.r_[1.,trans[:n-1]]
    a=np.bincount(ray,weights,minlength=len(X))
    depth=np.bincount(ray,weights*z,minlength=len(X))/np.maximum(1.e-6,a)
    return dict(pos=p[index]/fac,rot=q[index],a=a,err=depth-part['gt'][:,j])
def unit(states,record):
    row,x,_=record
    raw=row['raw']
    positions=[];angles=[]
    fields=[]
    for j in [1,int(x['side'][0])]:
        runs=[only(states[m],row['name'],raw,j,x,states[n]) for m,n in [(0,0),(0,1),(1,0),(1,1)]]
        pos=float(np.linalg.norm(runs[0]['pos']-runs[1]['pos']))
        rot=float(np.degrees((runs[0]['rot'].inv()*runs[1]['rot']).magnitude()))
        positions.append(pos);angles.append(rot)
        for k in [0,1]:
            diff=runs[2+k]['pos']-runs[k]['pos']
            assert np.linalg.norm(diff-states[1]['bank']['corr'][raw]/fac)<1e-4
            assert (runs[2+k]['rot'].inv()*runs[k]['rot']).magnitude()<1.e-6
        fields.append({k:np.stack([v[k] for v in runs],axis=1) for k in ['err','a']})
    out={k:np.stack([p[k] for p in fields],axis=1) for k in ['err','a']}
    return out,dict(translation_delta_m=positions,angle_delta_deg=angles)
def summary(x,data):
    g=digest(x)
    valid=data['a']>=.5
    ok=valid&(abs(data['err'])<=g['tol']);h=ok.all(1)
    errors=data['err'][:,:,[0,3]]-g['solo_err']
    common=valid.all((1,2))
    bad=g['lost'][:,None]&~g['ok'][:,:,1]
    result=dict(beams=len(h),passed=h.sum(0).tolist(),covered=valid.all(1).sum(0).tolist(),
        flips_vs_solo_gpu=(ok[:,:,[0,3]]!=g['solo_ok']).sum((0,1)).tolist(),peak_replay_error_m=float(abs(errors[g['solo_covered']]).max(initial=0)),
        joint=int(common.sum()),joint_mae_m=mean(abs(data['err'][common]).mean(1)),
        conditional_mixed_lost_n=int(g['lost'].sum()),conditional_mixed_lost_hit=h[g['lost']].sum(0).tolist(),
        conditional_failed_signed_depth_m=mean(data['err'][bad]),conditional_failed_alpha=mean(data['a'][bad]),
        swap_only_pose_gain=int((h[:,2]&~h[:,3]).sum()),swap_only_pose_loss=int((~h[:,2]&h[:,3]).sum()))
    return result
def main(step):
    rows,_,proof=load(step)
    states=[foreground(restore(step,m)) for m in [0,1]]
    subset={k:r for k,r in rows.items() if r[0]['actor'] in ('a3','a7','a11','a17')}
    units={};poses={}
    for k,v in subset.items():units[k],poses[k]=unit(states,v)
    stats={}
    for name in ('a3','a7','a11','a17'):
        ids=[k for k in units if subset[k][0]['actor']==name]
        x=stack([subset[k] for k in ids])
        obs={f:np.concatenate([units[k][f] for k in ids]) for f in ['err','a']}
        r=summary(x,obs)
        r.update({k:np.percentile(np.concatenate([poses[i][k] for i in ids]),[0,50,100]).tolist() for k in poses[ids[0]]})
        print(name,r,flush=True)
        stats[name]=r
    details={k:dict(summary(subset[k][1],u),**poses[k]) for k,u in units.items()}
    ledger=dict(script=sha(__file__),engine=sha(HERE/'replay.py'),inputs=proof,step=step,groups=stats,units=details,
       notes=['Isolated actor rays only. Order [H shape H pose, H shape trial pose, trial shape H pose, trial shape trial pose].',
       'Only the learned bounded actor residual table changes. Each model retains its own canonical centers, rotation, scale, opacity, base trajectory, physical camera and frame coordinates. After translation by the per-frame offset, swapped actor centers and rotations agree in a shared frame to 0.1 mm and 1e-6 radians.',
       'Mixed lost refers to observed composed losses, not the isolated hit test. Conditional failed views use the same pixels where the trial missed the composed depth criterion. Swap-only-pose counts apply to trial shape. Position and angle group statistics are min/median/max.',
       'Differences indicate instantaneous sensitivity of frozen representations with co-learned pose corrections, not an estimate of retraining without trajectory optimization.'])
    output(HERE/f'pose_{step}.json',ledger)
if __name__=='__main__':main(int(sys.argv[1]))
