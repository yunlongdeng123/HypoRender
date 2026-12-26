"""Per-return depth and opacity on the exact same cohorts across three audited 5K settings."""
from paired import m,Path,np,inputs,count,HERE,sys
sys.path.insert(0,str(HERE.parent/'s1_visibility_loss_20261225'))
import four
names=['road','visibility','split']
def body(car):
    x=np.concatenate(car,axis=-1)
    assert np.all(x[:,:,3]==x[0,0,3])
    hit=(x[:,:,0]>=.5).all(1)
    close=hit&(abs(x[:,:,1])<=x[:,:,2]).all(1)
    joint=hit.all(0)
    out=dict(n=len(joint),joint=count(joint))
    for tag,q,h,c in zip(names,x,hit,close):
        f,r=q[:,1][:,joint]
        out[tag]=dict(both=count(h),close=count(c),joint_close=count(c&joint),
            joint_mae_m=np.abs([f,r]).mean(1).tolist(),joint_residual_m=m.summary(abs(f-r)),
            composite_mae_m=abs(q[:,4]).mean(1).tolist())
    return out
def detail(q,mk):
    z=q[:,mk]
    mass,actual,dz,del_z,static,tol,opacity,del_alpha,static_alpha,del_other=z
    return dict(n=len(mass),weak=count(mass>=.1),total_actor_mass=m.summary(actual),
        mass_bin_edges=[0,.1,.25,.5,.75,1.0001],mass_hist=np.histogram(mass,[0,.1,.25,.5,.75,1.0001])[0].tolist(),
        good=count((abs(dz)<=tol)&(opacity>=.5)),mae=m.summary(abs(dz)),
        del_good=count((abs(del_z)<=tol)&(del_alpha>=.5)),del_mae=m.summary(abs(del_z)),
        del_too_near=count((del_z < -tol)&(del_alpha>=.5)),del_too_far=count((del_z>tol)&(del_alpha>=.5)),
        del_hole=count(del_alpha<.5),del_other=count(del_other>=.1),
        static_good=count((abs(static)<=tol)&(static_alpha>=.5)),static_mae=m.summary(abs(static)))
def evaluate():
    prep,[old,new],_=inputs(False)
    prep2,[old2,pen]=four.viewsets()
    assert prep==prep2 and old==old2
    logs=[old,pen,new]
    out=dict(source=m.sha(Path(__file__)),inputs=old['inputs'],names=names,
        checkpoints=[s['checkpoint'] for s in logs],plan=m.read(HERE/'records/fit.json')['plan'])
    for g,raws,cams in [('four',m.FOUR,[1,3]),('late',m.LATE,[3])]:
        road=[];car=[];by_time=[]
        for i in raws:
            common=[]
            for k in cams:
                views=[m.load(i,k,prep,[r]) for r in logs]
                ref=views[0]
                x,y,z,o,b=ref['rays'].T
                x=x.astype(int);y=y.astype(int)
                take=ref['added'][y,x]&(o==0)
                x,y,z=x[take],y[take],z[take]
                road.append(np.stack([np.stack([v['front_lower'][take],v['a3'][y,x],v['depth'][y,x]-z,
                    v['delete_z'][y,x]-z,v['static_z'][y,x]-z,.15+.025*z,v['alpha'][y,x],
                    v['delete_alpha'][y,x],v['static_alpha'][y,x],v['delete_vehicles'][y,x]]) for v in views]))
                if g=='four':
                    x,y,z,b=ref['common'].T
                    x=x.astype(int);y=y.astype(int)
                    common.append(np.stack([np.stack([v['a3'][y,x],v['a3z'][y,x]-z,.15+.025*z,b,
                        v['depth'][y,x]-z]) for v in views]))
            if common:
                car.append(np.stack(common,axis=1))
                by_time.append(dict(raw=i,**body(car[-1:])))
        if car:
            out['car']=body(car);out['frames']=by_time
        q=np.concatenate(road,axis=-1)
        assert np.isfinite(q).all()
        strong=q[:,0]>=.5
        masks=dict(all=np.ones_like(strong[0]),initial_strong=strong[0],
            split_released=strong[0]&~strong[2],both_released=strong[0]&~strong[1]&~strong[2])
        out[g]={key:{name:detail(a,mk) for name,a in zip(names,q)} for key,mk in masks.items()}
        out[g]['strong']=strong.sum(1).tolist()
        assert out[g]['strong']==([145,33,24] if g=='four' else [2636,307,1640])
        de=out[g]['split_released']['split']
        assert de['n']==(121 if g=='four' else 996) and de['good']==0
        assert de['del_hole']+de['del_good']+de['del_too_near']+de['del_too_far']==de['n']
        print(g,de)
    assert [out['car'][n]['close'] for n in names]==[522,441,506]
    print(out['car'])
    m.save(HERE/'records/triage.json',out)
if __name__=='__main__':evaluate()
