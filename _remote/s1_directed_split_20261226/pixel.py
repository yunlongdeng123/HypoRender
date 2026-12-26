"""Two single-factor CPU diagnostics on repeated static-road observations. Never used as labels here."""
from witness import *
def targets(xyz,raws,i,v,offset):
    C=np.asarray(v['T_source_world_from_camera']);K=np.asarray(v['K'])
    q=(xyz-C[:3,3])@C[:3,:3]
    z=q[:,2]
    x,y=np.floor((q@K.T)[:,:2]/np.maximum(.1,z)[:,None]+offset).astype(int).T
    ids=np.where((x>=0)&(y>=0)&(x<480)&(y<320)&(z>1)&(z<65)&(abs(raws-i)>=5))[0]
    key=y[ids]*480+x[ids]
    order=np.lexsort((z[ids],raws[ids],key));key=key[order];idx=ids[order]
    one=np.r_[True,(np.diff(key)!=0)|(np.diff(raws[idx])!=0)]
    key=key[one];idx=idx[one]
    order=np.lexsort((z[idx],key))
    key=key[order];idx=idx[order]
    k,j,n=np.unique(key,return_index=True,return_counts=True)
    first=np.full(320*480,1.e5);mid=first.copy()
    first[k]=z[idx[j]]
    mid[k]=.5*(z[idx[j+n//2]]+z[idx[j+(n-1)//2]])
    def accept(centre):
        good=abs(z[idx]-centre[key])<=s.tol(centre[key])
        low=np.full(len(centre),199);high=np.zeros(len(centre))
        np.minimum.at(low,key[good],raws[idx[good]]);np.maximum.at(high,key[good],raws[idx[good]])
        return np.where(high-low>=5,centre,0.).reshape(320,480)
    return accept(first),accept(mid)
def score(a):
    z,del_z,del_alpha,t,half,med=a
    old=(del_alpha>=.5)&(abs(del_z-z)<=s.tol(z))
    out={'n':len(z),'del_good':count(old)}
    for key,v in [('base',t),('half_pixel',half),('median',med)]:
        obs=v>0
        ok=abs(v-z)<=s.tol(z)
        joint=obs&(t>0)
        err=v-z
        shared=joint&(del_alpha>=.5)
        def mae(x):return float(abs(x).mean()) if len(x) else None
        out[key]=dict(observed=count(obs),correct=count(obs&ok),joint=count(joint),original_correct=count(joint&(abs(t-z)<=s.tol(z))),
            joint_correct=count(joint&ok),mae_m=mae(err[obs]),paired_mae_m=[mae(x[joint]-z[joint]) for x in (t,v)],
            early=count(obs&(err < -s.tol(z))),late=count(obs&(err>s.tol(z))),
            vs_model=count(shared),matched_mae_m=[mae(x[shared]-z[shared]) for x in (del_z,v)],
            correct_on_miss=count(obs&~old&ok),wrong_on_miss=count(obs&~old&~ok),wrong_on_hit=count(obs&old&~ok))
    return out
def run_pixel():
    prep,logs,_=inputs(False)
    f=m.H/'world_support.npz'
    previous=m.read(HERE/'records/witness.json')
    assert m.sha(f)==previous['cloud'] and previous['project_sha']==m.sha(Path(s.__file__))
    with np.load(f,allow_pickle=False) as d:xyz,raws=d['xyz'],d['raws']
    assert all(raws%5!=4)
    V=next(p for p in s.PINS if p.name=='views.json')
    assert m.sha(V)==s.PINS[V]
    v={(d['raw'],d['camera']):d for d in m.read(V)}
    output=dict(source=m.sha(Path(__file__)),previous=m.sha(HERE/'records/witness.json'),views=[])
    for label,times,cams in [('four',m.FOUR,[1,3]),('late',m.LATE,[3])]:
        arrays={name:[] for name in ['all','released','ordinary']}
        for i in times:
            for k in cams:
                assert i%5==4
                view=v[i,m.CAM[k]]
                t,med=targets(xyz,raws,i,view,0.)
                half,_=targets(xyz,raws,i,view,.5)
                obs,z0=s.project(xyz,raws,i,view)
                assert np.array_equal(t,np.where(obs,z0,0.))
                a,b=[m.load(i,k,prep,[l]) for l in logs]
                x,y,z,o,beam=a['rays'].T
                x=x.astype(int);y=y.astype(int)
                road=a['added'][y,x]&(o==0)
                released=road&(a['front_lower']>=.5)&(b['front_lower']<.5)
                other=a['safe'][y,x]&(a['o'][y,x]==0)&(o==0)
                q=np.stack([z,a['delete_z'][y,x],a['delete_alpha'][y,x],t[y,x],half[y,x],med[y,x]])
                tmp=dict(raw=i,k=k)
                for name,mask in zip(arrays,[road,released,other]):
                    arrays[name].append(q[:,mask])
                    tmp[name]=score(q[:,mask])
                output['views'].append(tmp)
        r={name:score(np.concatenate(arrays[name],axis=-1)) for name in arrays}
        for name,row in r.items():
            v0=previous[label][name]
            assert row['base']['observed']==v0['observed'] and row['base']['correct']==v0['confirmed']
            print(label,name,*[(key,row[key]['observed'],row[key]['correct'],row[key]['joint'],row[key]['original_correct'],row[key]['joint_correct'],row[key]['paired_mae_m'],row[key]['early'],row[key]['late']) for key in ['base','half_pixel','median']],flush=True)
        output[label]=r
    m.save(HERE/'records/pixel.json',output)
if __name__=='__main__':run_pixel()
