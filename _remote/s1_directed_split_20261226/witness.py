"""Training-only repeated road returns as a potential static target, scored against withheld measurements.
No renderer, model, or interpolation is used to propose targets. Keep the existing witness rule.
"""
from paired import m,Path,np,inputs,count,HERE,sys
sys.path.insert(0,str(HERE.parent/'s1_visibility_loss_20261225'))
import support_pair as s
def scores(q):
    if q.shape[1]==0:return dict(n=0,observed=0)
    obs,z0,z,opacity,deleted,other=q
    obs=obs>0
    good=obs&(abs(z0-z)<=s.tol(z))
    old_good=(opacity>=.5)&(abs(deleted-z)<=s.tol(z))
    bad=(~old_good)
    calc=obs&(opacity>=.5)
    return dict(n=len(z),observed=count(obs),confirmed=count(good),
        old_good=count(old_good),good_on_miss=count(good&bad),wrong_on_miss=count(obs&~good&bad),
        observed_on_hit=count(obs&old_good),wrong_on_hit=count(obs&old_good&~good),
        other=count(other>=.1),under_opacity=count(good&bad&(opacity<.5)),wrong_depth=count(good&bad&(opacity>=.5)),
        z_abs_m=m.summary(abs(z0[obs]-z[obs])),
        joint_opaque=count(calc),proposed_mae_m=m.summary(abs(z0[calc]-z[calc])),deleted_mae_m=m.summary(abs(deleted[calc]-z[calc])))
def run():
    prep,logs,_=inputs(False)
    for p,h in s.PINS.items():assert m.sha(p)==h
    path=m.H/'world_support.npz'
    ref=m.read(m.REC/'reveal.json')
    assert m.sha(path)==ref['source']
    with np.load(path,allow_pickle=False) as f:
        xyz=f['xyz'];raws=f['raws']
    assert set(np.unique(raws))==set(i for i in range(199) if i%5!=4)
    v={ (d['raw'],d['camera']):d for d in m.read(next(p for p in s.PINS if p.name=='views.json'))}
    reference=m.read(s.REC/'support_pair.json')
    assert m.sha(Path(s.__file__))==reference['source']
    output=dict(source=m.sha(Path(__file__)),project_sha=reference['source'],cloud=ref['source'],
          samples=len(raws),training_raws=len(np.unique(raws)),views=[])
    for label,times,cams in [('four',m.FOUR,[1,3]),('late',m.LATE,[3])]:
        arrays={name:[] for name in ['all','released','ordinary']}
        car=[]
        for i in times:
            for k in cams:
                assert i%5==4
                view=v[i,m.CAM[k]]
                assert not view['train']
                # Freeze the proposed depth before loading any observed data or renders for this camera.
                obs,z0=s.project(xyz,raws,i,view)
                a,b=[m.load(i,k,prep,[l]) for l in logs]
                x,y,z,o,beam=a['rays'].T
                x=x.astype(int);y=y.astype(int)
                road=a['added'][y,x]&(o==0)
                released=road&(a['front_lower']>=.5)&(b['front_lower']<.5)
                other=a['safe'][y,x]&(a['o'][y,x]==0)&(o==0)
                q=np.stack([obs[y,x],z0[y,x],z,a['delete_alpha'][y,x],a['delete_z'][y,x],a['delete_vehicles'][y,x]])
                tmp=dict(raw=i,k=k)
                for name,mask in zip(arrays,[road,released,other]):
                    arrays[name].append(q[:,mask])
                    tmp[name]=scores(q[:,mask])
                output['views'].append(tmp)
                core=m.cv2.erode(((a['o']==4)&np.isin(a['sem'],range(13,19))&a['valid']).astype('B'),np.ones((5,5),'B'))>0
                sel=core[y,x]&(o==4)
                car.append(q[:,sel])
        r={name:scores(np.concatenate(arrays[name],axis=-1)) for name in arrays}
        mask,z0,z,opacity,deleted,other=np.concatenate(car,axis=-1)
        mask=mask>0
        behind=mask&(z0>z+s.tol(z))
        r['vehicle']=dict(n=len(z),observed=count(mask),behind=count(behind),
            near_or_ambiguous=count(mask&~behind),closer_than_car=count(mask&(z0<z-s.tol(z))),
            strong_delete_behind=count(behind&(opacity>=.5)&(abs(deleted-z0)<=s.tol(z0))))
        check=reference['summary'][label]
        assert check['behind']['n']==r['vehicle']['behind']
        assert check['confirmed']['n']==r['all']['confirmed']
        assert check['ordinary']['n']==r['ordinary']['n']
        assert check['conflict']['delete']['road']['strong_ok']==r['all']['old_good']
        assert r['released']['n']==(121 if label=='four' else 996)
        print(label,r,flush=True)
        output[label]=r
    m.save(HERE/'records/witness.json',output)
if __name__=='__main__':run()
