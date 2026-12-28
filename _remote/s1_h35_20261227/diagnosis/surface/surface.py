"""CPU audit on frozen held-out vehicle beams. No images or checkpoints written.
Run using /root/autodl-tmp/envs/drivingeditor/bin/python -Bu surface.py 20000
"""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True

from pathlib import Path
import os,sys,math,json,numpy as np
HERE=Path(__file__).resolve().parent; B=HERE.parents[1];V=B/'coord/vehicle_depth'
sys.path.insert(0,str(V))
from audit import b,sha,read,load,digest,mean,R,PROOF,DEPTH
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import cv2
cv2.setNumThreads(1)
spec=read(R/'omni/complete.json')
assert sha(R/'omni/complete.json')==read(PROOF)['omni_proof']
omni={Path(r['path']).stem:r for r in spec['rows']}
def match(rows):
 for key,(row,x,tot) in rows.items():
    if row['actor'] not in ('a3','a17'):continue
    z=[];a=[]
    for j,k in enumerate([1,int(x['side'][0])]):
        fn=f"{row['raw']:03}_{b.CAM[k-1]}"
        file=R/'omni/renders'/(fn+'.npz')
        assert sha(file)==omni[fn]['npz_sha256']
        u,v=np.floor(x['uv'][:,j,None,:]+np.array([.5,0])[None,:,None]).astype(int).transpose(2,0,1)
        with np.load(file) as f:
            z.append(f['depth'][v,u]);a.append(f['opacity'][v,u])
    GT=x['gt']
    zz=np.stack([x['z'][:,:,1],x['solo_z'][:,:,1],np.stack(z,1)],2)
    aa=np.stack([x['alpha'][:,:,1],x['solo_alpha'][:,:,1],np.stack(a,1)],2)
    ok=(aa>=.5)&(abs(zz-GT[:,:,None,None])<=.15+.025*GT[:,:,None,None])
    hit=ok.all(1)
    assert int(hit[:,2,0].sum())==tot
    yield key,row,x,zz,aa,ok,hit

import io,subprocess,struct,hashlib,inspect,ast
from PIL import Image
from collections import Counter
def source():
    sys.path.insert(0,str(B.parent/'scene065_consistency_20261221'))
    import geometry as g
    assert sha(g.__file__)=='81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf'
    selected={r['raw']:r for r in b.idx['rows'] if r['actor'] in ('a3','a17') and r['usable']>=30}
    assert len(selected)==10
    h=hashlib.sha256();out={}
    dz=np.array(read(b.OFFSET)['dz_m'])
    train={r['raw']+k:r for r in selected.values() for k in range(-4,5) if k}
    train={i:r for i,r in train.items() if i%5!=4}
    proto=inspect.getsource(g.project).split('    seg=support')[0]
    scope=dict(vars(g));exec(proto+"    return idx[visible],z[visible],tx[visible],ty[visible]\n",scope)
    with open(g.read(g.S/'data/receipt.json')['source'],'rb') as f:
        for i in range(199):
            header=f.read(12)
            n=struct.unpack('<QI',header)[0]
            buf=f.read(n+4);h.update(header+buf)
            if i not in selected and i not in train:continue
            a=selected.get(i,train.get(i))
            frame=g.pb.Frame.FromString(buf[:-4])
            xyz,cp,beam,t=g.returns(frame,False)
            owner,vel=g.moving(frame,xyz)
            if i in train:
                tag=a['tag'];k=3
                c,=[c for c in frame.context.camera_calibrations if c.name==k]
                jj,z,xx,yy=scope['project'](i,frame,c,xyz,cp,t,vel)
                v=g.V[i,g.CAM[k]]
                labels=g.support(v,'instance')
                labs=(labels==tag)&(g.support(v,'valid')>0)&np.isin(g.support(v,'semantic'),np.arange(13,19))
                pix=yy*480+xx; ix=np.lexsort((z,pix))
                ids=ix[np.r_[True,np.diff(pix[ix])!=0]]
                ids=ids[(owner[jj[ids]]==tag)&labs[yy[ids],xx[ids]]]
                ref=z[ids];new=yy[ids];xx=xx[ids]
                d=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth'][new,xx]
                core=cv2.erode(labs.astype('B'),np.ones((3,3),'B'))[new,xx]
                out['train_%03d'%i]=np.stack((xx,new,ref,d,core),axis=1)
                continue
            file=R/'ref'/(a['name']+'_1.npz')
            assert sha(file)==b.rays[file.name]
            with np.load(file) as rr:ids=rr['beam'][rr['valid']].astype(int)
            ix=np.searchsorted(beam,ids)
            assert np.array_equal(beam[ix],ids) and np.all(owner[ix]==a['tag'])
            box,=[q for q in frame.laser_labels if q.id==g.candidates['aliases'][a['actor']]]
            pose=g.lidar.pose(frame.pose)
            p=box.box
            center=g.lidar.apply(pose,np.array([[p.center_x,p.center_y,p.center_z]]))[0]
            rot=pose[:3,:3]@Rotation.from_euler('z',p.heading).as_matrix()
            local=(xyz[ix]-center)@rot
            obs=read(b.C/'scene/observations/observations'/f'{i:03}.json')
            gt,=[q for q in obs['boxes'] if q['track']==box.id]
            M=np.asarray(gt['world_from_actor']).reshape(4,4)
            assert np.max(abs(M[:3,3]-center-[0,0,dz[i]]))<1e-6 and np.max(abs(rot-M[:3,:3]))<1e-6
            out[a['name']]=local
        h.update(f.read())
    assert h.hexdigest()==g.SOURCE==b.idx['segment']
    stream=io.BytesIO();np.savez(stream,**out)
    sys.stdout.buffer.write(stream.getvalue())
if __name__=='__main__' and sys.argv[1]=='--source':
    source();sys.exit(0)
from replay import restore,splats,actor_pose,T,fac,perm,torch,PROJECT
assert not torch.cuda.is_initialized()
# Adapt only the FOV clipping constant for training at 480.
src=ast.get_source_segment(PROJECT.read_text(),next(n for n in ast.parse(PROJECT.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='splats'))
assert src.count('[480,320]')==1
exec(src.replace('[480,320]','[240,160]').replace('def splats(','def low_splats('))
def coords(st,tag,raw,view,low):
    j=st['ids'].index(tag)
    v=st['views'][raw,b.CAM[view-1]]
    if low and view==1:
        v=dict(v,model_timestamp=-1.98+.02*raw)
        with np.load(b.R/f'cache/camera_{raw:03}.npz') as f:
            pose=np.linalg.inv(f['w2c'].astype(float))
            K=f['k'].astype(float)
            assert abs(f['timestamp']-v['model_timestamp'])<1e-6
    else:
        pose=T@v['T_source_world_from_camera'];pose[:3,:3]/=fac
        K=np.diag([1,1,1] if low else [2,2,1])@v['K']
    p,q,on=actor_pose(st,v)
    p0,q0,on0=actor_pose(dict(st,bank=dict(st['bank'],r=np.zeros_like(st['bank']['r']))),v)
    assert on[j] and on0[j]
    return K,pose,p[j],q[j],p0[j],q0[j]
def render(st,tag,raw,view,part,gt,low=False):
    K,pose,p,q,p0,q0=coords(st,tag,raw,view,low)
    a=st['dyn'][tag]
    native=a['x']/fac
    pos=native@q.as_matrix().T+(p-pose[:3,3])/fac
    cam=pos@pose[:3,:3]
    sub=dict(sd=a['sd'],op=a['op'],q=(q*Rotation.from_quat(a['q'][:,perm])).as_quat()[:,[3,0,1,2]])
    pix=np.floor(part+.5).astype(int)
    n=len(gt)
    h,ray,alpha,tile,z=(low_splats if low else splats)(sub,(cam,K,pose[:3,:3]),pix)
    h,ray,alpha,z=[v[tile] for v in [h,ray,alpha,z]]
    tol=.15+.025*gt;dz=z-gt[ray]
    mass=np.zeros(len(h));pct=np.full((n,3),np.nan)
    starts=np.r_[0,np.bincount(ray,minlength=n).cumsum()]
    for j,(i,k) in enumerate(zip(starts,starts[1:])):
        if i==k:continue
        tr=np.cumprod(1.-alpha[i:k]);u=int((tr>=1.e-4).sum())
        if not u:continue
        mass[i:i+u]=alpha[i:i+u]*np.r_[1.,tr[:u-1]]
        pct[j]=dz[i+np.searchsorted(1.-tr[:u],np.array([.1,.5,.9])*(1.-tr[u-1]))]
    def total(val):return np.bincount(ray,val,minlength=n).astype(float)
    A=total(mass)
    def avg(val):return total(mass*val)/np.maximum(1.e-6,A)
    uvz=np.c_[part,np.ones(n)]@np.linalg.inv(K).T
    local_axis=uvz@pose[:3,:3].T@q.as_matrix()
    cam_gt=uvz*gt[:,None]@pose[:3,:3].T
    local=(cam_gt+(pose[:3,3]-p)/fac)@q.as_matrix()
    local0=(cam_gt+(pose[:3,3]-p0)/fac)@q0.as_matrix()
    rotation_dz=(local@(q.as_matrix()-q0.as_matrix()).T)@pose[:3,2]
    pose_dz=rotation_dz+(p-p0)@pose[:3,2]/fac
    center=np.stack([avg(native[h,i]) for i in range(3)],1)
    expect=avg(z)-gt
    spread=np.sqrt(np.maximum(0.,avg((dz-expect[ray])**2)))
    w=tol[ray]
    return dict(local=local,local0=local0,axis=local_axis,rot_z=rotation_dz,pose_z=pose_dz,
        sa=A,bias=expect,pct=pct,center=center,
        mass=np.stack([total(mass*c) for c in (dz<-w,abs(dz)<=w,dz>w)],1),
        spread=spread,thin=total(mass*(abs(dz)<=.1)),
        centre_lateral=avg(np.linalg.norm(native[h]-local[ray]-local_axis[ray]*dz[:,None],axis=1)),
        size=avg(a['size'][h]),native_radius=avg(np.linalg.norm(native[h]-local[ray],axis=1)))
def seeds(st,tag):
    path=b.R/f'inputs/points3d_dynamic_{tag:03}.ply'
    assert sha(path)==read(b.C/'scene/sources.json')['ply'][path.name]['new']
    with path.open('rb') as f:
        while not f.readline().startswith(b'end_header'):pass
        d=np.fromfile(f,dtype=[('x','<f4',3),('n','<f4',3),('c','u1',3),('t','<f4')])
    index=st['ids'].index(tag)
    raw=np.rint((d['t']+1.98)/.02).astype(int)
    assert (raw%5!=4).all()
    bank=st['bank'];xyz=d['x']@T[:3,:3].T+T[:3,3]
    rot=Rotation.from_quat(bank['base_quaternions'][raw,index][:,perm])
    local=rot.inv().apply(xyz-bank['base_positions'][raw,index])/fac
    margin=st['cfg']['editable_init_box_margin_m']+bank['half_dims'][index]/fac
    return np.clip(local,-margin,margin),raw
def target(st,tag,t,k):
    row=st['views'][t,b.CAM[k-1]]
    assert t%5!=4  # sampler uses native front raw membership, not archived row.train.
    if k==1:
        a=np.load(b.R/f'cache/camera_{t:03}.npz')
        labels=a['labels']
        keep=(labels==tag)
        dep=a['depth'][0]/fac
    else:
        labels=np.asarray(Image.open(row['instance']))
        valid=np.asarray(Image.open(row['valid']))>0
        semantic=np.load(row['semantic'])
        dep=np.load(row['depth'])['depth']
        keep=(labels==tag)&valid&np.isin(semantic,np.arange(13,19))
    y,x=np.nonzero(keep&(dep>0))
    return np.stack((x,y),1),dep[y,x],int(keep.sum())
def ledger(step):
    counts=Counter();series=[]
    names=[b.C/'trials/z1/job'/j/'steps.jsonl' for j in ['formal_R','formal_SH']]+[b.J/f'scale_z/{x}/run/steps.jsonl' for x in range(10000,step+1,5000)]
    n=0
    for path in names:
        with path.open() as f:
            for line in f:
                a=json.loads(line);n+=1
                assert n==a['step'] and a['raw']%5!=4
                counts[a['raw'],a['camera_name']]+=1
                if n%1000==0:series.append([n,a['dynamic_points']])
    assert n==step
    return counts,dict(logs={str(path):sha(path) for path in names},dynamic_series=series)

def extract(step):
    packet,official,proof=load(step)
    data=subprocess.check_output(['/root/autodl-tmp/envs/hyporender-cpu/bin/python','-Bu',str(Path(__file__).resolve()),'--source'])
    local=np.load(io.BytesIO(data))
    counts,logs=ledger(step)
    st=restore(step,1);st.pop('bg')
    S={};F={};training={};trstat={}
    for name,t in [('a3',4),('a17',18)]:
        seed,ts=seeds(st,t)
        ix=st['ids'].index(t);half=st['bank']['half_dims'][ix]/fac
        S[t]=(seed,ts,half,cKDTree(seed))
        trstat[name]=dict(initial_raw_points=len(seed),initial_frames=len(np.unique(ts)),
            learned_centres_active=len(st['dyn'][t]['x']),half_box_m=half.tolist())
    results={};cal=[];train_rows={};paired={};target_summary={}
    for key,row,x,zz,aa,ok,hit in match(packet):
        actor=row['actor'];raw=row['raw'];t=int(x['tag'][0]);n=len(zz)
        z=zz[:,:,:,0];alpha=aa[:,:,:,0];gt=x['gt']
        seed,ts,half,tree=S[t]
        measured=local[key];assert measured.shape==(n,3)
        before=tree.query(measured)[0]
        adj=[i for i in range(raw-4,raw+5) if i%5!=4]
        coarse=seed[np.isin(ts,adj)]
        dlocal=cKDTree(coarse).query(measured)[0]
        values=[]
        for t0 in adj:
            assert counts[t0,b.CAM[2]] and counts[t0,b.CAM[0]]
            if (t,t0) not in paired:
                obs=local['train_%03d'%t0]
                paired[t,t0]=obs
                part,ref,area=target(st,t,t0,3)
                look=dict(zip((part[:,1]*480+part[:,0]).tolist(),ref))
                actual=np.asarray([look.get(int(x)+int(y)*480,0.) for x,y in obs[:,:2]])
                assert np.array_equal(actual,obs[:,3])
        avail=np.concatenate([paired[t,i] for i in adj])
        train_d=avail[:,3];zactual=avail[:,2]
        active=train_d>0
        target_summary[key]=dict(visible=len(avail),positive=int(active.sum()),missing=int((~active).sum()),
              farther_1m=int((train_d>zactual+1).sum()),closer_1m=int(((train_d<zactual-1)&active).sum()),
              correct=int((abs(train_d-zactual)<=.15+.025*zactual).sum()),core=int(avail[:,4].sum()))
        for j,k in enumerate([1,3]):
            sample=render(st,t,raw,k,x['uv'][:,j],gt[:,j])
            use=alpha[:,j,1]>=.5
            apeak=abs(sample['sa']-alpha[:,j,1]).max()
            zpeak=abs(sample['bias'][use]-z[use,j,1]+gt[use,j]).max()
            check=(sample['sa']>=.5)&(abs(sample['bias'])<=.15+.025*gt[:,j])
            flips=int((check!=ok[:,j,1,0]).sum())
            cal.append([apeak,zpeak,flips])
            assert flips==0 and zpeak<.01 and apeak<.01,(key,k,cal[-1])
            nei=[]
            for i in adj:
                index=t,i,k
                if index not in training:
                    part,ref,area=target(st,t,i,k)
                    if len(ref):
                        K,pose,p0,q0,pp,qq=coords(st,t,i,k,True)
                        axis=np.c_[part,np.ones(len(part))]@np.linalg.inv(K).T
                        local0=(axis*ref[:,None]@pose[:3,:3].T+(pose[:3,3]-pp)/fac)@qq.as_matrix()
                        q=dict(local0=local0,ref=ref,timestamp=np.full(len(ref),i),tol=.15+.025*ref,
                            part=part,axis=axis@pose[:3,:3].T@qq.as_matrix())
                        inside=(abs(q['local0'])<=half+.15).all(1)
                        q['inside']=inside
                    else:q=None
                    training[index]=q
                    train_rows[index]=[area,len(ref),counts[i,b.CAM[k-1]]]
                if training[index] is not None:nei.append(training[index])
            coords0=np.concatenate([q['local0'][q['inside']] for q in nei])
            close=cKDTree(coords0).query(measured)[0]
            # Compare held laser in its annotation box and the actual trained surface in nearby frames.
            # nearest same-view support per unique timestamp, exactly one selected sample per timestamp.
            enough=np.zeros(n)
            for q in nei:
                if q['inside'].any():enough+=cKDTree(q['local0'][q['inside']]).query(measured)[0]<=.10
            sample.update(train_dist=close,train_n=enough)
            # Adjacent actual visible right-hand returns, sampled on the original low grid.
            if j==1:
                for i in [raw-1,raw+1]:
                    obs=paired[t,i]
                    if not len(obs):continue
                    xy=obs[:,:2];ref=obs[:,2]
                    zt=render(st,t,i,k,xy,ref,True)
                    zt.update(gt=ref,targets=obs[:,3],core=(obs[:,4]>0))
                    F[t,i]=zt
            values.append(sample)
        o={k:np.stack([v[k] for v in values],1) for k in values[0]}
        o.update(ground=measured,box=measured/half,seed=before,seed_adj=dlocal,
             err=z-gt[:,:,None],alpha=alpha,ok=ok[:,:,:,0],hit=hit[:,:,0],alt=hit[:,:,1],
             gt=gt,owner=x['owner'][:,:,1,0],static=x['static'][:,:,1,0],core=x['core'].all(1),raw=np.full(n,raw))
        results[key]=o
        print(key,'GPU-check',np.round(cal[-1],6),'seed',mean(before),'Z errors',mean(abs(o['err']).mean(1)),flush=True)
    for actor,t in [('a3',4),('a17',18)]:
        for j,k in enumerate([1,3]):
            qlist=[q for (a,i,c),q in training.items() if a==t and c==k and q is not None]
            a=np.array([v for (a,i,c),v in train_rows.items() if a==t and k==c])
            r=merge(qlist)
            inside=r['inside']
            direction=r['axis']
            # Slab intersection with the expanded box. Test whether target depth lies beyond its exit.
            anchor=r['local0']-r['axis']*r['ref'][:,None]
            size=st['bank']['half_dims'][st['ids'].index(t)]/fac+.15
            lo=(-size-anchor)/direction
            hi=(size-anchor)/direction
            t0=np.minimum(lo,hi).max(1);t1=np.maximum(lo,hi).min(1)
            behind=(t0<=t1)&(r['ref']>t1)
            near=(t0<=t1)&(r['ref']<t0)
            trstat[actor][b.CAM[k-1]]=dict(frames=len(a),visits=int(a[:,2].sum()),pixels=int(a[:,0].sum()),
                depth_targets=int(a[:,1].sum()),inside_expanded_box=int(inside.sum()),
                behind_box_exit=int(behind.sum()),nearer_than_box=int(near.sum()),
                no_box_intersect=int((t0>t1).sum()),
                area_depth_share=float(a[:,1].sum()/max(a[:,0].sum(),1)),
                supervised_pixel_visits=int(a[:,1]@a[:,2]))
        samples=np.concatenate([q for (a,i),q in paired.items() if a==t])
        xy,yy,ref,old,core=samples.T
        valid=old>0;good=abs(ref-old)<=.15+.025*ref
        trstat[actor]['right_true_visible']=dict(n=len(samples),missing=int((~valid).sum()),nonzero=int(valid.sum()),correct=int(good.sum()),
            farther_1m=int((old>ref+1).sum()),nearer_1m=int(((old<ref-1)&valid).sum()),
            mean_positive_bias=mean((old-ref)[valid]),core=int(core.sum()),core_positive=int(((core>0)&valid).sum()),
            core_correct=int(((core>0)&good).sum()))
        s=merge([z for (a,i),z in F.items() if a==t])
        cov=s['sa']>=.5;bad=abs(s['bias'])>.15+.025*s['gt']
        trstat[actor]['right_train_neighbors']=dict(n=len(cov),frames=sum(a==t for a,i in F),
            coverage=int(cov.sum()),pass_count=int((cov&~bad).sum()),
            late=int((cov&bad&(s['bias']>0)).sum()),early=int((cov&bad&(s['bias']<0)).sum()),
            mean_dz=mean(s['bias'][cov]),mae=mean(abs(s['bias'][cov])),alpha=mean(s['sa']))
    return results,dict(train_views=target_summary,proof=proof,omni_record_sha=sha(R/'omni/complete.json'),runtime=st['info'],
               actor_support=trstat,logs=logs,calibration_max=np.max(cal,0).tolist(),source_sha=b.idx['segment'])
def merge(q):
    return {k:np.concatenate([w[k] for w in q]) for k in q[0]}

def inside(d,q):
    return {k:x[q] for k,x in d.items()}
def count(x):return int(x.sum())
def quartet(z,o):
    return [count((z==a)&(o==b)) for a,b in [(1,1),(1,0),(0,1),(0,0)]]
def basic(d):
    h=d['hit'];z,s,o=h.T
    return dict(n=len(z),good=h.sum(0).tolist(),paired=quartet(z,o),solo_omni=quartet(s,o),
                covered=(d['alpha']>=.5).all(1).sum(0).tolist())
def views(d,mask):
    n=count(mask)
    if not n:return dict(n=0)
    z=d['err'][mask];a=d['alpha'][mask];ok=d['ok'][mask]
    use=a[:,1]>=.5
    gt=d['gt'][mask];tol=.15+.025*gt
    take=(a>=.5).all(1)
    q=d['pct'][mask]
    medok=use&(abs(q[:,1])<=tol)
    meanok=ok[:,1]
    signed=d['bias'][mask];delay=use&(signed>tol)
    right=d['mass'][mask]
    near=d['train_dist'][mask]
    s=dict(n=n,good=ok.sum(0).tolist(),covered=(a>=.5).sum(0).tolist(),
        all_covered=count(take),mean_dz=mean(z[take]),mae=mean(abs(z[take])),alpha=mean(a),
        solo_issues=[count(~use),count(use&(signed<-tol)),count(delay)],
        solo_near_gt=count(use&(abs(signed)<=tol)),solo_median_good=count(medok),
        median_recovered=count(medok&~meanok),median_lost=count(~medok&meanok),
        late_median_still_late=count(delay&(q[:,1]>tol)),late_even_q10=count(delay&(q[:,0]>tol)),
        centre_p10_p50_p90_delta=mean(q[use]),late_p10_p50_p90=mean(q[delay]),
        alpha_mass=mean(right),late_alpha_mass=mean(right[delay]),late_mean_alpha=mean(a[delay,1]),
        late_mean_bias=mean(z[delay,1]),late_static=mean(d['static'][mask][delay]),
        late_dz_spread=mean(d['spread'][mask][delay]),
        late_visible_within_10cm=mean(d['thin'][mask][delay]),
        late_scale_max=mean(d['size'][mask][delay]),
        late_centres_off_ray=mean(d['centre_lateral'][mask][delay]),
        late_mean_local_centre_minus_reconstructed_hit=mean((d['center']-d['local'])[mask][delay]),
        late_mean_signed_pose_projection=mean(d['pose_z'][mask][delay]),
        late_abs_rotation_projection=mean(abs(d['rot_z'][mask][delay])),
        late_abs_pose_projection=mean(abs(d['pose_z'][mask][delay])),
        nearby_train_10cm=count(near<=.10),nearby_train_10cm_two_views=count(d['train_n'][mask]>=2),
        labels_15cm=count(near<=.15),observed_seed_10cm=count(np.repeat(d['seed'][:,None],2,1)[mask]<=.10),
        near_seed_10cm=count(np.repeat(d['seed_adj'][:,None],2,1)[mask]<=.10),
        low_static=count(d['static'][mask]<.01),core=count(np.repeat(d['core'][:,None],2,1)[mask]))
    return s
def describe(d):
    s=basic(d)
    z,solo,o=d['hit'].T;only=(~z&o);failed=only[:,None]&~d['ok'][:,:,0]
    s.update(alt_good=d['alt'].sum(0).tolist(),omni_only_solo_success=count(only&solo),omni_only_camera_fail=failed.sum(0).tolist(),
             omni_only_both_fail=count(failed.all(1)),core=basic(inside(d,d['core'])),omni_only_core=count(only&d['core']),
             train_seed_10cm=count(d['seed']<=.1),train_adj_seed_10cm=count(d['seed_adj']<=.1),
             mean_nearest_seed=mean(d['seed']),avg_gt=mean(d['gt']),mean_local=mean(d['ground']),local_min=d['ground'].min(0).round(3).tolist(),local_max=d['ground'].max(0).round(3).tolist())
    median=((d['sa']>=.5)&(abs(d['pct'][:,:,1])<=.15+.025*d['gt'])).all(1)
    s.update(solo_median_good=count(median),solo_median_transition=quartet(solo,median),
        eval_both_covered_mae=mean(abs(d['err'][(d['alpha']>=.5).all((1,2))]).mean(1)))
    for j,name in enumerate(('front','right')):
        loc=np.zeros_like(failed);loc[:,j]=True
        s[name]=dict(all=views(d,loc),omni_only_failed=views(d,loc&failed))
    return s
def group(d):
    s=describe(d)
    z,solo,o=d['hit'].T
    bad=~z&o
    sub={}
    x,y,w=d['box'].T
    for key,sel in dict(rear=x<=-.7,nose=x>=.7,mid=abs(x)<.7,outer_side=abs(y)>=.7,
            rim=~d['core'],core=d['core'],low=w<-.33,middle=abs(w)<=.33,high=w>.33,
            seed_close=d['seed']<=.1,seed_far=d['seed']>.1,both=z&o,
            z_only=z&~o,omni_only=bad,neither=~(z|o)).items():
        q=inside(d,sel)
        if len(q['hit'])==0:continue
        r=basic(q)
        a=q['alpha'][:,:,1]>=.5
        right=a[:,1]
        r.update(right_late=count(right&(q['err'][:,1,1]>.15+.025*q['gt'][:,1])),
              right_abs=mean(abs(q['err'][right,1,1])),late_right_alpha=mean(q['alpha'][:,1,1]),
              adj_seed_10cm=count(q['seed_adj']<=.10))
        sub[key]=r
    s['cohorts']=sub
    s['omni_only_failed_views']=views(d,bad[:,None]&~d['ok'][:,:,0])
    return s

def main(step):
    rows,proof=extract(step)
    groups={};units={k:describe(r) for k,r in rows.items()}
    for name in ['a3','a17']:
        r=merge([x for k,x in rows.items() if k.endswith('_'+name)])
        groups[name]=group(r)
        print(name,groups[name]['paired'],groups[name]['right']['omni_only_failed'],proof['actor_support'][name],flush=True)
    src=b.W/'s1_multiview_a9_20261204'
    prep=src/'code/prepare_lidar.py'
    assert 'keep&=~inside' in prep.read_text() and 'nearest static return' in read(src/'data/lidar_fast/receipt.json')['depth']
    code=[V/'audit.py',V/'replay.py',PROJECT,prep,src/'data/lidar_fast/receipt.json',src/'code/multiview.py',
        b.R/'base_code/front3_data.py',b.R/'base_code/pair_losses.py',b.R/'base_code/editable_models.py',
        b.R/'engine/utils/hybrid30k_losses.py',b.R/'engine/utils/paper_losses.py',b.B6/'dual.py',B/'scale_z/train_z.py']
    proof['programs']={str(k):sha(k) for k in code}
    assert len(rows)==10 and sum(g['n'] for g in groups.values())==1918
    assert not torch.cuda.is_initialized()
    out=dict(source=sha(__file__),step=step,proof=proof,groups=groups,units=units,
        depth_weight={i:.1*math.exp(-i/8000.) for i in [1,5000,10000,15000,20000,25000,30000,35000]},
        protocol=[
        '39 held-time physical 960x640 diagnostic, 10 eligible FR vehicle units (1,918 paired returns) for a3 and a17. This is separate from 832x480 matching. Includes failures of visual registration. Omni40 fitted these times and has composed optical depth only.',
        'Method vectors [Z full, Z target only, Omni40 full]. Paired quadrant [both good, Z only, Omni only, neither]. Alpha >=.5 and abs(Z-GT)<=.15+.025*GT required on both cameras. Alternate pixel uses floor(uv) instead of floor(uv+.5). Units and group pooling are by beam, not by timestamp.',
        'Omni-only camera failures count only individual Z full view misses among Omni-only passing beams. Core is the archived 3x3 vehicle-mask criterion in both views. Beam position uses original TOP xyz transformed to the matching raw vehicle frame. Rear x<=-.7, nose x>=.7, outer side |y|>=.7, height thirds, normalized by box half dimensions. Some regions overlap.',
        'Camera conditional quantities use measured optical-Z in metres. Positive is deeper. Solo issues [undercovered, early, late]. Late-only statistics refer to covered Z solo misses on the far side of tolerance in this subset. Means of dz and MAE require coverage of all three methods. Quartets for median use [mean and median pass, mean only, median only, neither].',
        'CPU solo replay independently validated against captured GPU values for all 3,836 view observations. calibration_max [absolute alpha, covered depth in m, largest single-view hit flip count]. Quantiles q10/50/90 are per-ray normalized front-to-back visible opacity on projected splat centres. Mass [too near, tolerance band, too far] unnormalized. Centres off ray measures lateral distance from centre to same-z ray location. Pose projection uses fixed backprojected hits transformed with/without learned residual, not rerasterization.',
        'Seed distances use the canonicalized training PLY after box clamping. Adjacent support is the eight train raws within four raw steps, nearest same-camera depth target inside annotation box +15 cm at the base actor pose. Count once per train view, then aggregate per held-out beam. Nearest seed and target support are separate diagnostics.',
        'actor_support pools unique adjacent train frames. Every actual raw and camera is checked in training steps logs, rather than using stale train flags from an earlier experiment. Camera totals use target label and nonzero training depth, including nonmatching returns. Right labels require semantic and lens agreement. Slab depth tests use the corresponding training camera and nominal pose.',
        'right_true_visible recomputes visible TOP first returns with original rolling and velocity compensation on actual training right views, nearest per pixel, requiring correct vehicle label. Counts and errors compare these against real targets used in sparse depth supervision. right_train_neighbors replays the learned single vehicle at 480 on the immediately adjacent raw pair of each held view using those same genuine sensor points. It is a diagnostic, not training or a second official metric.',
        'Only the right-road static model receives D coverage. Z uses full-frame sparse inverse-depth error on mixed opacity-adjusted depth, not a supervised vehicle quantile. Weight=.1*exp(-step/8000). The side NPZ is static-only by construction. Associations do not measure the causal effect of replacing it.'])
    b.save(HERE/f'surface_{step}.json',out)
    print('OK',step,sha(HERE/f'surface_{step}.json'),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

