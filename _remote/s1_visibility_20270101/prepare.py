"""Construct an isolated CPU experiment from raw selected LiDAR and camera metadata."""
from pathlib import Path
import sys,os,hashlib,shutil,json,time
from collections import Counter
import numpy as np,cv2
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent
G=H.parent/'s1_geometry_20261231'
N=Path('/root/autodl-tmp/_wsjob')/G.name
X=N.parent/'s1_visibility_20270101'
I=N.parent/'s1_identity_20261230'
CAMS=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def blob(p,v):p.write_bytes((json.dumps(v,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode())
def space():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and min(shutil.disk_usage(p).free for p in ('/',N,X))>10**10
def load(f,digest):
    assert sha(f)==digest,str(f)
    with np.load(f,allow_pickle=False) as v:return dict(v)
cfg=read(H/'plan.json')
def make():
    space()
    sys.path[:0]=[str(G),str(H.parent/'s1_identity_20261230')]
    import refine_projection as rp
    import seed_common as seeds
    from refine_projection import test,torch
    cv2.setNumThreads(1)
    b,m,_=test.load()
    assert not b.bank.enabled_residual and abs(b.scale-seeds.scale)<1e-9
    poses=b.bank.base_positions.numpy();quat=b.bank.base_quaternions.numpy()
    sel=read(I/'seeds/selection.json')
    seeddata=load(I/'seeds/pcd_rows.npz',sel['pcd_rows'])
    base=N/'editgeo/support'
    ev=read(base/'manifest.json')
    assert ev['plan']==cfg['edit_protocol'] and len(ev['rows'])==83 and not ev['sweep_conflicts']
    plan=G.parent/'s1_robust_20261230/edit_plan.json'
    assert sha(plan)==cfg['edit_protocol']
    requests={v['actor']:v for v in read(plan)['requests']}
    assert sha(N/'cohort/keys.json')==cfg['cohort']
    cohort=read(N/'cohort/keys.json')
    views={(v['raw'],CAMS.index(v['camera'])):v for v in read(N/'runtime/views.json')}
    assert sha(N/'masks/manifest.json')==ev['masks']
    masks={v['file']:v['sha256'] for v in read(N/'masks/manifest.json')['rows']}
    fs=read(N/'masks/fields/index.json')['files']
    cover=read(N/'cover/manifest.json')['files']
    total={}
    for name,req in sorted(requests.items(),key=lambda v:int(v[0][1:])):
        space()
        code=req['ours_owner'];j=b.bank.index[code]
        assert name=='a'+str(code-1)
        trials={(r['raw'],CAMS.index(r['camera'])):r for r in ev['rows'] if r['actor']==name}
        extra={(i,k) for a,l,t,k in cfg['extra_eval'] if a==name for i in range(l,t+1)}
        testkeys=sorted(set(trials)|extra)
        guard={i+dt for i,_ in testkeys for dt in range(-cfg['protected_time_radius'],cfg['protected_time_radius']+1)}
        candidates=sorted(set((u['raw'],CAMS.index(u['camera'])) for u in cohort if u['actor']==name and u['raw'] not in guard))
        # Uniform coverage within each available sensor.
        pools=[[p for p in candidates if p[1]==k] for k in range(3)]
        quota=[0]*3
        for _ in range(min(len(candidates),cfg['views_train_cap'])):
            k=min((j for j in range(3) if quota[j]<len(pools[j])),key=lambda j:(quota[j],-len(pools[j])))
            quota[k]+=1
        fit=sorted(pools[k][t] for k in range(3) for t in np.linspace(0,len(pools[k])-1,quota[k]).round().astype(int))
        assert len(fit)>=8 and all(i not in guard for i,k in fit)
        seedfile=seeds.paths(code);assert sha(seedfile)==sel['files'][seedfile.name]
        pts,raw=seeds.load(seedfile)
        assert np.array_equal(raw,seeddata['raw'][seeddata['owner']==code])
        valid=~np.isin(raw,list(guard));a=seeds.model(pts[valid]);raw=raw[valid]
        q=rp.rotation(quat[:,j])[raw]
        canonical=np.einsum('ni,nij->nj',a-poses[raw,j],q)
        lim=b.bank.half_dims[j].numpy()+b.scale*b.bank.args.editable_init_box_margin_m
        clipped=(abs(canonical)>lim).any(1)
        x=canonical.clip(-lim,lim)/b.scale
        assert len(x)>16 and np.max(abs(x))<20
        rng=np.random.default_rng(cfg['seed']+code)
        # Randomized voxel ordering spreads a constant upper budget over observed surfaces.
        ids=rng.permutation(len(x))
        _,one=np.unique(np.floor(x[ids]/.04).astype('i4'),axis=0,return_index=True)
        keep=ids[np.r_[np.sort(one),np.setdiff1d(np.arange(len(x)),one)][:cfg['max_seeds']]]
        pos=x[keep]
        nn=cKDTree(pos).query(pos,k=4)[0][:,1:]
        sigma=np.sqrt(np.mean(nn*nn,1)).clip(.008,.24)
        assert not set(raw[keep])&guard
        world=torch.tensor((pos*b.scale).astype('f'))
        def projection(i,k,shift):
            key=i,CAMS[k];s=b.rolling.rows[key]
            cam=test.view(*key,np.asarray(s['c2w']),s['t'],False)
            P,Q,av=b.bank.pose_for(cam)
            assert av[j],key
            rot=rp.rotation(Q[j].numpy())
            rel=world@torch.tensor(rot.T)
            spin=m.angular(b.bank,cam,Q)[j]
            vel=.2*b.bank.velocity_for(cam)[j]+torch.linalg.cross(spin.expand_as(rel),rel)
            delta=seeds.T[:3,:3]@np.array(shift)
            assert abs(np.linalg.norm(delta)/b.scale-np.linalg.norm(shift))<1.e-6
            xx=(rel+P[j]+torch.tensor(delta.astype('f'))-s['centre'])@s['axes']
            zc,_=m.solve(xx,vel@s['axes'],s,b.scale,False)
            K=rp.cal[key].copy();K[:2]*=.5
            x,y,z=(zc.numpy()/b.scale).T
            safe=np.maximum(z,.2);x=x/safe;y=y/safe
            u=x*K[0,0]+K[0,2]-.5;v=y*K[1,1]+K[1,2]-.5
            a=K[0,0]*sigma/safe;d=K[1,1]*sigma/safe
            return np.stack((u,v,z,(1+x*x)*a*a,x*y*a*d,(1+y*y)*d*d),1).astype('f')
        info=dict(actor=name,seeds=len(keep),eligible=len(x),clipped=int(clipped.sum()),raws=len(set(raw[keep])),
                  seed_median=float(np.median(sigma)),views=[])
        dest=X/name;dest.mkdir(exist_ok=True)
        np.savez(dest/'seeds.npz',local_m=pos,sigma=sigma,raw=raw[keep],index=np.flatnonzero(valid)[keep])
        for idx,(i,k) in enumerate(fit+testkeys):
            train=idx<len(fit); key=i,k
            v=views[key]
            fn=f'{i:03}_{k}.npz'
            labels=load(N/'masks'/fn,masks[fn])['physical']
            assert labels.shape==(320,480)
            for tag in ['semantic','valid','depth']:assert sha(v[tag])==v['input_sha256'][tag]
            sem=np.load(v['semantic']);ok=cv2.imread(v['valid'],0)>0
            fields=load(N/'masks/fields'/fn,fs[fn])
            body=(labels==code)&ok
            if not body.any():raise ValueError((name,i,k))
            outside=((labels==0)|(labels==255))&ok
            distance=cv2.distanceTransform((~body).astype('B'),cv2.DIST_L2,5)
            near=outside&(distance<=9)
            # Native front depth rays are reprojected onto the same rectified grid as the other cameras.
            rayfile=f'rays_{i:03}.npz'
            rays=load(N/'cover'/rayfile,cover[rayfile])['hits']
            rays=rays[rays['cam']==k]
            if train:
                assert i not in guard
                testtime={r for r,c in testkeys}
                assert not (set(rays['ref'].tolist())&testtime)
            s=b.rolling.rows[i,CAMS[k]]
            xx=(torch.from_numpy(rays['xyz'].copy())*b.scale-s['centre'])@s['axes']
            yy,_=m.solve(xx,None,s,b.scale,False)
            K=rp.cal[i,CAMS[k]].copy();K[:2]*=.5
            uv=(yy.numpy()@K.T)
            px,py=np.floor(uv[:,:2]/uv[:,2:]).astype(int).T
            on=(px>=0)&(py>=0)&(px<480)&(py<320)
            if k and len(px):assert np.mean((py*480+px)==rays['pix'])>.98
            depth=np.full_like(labels,np.inf,dtype='f')
            np.minimum.at(depth,(py[on],px[on]),rays['depth'][on]);depth[~np.isfinite(depth)]=0
            depth[~outside]=0
            trusted=(sem<=10)&~fields['conflict']&~fields['inactive']&(fields['exact']==0)
            trusted=(cv2.erode(trusted.astype('B'),np.ones((3,3),'B'))>0)&near&(labels==255)
            beam=(depth>0)&near
            pack=dict(proj=projection(i,k,[0.,0.,0.]),body=body,near=near,unknown=near&(labels==255),trusted=trusted,
                      known=near&(labels==0),scene=near&(sem<=10),beam=beam,depth=depth,all_valid=outside,
                      far=(distance>9)&(distance<=24)&outside,other=ok&~outside&~body)
            if key in trials:
                row=trials[key];ed=load(base/row['file'],row['sha256'])
                laser=N.parent/'s1_mask_roster_20261230/laser'
                lf=load(laser/fn,read(laser/'index.json')['files'][fn])
                with np.load(v['depth']) as nz:direct=nz['depth'].astype('f')
                direct=np.where(direct>0,direct,np.inf)
                np.minimum.at(direct,(lf['ev_y'],lf['ev_x']),lf['ev_z'])
                pack['block_depth']=np.where(np.isfinite(direct),direct,0.).astype('f')
                for op in ['left','right']:
                    if row['checks'][op]['status']!='CLEAR_ANNOTATED_BOXES':continue
                    delta=req['offsets_world_m'][op]
                    assert abs(np.linalg.norm(delta)-.75)<1.e-6
                    pack[op]=projection(i,k,delta)
                    for metric in ['old','blocked','arrive']:
                        pack[op+'_'+metric]=ed[op+'_'+metric]
                pack['reveal']=ed['reveal']
            out=dest/fn
            np.savez_compressed(out,**pack)
            info['views'].append(dict(i=i,k=k,file=fn,sha=sha(out),fit=train,edit=key in trials,anchor=key in extra,
                body=int(body.sum()),unknown=int(pack['unknown'].sum()),trusted=int(trusted.sum()),beam=int(beam.sum())))
        blob(dest/'meta.json',info)
        total[name]=info
        print(name,len(keep),len(fit),len(testkeys),int(clipped.sum()),len(x),flush=True)
    blob(X/'fixed.json',dict(actors=total,source=sha(H/'prepare.py'),design=sha(H/'plan.json'),edit=sha(base/'manifest.json'),
        selection=sha(I/'seeds/selection.json'),inputs=sha(N/'cover/manifest.json'),masks=ev['masks']))
if __name__=='__main__':make()
