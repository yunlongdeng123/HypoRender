"""Deterministic 199-scan seeding on the measured, label-confirmed visible returns."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seed_common import *
sys.path.insert(0,str(HERE.parent/'s1_blackcar_20261230'))
import continuity as cc
import cv2
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)
MANIFEST=BASE/'masks/manifest.json'
VIEWS={(v['raw'],v['camera']):v for v in read(MV/'views.json')}
CAL=read(MV/'calibration.json')
FRAMES=read(MV/'frames.json')
PROOF=read(S/'sources.json')
check(PROOF['source']==digest(HERE/'seed_prepare.py') and PROOF['common']==digest(HERE/'seed_common.py')
      and PROOF['laser']==digest(FOCUS/'index.json'),'stale preparation')
def bind():
    ms=read(MANIFEST)
    rows=ms['rows']
    check(len(rows)==597 and len({(row['raw'],row['index']) for row in rows})==597,'mask coverage')
    for row in rows:
        i,k=row['raw'],row['index']
        check(i in RAW and k in range(3) and row['camera']==cc.CAMS[k] and row['file']==mask(i,k).name,'mask key',i,k)
        pin(mask(i,k),row['sha256'])
    return digest(MANIFEST)
def static_eligible(xyz,i,blocked,masks):
    """Use a conservative three-camera veto even when a static point may be occluded."""
    eligible=np.ones(len(xyz),bool)
    eligible[blocked]=False
    E=np.array(FRAMES[i]['T_world_from_ego'])
    for k,cam in enumerate(cc.CAMS):
        m=masks[k]
        check(m['static_ok'].shape==(320,480) and m['static_ok'].dtype==bool and
              not (m['static_ok']&(m['train']!=0)).any(),'static eligibility',i,k)
        v=VIEWS[i,cam]
        A=np.asarray(v['T_world_from_camera']);K=np.asarray(v['K'])
        q=xyz@(E[:3,:3].T@A[:3,:3])+(E[:3,3]-A[:3,3])@A[:3,:3]
        z=q[:,2]
        idx=np.flatnonzero(eligible&(z>.5)&(z<80)&(abs(q[:,0])<.57*z)&(abs(q[:,1])<.4*z))
        p=q[idx]@K.T
        uv=p[:,:2]/p[:,2:]
        if not k:uv=cc.native_front(uv,K,np.array(CAL[cam]['source_distortion']))
        x,y,ok=cc.xy_indices(uv)
        eligible[idx[ok]]&=m['static_ok'][y[ok],x[ok]]
    return eligible
def dynamic_eligible(i,d,masks):
    """Persistent conflicts veto, unassigned or ignored labels do not imply another identity."""
    who=d['owner']; idx=d['front']
    val=masks[0]['train'][d['y'],d['x']]
    wrong=np.zeros(int(d['count']),bool)
    support=np.zeros(int(d['count']),np.uint8)
    by_cam=[]
    for k in range(3):
        src=FOCUS/f'{i:03}_{k}.npz'
        z=arrays(pin(src,laser['files'][src.name]))
        for view,key in (('ev_','physical'),('tr_','train')):
            rep=z[view+'track'];hits=z[view+'id']
            labels=masks[k][key][z[view+'y'],z[view+'x']]
            bad=(labels>0)&(labels!=255)&(labels!=rep)
            wrong[hits[bad]]=True
            same=(labels==rep)&np.isin(rep,act)
            if key=='train':
                support[hits[same]]|=np.uint8(1<<k)
                by_cam.append((hits[same],rep[same]))
    keep=(val==who)&~wrong[idx]
    extra=[]
    added=np.zeros(len(wrong),bool)
    added[idx]=True
    for k,(ids,owners) in enumerate(by_cam[1:],1):
        ok=~wrong[ids]&~added[ids]
        extra.append(np.column_stack((ids[ok],owners[ok],np.full(n(ok),k,dtype='i4'))))
        added[ids[ok]]=True
    visible=np.column_stack((idx[keep],who[keep],np.zeros(n(keep),dtype='i4')))
    return visible,np.concatenate(extra),dict(candidates=len(idx),matched=n(keep),conflict=n((val==who)&wrong[idx]),
           foreign=n((val!=who)&(val!=0)&(val!=255)),background=n(val==0),ignored=n(val==255))
def apportion(counts,budget,minimum):
    """Integer cumulative allocation. Every stratum gets its minimum and no more than its capacity."""
    c=np.array(counts,dtype='i8');m=np.array(minimum,dtype='i8')
    check(np.all(c>=m) and budget>=m.sum() and budget<=c.sum(),'quota infeasible',budget,m.sum(),c.sum())
    left=int(budget-m.sum());room=c-m
    if left==0:return m
    cum=(left*room.cumsum()+room.sum()//2)//room.sum()
    out=m+np.diff(np.r_[0,cum])
    check((out<=c).all() and out.sum()==budget,'integer allocation')
    return out
def balanced(groups,tot):
    """Distribute proportionately across acquisition times with at least one return per supported time."""
    counts=np.array([len(row) for row in groups],dtype='i8')
    return apportion(counts,tot,np.minimum(1,counts))
def choose_dynamic(front,sides):
    old={a:len(load(pin(DATA/paths(a).name,source['ply'][paths(a).name]['new']))[1]) for a in act}
    check(sum(old.values())==DYNAMIC,'old budget')
    primary=np.bincount(np.concatenate(front)[:,1],minlength=256)
    side=np.bincount(np.concatenate(sides)[:,1],minlength=256)
    # Use side-view evidence only where measured front support would otherwise
    # fall below that actor's original budget. No duplicate or synthetic seeds.
    fills={a:min(int(side[a]),max(0,old[a]-int(primary[a]))) for a in act}
    counts=[int(primary[a])+fills[a] for a in act]
    base=[min(k,old[a]) for a,k in zip(act,counts)]
    target=apportion(counts,DYNAMIC,base)
    out=defaultdict(list);actors={}
    for a,t in zip(act,target):
        aa=[x[x[:,1]==a] for x in front];bb=[x[x[:,1]==a] for x in sides]
        add=fills[a]
        q=balanced(aa,int(t)-add)
        avail=np.array(list(map(len,bb)))
        s=apportion(avail,add,np.minimum(avail,1) if add>=n(avail) else np.zeros_like(avail))
        for i in RAW:
            rng=np.random.default_rng([SEED,i,a])
            for data,num in ((aa[i],q[i]),(bb[i],s[i])):
                if num:out[i].append(data[rng.choice(len(data),size=num,replace=False)])
        actors[a]=dict(actor=f'a{a-1}',track=roster[a],old=old[a],front_candidates=int(primary[a]),
            side_candidates=int(side[a]),side_added=add,total=int(t),raws=n(q+s),added_raws=n((q+s)[4::5]))
        check(t>=4,'insufficient distinct actor returns',a,t)
    return [np.concatenate(out[i]) for i in RAW],actors
def write_ply(rows):
    # pcd_rows.npz uses the exact concatenation order of static followed by sorted actor files.
    d=np.concatenate(rows)
    order=np.lexsort((d['beam'],d['raw'],d['owner']));d=d[order]
    check(len(d)==STATIC+DYNAMIC,'budget')
    outputs={}
    for a in [0]+act:
        keep=d['owner']==a
        body=np.zeros(n(keep),DT)
        body['xyz']=d['world'][keep]
        body['time']=d['raw'][keep]*.02-1.98
        body['normal']=body['time'][:,None]
        f=paths(a);tmp=safe(f.with_suffix('.part'))
        with tmp.open('wb') as w:
            w.write(header(len(body)));body.tofile(w)
        tmp.replace(safe(f))
        points,raw=load(f)
        check(np.array_equal(points,body['xyz']) and np.array_equal(raw,d['raw'][keep]),'serialized rows',a)
        outputs[f.name]=digest(f)
    store(S/'pcd_rows.npz',**{k:d[k] for k in ('raw','owner','beam','camera')})
    return outputs
def main():
    space('selection')
    m=bind()
    totals=Counter();free=[];front=[];sides=[]
    for i in RAW:
        masks=[labels(i,k) for k in range(3)]
        p=candidate(i)
        d=arrays(pin(p,PROOF['files'][p.name]))
        xyz,ego=scan(i)
        check(len(xyz)==int(d['count']),'scan count')
        a,b,stats=dynamic_eligible(i,d,masks)
        ok=static_eligible(xyz,i,d['blocked'],masks)
        free.append(np.packbits(ok))
        front.append(a);sides.append(b)
        totals.update(stats)
        totals.update(static_candidates=n(ok),camera_static_veto=len(xyz)-n(ok)-len(d['blocked']))
        if i%60==0:space(i)
    dyn,actors=choose_dynamic(front,sides)
    print('selected',actors,flush=True)
    # Uniform static quota across the entire set of scans, independent of camera or motion density.
    quota=apportion(np.full(199,STATIC),STATIC,np.zeros(199,dtype='i8'))
    check(quota.max()-quota.min()<=1,'unbalanced static allocation')
    rows=[]
    for i in RAW:
        pts,ego=scan(i)
        static=np.random.default_rng([SEED,i,0]).choice(np.flatnonzero(np.unpackbits(free[i])),size=quota[i],replace=False)
        data=np.zeros(len(static)+len(dyn[i]),dtype=[('world','<f4',3),('raw','<i2'),('owner','u1'),('beam','<i4'),('camera','i1')])
        data['raw']=i
        data['beam'][:len(static)]=static
        data['camera'][:len(static)]=-1
        for col,key in enumerate(('beam','owner','camera')):data[key][len(static):]=dyn[i][:,col]
        check(len(np.unique(data['beam']))==len(data),'duplicate return',i)
        data['world']=world(pts[data['beam']],ego)
        rows.append(data)
    check(bind()==m,'mask changed')
    paths_sha=write_ply(rows)
    record=dict(schema='scene065.seed.selection.v1',source=digest(__file__),manifest=m,
        preparation=digest(S/'sources.json'),pcd_rows=digest(S/'pcd_rows.npz'),files=paths_sha,
        actors=actors,total_static=STATIC,total_dynamic=DYNAMIC,projection=totals,
        static_each=[int(quota.min()),int(quota.max())],seed=SEED,
        scope='All 199 acquisition times. Existing S1 corrections including 39 interpolated corrections, applied once.',
        selection='Unique 3D track above 20 cm contact band, 5 cm separation, depth-tested native exposure plus same-owner train label. Side fills only below prior per-actor count. Static sources vetoed in any 5 cm padded object box or projected non-static training pixel.')
    save(S/'selection.json',record)
    print(totals);space('selected')
if __name__=='__main__':main()

