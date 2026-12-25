"""FOV diagnostic: do the same held-out 3D road sites have supervision anywhere else?"""
from panel import *
def diagnostic_roads():
    todo={(i,3) for i in HELD if i>=100}
    lookup={}
    for i,f in op.records(*op.SOURCES['065']):
        if i not in {t[0] for t in todo}:continue
        xyz,cp,beams,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            if (i,c.name) not in todo:continue
            v=g.V[i,g.CAM[c.name]]
            a,sta,car,s=masks(v)
            o=g.support(v,'instance')
            dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
            u,x,y,z,_=pre_mask(i,f,c,xyz,cp,t,vel)
            dyn=owner[u]!=0
            positive=(dep>.5)&(dep<80)&(s==0)
            bg=(s==0)&(g.support(v,'valid')>0)
            k5=np.ones((5,5),'B')
            inner=cv2.erode(bg.astype('B'),np.ones((11,11),'B'),borderValue=0,borderType=0)>0
            start=inner&np.isin(o,actors)&(cv2.dilate(positive.astype('B'),k5)>0)
            vehicle=np.zeros_like(a,'B'); vehicle[y[dyn],x[dyn]]=1
            mask=start&(cv2.dilate(vehicle,k5)==0)
            assert not mask[y[dyn],x[dyn]].any() and not (mask&(car|(a!=255))).any()
            lookup[i,c.name]=mask
    assert set(lookup)==todo
    return lookup

def targets():
    # Only sites with depth at the center. No fitting or color-based selection.
    roads=diagnostic_roads()
    groups=[]
    assert sum(int(q.sum()) for q in roads.values())==read(HERE/'records/road.json')['groups']['right_held_late']['selected']
    index={(r['raw'],r['camera']):r for r in read(D/'native.json')}
    for (i,key),mask in sorted(roads.items()):
        c=g.CAM[key]
        v=g.V[i,c]
        T=np.array(v['T_source_world_from_camera'])
        K=np.asarray(v['K'])
        dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
        y,x=np.where(mask&(dep>.5)&(dep<80))
        z=dep[y,x]
        xyz=np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(K).T*z[:,None]
        world=xyz@T[:3,:3].T+T[:3,3]
        assert np.max(abs((world-T[:3,3])@T[:3,:3]-xyz))<1.e-7
        a=index[i,c]
        assert sha(a['path'])==a['sha256']
        gt=rgb(v)[y,x,::-1]
        fov=png(a['path'])[y,x]
        groups.append(np.column_stack([np.repeat(i,len(x)),world,gt,fov]))
    return np.concatenate(groups)
def views(i,road,M,scale):
    assert i%5!=4
    with np.load(op.B/f'cache/camera_{i:03}.npz') as z:
        tf=z['w2c']@M
        tf[:3]/=scale
        allow=(z['labels']==0)&~z['sky']
        yield 1,tf,z['k'],z['depth'][0]/scale,allow,np.zeros_like(allow),z['gt'].transpose(1,2,0)*255.
    for key in (2,3):
        name=g.CAM[key];v=g.V[i,name]
        k=f'{i:03d}_{name}.npy'
        path=Path(road['folder'])/k
        assert sha(path)==road['masks'][k]
        extra=np.unpackbits(np.load(path)).reshape(320,480).astype(bool)
        lab,sta,car,s=masks(v)
        assert not (extra&(lab!=255)).any()
        yield key,np.linalg.inv(v['T_source_world_from_camera']),np.asarray(v['K']),np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth'],sta,extra,rgb(v)[:,:,::-1]
def main():
    road=read(HERE/'records/road.json')
    data=targets()
    t=data[:,0].astype(int);w=data[:,1:4]
    n=len(t);print('sites',n,flush=True)
    target_center=np.array([g.V[int(i),g.CAM[3]]['T_source_world_from_camera'] for i in range(199)])[:,:3,3]
    near=np.zeros((n,3),int); old_color=np.zeros((n,3,3)); nearest=np.full(n,1.e5)
    aligned_old=np.zeros((n,3)); aligned_count=np.zeros(n,int)
    hits=np.zeros((n,3),int); potential=hits.copy();added=hits.copy()
    sums=np.zeros((n,3));timecount=np.zeros(n,int)
    sums_control=np.zeros((n,3));base_control=sums_control.copy();control=np.zeros(n,int)
    M=np.loadtxt(op.B/'inputs/transform_matrix.txt');scale=np.linalg.norm(M[:3,0])
    for i in range(199):
        if i%5==4:continue
        for key,tf,K,dep,valid,extra,image in views(i,road,M,scale):
            q=w@tf[:3,:3].T+tf[:3,3]
            z=q[:,2]
            uv=(q@K.T)[:,:2]/np.maximum(z[:,None],.1)
            x,y=np.floor(uv).astype(int).T
            inside=(z>.5)&(z<80)&(x>=0)&(x<480)&(y>=0)&(y<320)
            j=np.flatnonzero(inside); x=x[j];y=y[j]
            residual=np.abs(z[j]-dep[y,x])
            match=(dep[y,x]>0)&(residual<.15+.025*z[j])
            keep=valid[y,x]
            potential[j,key-1]+=keep
            hits[j,key-1]+=(match&keep)
            center=np.linalg.inv(tf)[:3,3]
            distance=np.linalg.norm(center-target_center[t[j]],axis=1)
            seen=match&keep
            jj=j[seen]
            nearest[jj]=np.minimum(nearest[jj],distance[seen])
            near[j,key-1]+=(seen&(distance<2.))
            old_color[jj,key-1]+=image[y[seen],x[seen]]
            aligned_old[jj]+=image[y[seen],x[seen]]
            aligned_count[jj]+=1
            new=match&extra[y,x]
            added[j,key-1]+=new
            if key!=3:continue
            # Exclude the closest second. All predictions come from TRAIN colors.
            use=new&(np.abs(t[j]-i)>10)
            a=j[use];xx=x[use];yy=y[use]
            sums[a]+=image[yy,xx];timecount[a]+=1
            # Same source frame and candidate mask, shift vertically by eight pixels.
            offset=np.where(yy>=8,yy-8,yy+8)
            b=extra[offset,xx]
            control[a[b]]+=1
            sums_control[a[b]]+=image[offset[b],xx[b]]
            base_control[a[b]]+=image[yy[b],xx[b]]
    gt=data[:,4:7];pred=data[:,7:10]
    base=hits.sum(1);expand=added.sum(1)
    old0=base==0
    err=np.abs(pred-gt).mean(1)
    def compare(pool,arrays):
        rows=[];ms=[]
        for raw in sorted(set(t)):
            mask=pool&(t==raw)
            if mask.sum()<30:continue
            rows.append(dict(raw=int(raw),n=int(mask.sum())))
            ms.append([float(abs(rgb[mask]-gt[mask]).mean()) for rgb in arrays])
        if not rows:return dict(n=0)
        x=np.array(ms)
        return dict(n=len(rows),sites=sum(r['n'] for r in rows),mae=x.mean(0).tolist(),better=int((x[:,1]<x[:,0]).sum()),
            ci=m.interval(rows,x[:,1]-x[:,0]))
    back=sums/timecount.clip(min=1)[:,None]
    aligned=base_control/control.clip(min=1)[:,None]
    displaced=sums_control/control.clip(min=1)[:,None]
    groups={}
    for name,sel in [('all',t>0),('unconfirmed',old0),('no_mask_projection',potential.sum(1)==0),('confirmed',~old0),('at_least3',base>=3)]:
        if not sel.any():continue
        groups[name]=dict(n=int(sel.sum()),fov_mae_pooled=float(err[sel].mean()),fov_abs_error_fraction=float(err[sel].sum()/err.sum()),
            matched_by_cam=(hits[sel]>0).sum(0).tolist(),new_three=int((sel&(expand>=3)).sum()),
            distant=compare(sel&(timecount>=3),[pred,back]),
            shift_control=compare(sel&(control>=3),[displaced,aligned,pred]))
    assert np.array_equal(aligned_count,hits.sum(1))
    assert np.all(hits[:,1]==0)
    grouped={}
    scenarios={'front_only':(hits[:,0]>0)&(hits[:,2]==0),'right_only':(hits[:,0]==0)&(hits[:,2]>0),'both':(hits[:,0]>0)&(hits[:,2]>0),
               'no_confirmed':old0,'near':nearest<2,'only_far':(nearest>=2)&~old0}
    for tag,mask in scenarios.items():
        if not mask.any():continue
        sel=mask&(timecount>=3)&~old0
        grouped[tag]=dict(n=int(mask.sum()),near_sites=int((mask&(nearest<2)).sum()),median_nearest_m=float(np.median(nearest[mask])) if tag!='no_confirmed' else None,
            support_median=float(np.median(base[mask])),fov_mae=float(err[mask].mean()),error_fraction=float(err[mask].sum()/err.sum()),
            compare=compare(sel,[pred,aligned_old/aligned_count.clip(min=1)[:,None],back]))
    assert sum(grouped[tag]['n'] for tag in ['front_only','right_only','both','no_confirmed'])==n
    result=dict(strata=grouped,comparison_columns=['FOV','old allowed depth-verified training color average','newly eligible distant-in-time color average'],
        strata_note='near=at least one prior mask+depth match within 2 m of the held camera center, far=all prior matches farther. Source poses from exposure for sides, cached original frame for front. Mixed strata do not define randomized treatments. RGB averages are training-only. Front input has historical distortion. Better and CI compare second column to first.',
        source=sha(Path(__file__)),model='S1 FOV 5K',held=19,views_probed=480,groups=groups,
        protocol='Right raw104..194 at 480x320, candidate road pixels with positive central cached depth. Each point is a held site, repeated world surfaces may recur. Invert quantized pixel center, project into all 480 legacy training cameras. Potential = any old non-sky static RGB mask, independent of occlusion. Confirmed = additionally same-pixel static depth within .15+.025z m. Counts are not actual raster gradients. Camera order F,L,R.',
        comparator='Distant MAE: FOV vs average of >=3 training-only right observations on newly eligible matching road rays, excluding |delta raw|<=10. Shift control: average displaced by 8 pixels upward vs matched locations vs FOV on identical source-frame sets with both sites eligible. Equal held frame weights, 30+ points/frame. Diagnostic uses held depth and labels only for lookup. No new prediction images, fitting, or inference.')
    save(HERE/'records/history.json',result)
    print(grouped)
if __name__=='__main__':main()
