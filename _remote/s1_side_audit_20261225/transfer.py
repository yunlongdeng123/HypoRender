"""Measure links between observation accuracy, training targets and held-out predicted RGB."""
from sampling import *
import grid
front=W/'s1_camera_steps_20261223/readout'
Z=read(HERE/'records/sampling.json')['data']
FOV=W/'s1_ablate_20261223/fov'
def depth_probe(f,raw,xyz,cp,owner,vel,t,c):
    v=g.V[raw,g.CAM[c.name]]
    a,_,car,_=masks(v)
    dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
    j,x,y,z,_=pre_mask(raw,f,c,xyz,cp,t,vel)
    label=owner[j]
    matched=(a[y,x]==label)&(label>0)
    pix=y*480+x
    # Beam-level counts above. Below: one nearest visible return per sensor pixel.
    k=np.lexsort((z,pix))
    jj=k[np.r_[True,np.diff(pix[k])!=0]]
    m0=jj[matched[jj]]
    hits=dep[y[m0],x[m0]]; ranges=z[m0]; ids=label[m0]
    pad=cv2.erode(a.astype('B'),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    hi=cv2.dilate(a.astype('B'),np.ones((3,3),np.uint8))
    stable=(pad[y[m0],x[m0]]==ids)&(hi[y[m0],x[m0]]==ids)
    safe=stable&((hits==0)|(hits>ranges+.3+.02*ranges))
    out={}
    for n in [0,8,20]:
        region=car if n==0 else (a==n)
        f0=(ids>0) if n==0 else (ids==n)
        valid=f0&(hits>0)
        delta=hits[valid]-ranges[valid]
        count=[int(z) for z in [region.sum(),((dep>0)&region).sum(),(matched&((label==n) if n else True)).sum(),f0.sum(),
            valid.sum(),(delta>1.).sum(),(delta< -1.).sum(),(f0&stable).sum(),(f0&safe&(hits==0)).sum()]]
        out[g.aliases.get(n,'vehicle')]=dict(count=count,existing_dz=delta)
    return out
def front_probe(raw,f,xyz,cp,owner):
    k,V=op.archived(raw,f,hashlib.sha256())
    c=next(c for c in f.context.camera_calibrations if c.name==1)
    im=next(i for i in f.images if i.name==1)
    cal=op.calibration(c,im,480,320)
    scale=np.linalg.norm(np.loadtxt(op.B/'inputs/transform_matrix.txt')[:3,0])
    with np.load(op.B/f'cache/camera_{raw:03d}.npz') as q:
        depth=q['depth'][0].astype('d')/scale
    xy,ok=grid.build(k,depth,*grid.column_transforms('readout',cal,V))
    i,s=np.nonzero(cp[:,:,0]==1)
    obs=cp[i,s,1:].astype('d')
    uv=(obs+.5)/4-.5
    p=xyz[i]@V[:3,:3].T+V[:3,3]
    center=op.project(p,k)-.5
    ref=cv2.undistortPoints(obs[:,None],cal['native'],cal['dist'],P=k)[:,0]
    v=g.V[raw,g.CAM[1]]
    _,sta,_,_=masks(v)
    use=(p[:,2]>1)&(p[:,2]<80)&(uv>=0).all(1)&(uv<=[479,319]).all(1)&(ref>=1).all(1)&(ref<[479,319]).all(1)&(owner[i]==0)
    j=np.flatnonzero(use)
    x,y=np.rint(ref[j]).astype(int).T
    j=j[sta[y,x]]
    x,y=np.rint(uv[j]).astype(int).T
    before=center[j]-uv[j]
    err=np.stack([op.norm(d) for d in (before,before-xy[y,x]+grid.sensor[y,x])],1)
    name=f'{raw:03d}_CAM_FRONT.png'
    images=[rgb(v),cv2.imread(str(PAIRED.parent/'archive5'/name)),cv2.imread(str(front/'job/holdout/pred'/name))]
    pred=next(a for a in book if a['raw']==raw and a['camera']==g.CAM[1])
    assert pred['sha256']==sha(Path(pred['path'])) and Path(pred['path'])==front/'job/holdout/pred'/name
    colors=[cv2.remap(a,ref[j,None].astype('f'),None,cv2.INTER_LINEAR)[:,0].astype(float) for a in images]
    mae=np.stack([np.abs(q-colors[0]).mean(1) for q in colors[1:]],1)
    return np.column_stack((err,mae))
book=read(front/'score_pred/native.json')
def main():
    archive=read(g.S/'data/views.json')
    assert all(g.V[v['raw'],v['camera']]['T_source_world_from_camera']==v['T_world_from_camera'] for v in archive)
    src=g.S/'code/prepare_lidar.py'
    assert 'keep&=~inside' in src.read_text() and 'nearest static return' in read(g.S/'data/lidar_fast/receipt.json')['depth']
    for row in book:
        p=PAIRED.parent/'archive5'/Path(row['path']).name
        gt=g.V[row['raw'],row['camera']]
        assert abs(psnr(png(p),png(gt['image']),g.support(gt,'valid')>0)-row['valid_psnr'][0])<1.e-8
    dep={2:[],3:[]}
    tests=[]
    for raw,f in op.records(*op.SOURCES['065']):
        xyz,cp,beams,t=g.returns(f,raw==0)
        owner,vel=g.moving(f,xyz)
        if raw%5==4:
            tests.append((raw,front_probe(raw,f,xyz,cp,owner)))
        else:
            for c in f.context.camera_calibrations:
                if c.name in dep:dep[c.name].append(depth_probe(f,raw,xyz,cp,owner,vel,t,c))
        if raw%50==0:print(raw,flush=True)
    out={}
    for key,seq in dep.items():
        assert len(seq)==160
        cam=g.CAM[key]
        res={}
        for target in seq[0]:
            cnt=np.sum([a[target]['count'] for a in seq],axis=0).tolist()
            assert cnt[2]==Z[cam]['unfiltered'][target][1]
            delta=np.concatenate([a[target]['existing_dz'] for a in seq])
            res[target]=dict(count=cnt,median_dz_m=float(np.median(delta)) if len(delta) else None,abs_p95_m=float(np.percentile(abs(delta),95)) if len(delta) else None)
        out[cam]=res
    assert len(tests)==39
    cohorts={}
    for mode in ('all','improved_ge1','similar_lt1','worse_ge1'):
        rows=[]
        for raw,d in tests:
            gain=d[:,0]-d[:,1]
            sel={'all':gain==gain,'improved_ge1':gain>=1,'similar_lt1':abs(gain)<1,'worse_ge1':gain<=-1}[mode]
            if sel.sum()<30:continue
            v=d[sel].mean(0)
            rows.append(dict(raw=raw,n=int(sel.sum()),metrics=v.tolist(),delta=float(v[-1]-v[-2])))
        if rows:
            dv=np.array([r['delta'] for r in rows])
            cohorts[mode]=dict(n=len(rows),points=sum(r['n'] for r in rows),frames=[r['raw'] for r in rows],mean=np.mean([r['metrics'] for r in rows],0).tolist(),
                delta=float(dv.mean()),ci=m.interval(rows,dv),lower=int((dv<0).sum()))
    result=dict(source=sha(Path(__file__)),depth_source=sha(src),source_pose_exact=597,
        depth_protocol='Train 160 per side. Motion-adjusted visible TOP CP before labels. Counts: vehicle mask pixels, with existing positive depth, matched beams, nearest matched pixels, old and matched, old >1m behind, old >1m closer, same label 3x3 core, core and old empty. dz=old minus observed. Candidate counts in sensor coordinates only.',
        transfer_protocol='Held front only. Replay the readout inverse grid on held raw to assign CP improvement, not used by training. Unowned returns at 1..80 m with background labels at physical CP, no visibility veto. >=30 returns per frame. Unweighted frame means of [old CP px, corrected CP px on distorted sensor, old and readout trained RGB MAE at undistorted physical CP]. Differences readout minus legacy, paired 10-raw blocks. Descriptive, not a causal mediation estimate.',
        train_depth=out,held_front=cohorts)
    save(HERE/'records/transfer.json',result)
    print(out,cohorts)
if __name__=='__main__':main()
