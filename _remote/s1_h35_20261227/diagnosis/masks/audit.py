"""Per-camera pixel, ray and analytically conditioned loss probes. CPU only."""
from pathways import *
sys.path.insert(0,str(D/'code'))
road=module(D/'code/road_masks.py')
from collections import defaultdict
def counts(**kwargs):
    return {k:int(np.sum(v)) for k,v in kwargs.items()}

def reference_front(i,pts,ids):
    # Semantic reference on the rectified camera, not training input. Sample the same
    # physical 3D return after motion correction, but keep all gradient probes at the
    # ORIGINAL training cell. Require an eroded same-owner box + vehicle prediction.
    r=rows[i,'F']
    for k in ('instance','semantic','valid'):
        assert sha(Path(r[k]))==r['input_sha256'][k]
    with Image.open(r['valid']) as im:valid=np.asarray(im)>0
    with Image.open(r['instance']) as im:source=np.asarray(im)
    sem=np.load(r['semantic'])
    lab=np.where(valid&np.isin(sem,(13,14,15,16,17,18)),source,0)
    co=pts[1][ids].copy();own=pts[3][ids]
    for a in np.unique(own):
        if a<=0:continue
        p,_=obb(i,a,'F');q,_=obb(i,a,'R')
        f=rows[i,'F']['exposure_offset_ms']/rows[i,'R']['exposure_offset_ms']
        rot=Slerp([0,1],Rotation.from_matrix(np.stack([p[:3,:3],q[:3,:3]])))(np.clip(f,0,1)).as_matrix()
        co[own==a]=(co[own==a]-p[:3,3])@p[:3,:3]@rot.T+((1-f)*p[:3,3]+f*q[:3,3])
    w=np.linalg.inv(r['T_source_world_from_camera'])
    pc=co@w[:3,:3].T+w[:3,3]
    pix=pc@np.asarray(r['K']).T
    uv=np.floor(pix[:,:2]/np.maximum(1.e-5,pix[:,2:])).astype('i')
    ok=(pc[:,2]>.2)&(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320)
    xy=uv[ok]
    kernel=np.ones((5,5),'B')
    lo=cv2.erode(lab,kernel)[xy[:,1],xy[:,0]]
    hi=cv2.dilate(lab,kernel)[xy[:,1],xy[:,0]]
    ret=ok.copy()
    ret[ok]=(lo==own[ok])&(hi==own[ok])
    return ret

def slab(i,c,a,v,sel):
    # A conservative expanded (+.25 m every face) OBB. If the target is beyond its
    # far face, all fully opaque depths on that ray inside the padded box are nearer.
    if a not in anno(i)[1]:return {}
    pts=np.flatnonzero(sel&(v['dep']>0))
    if not len(pts):return {}
    m,h=obb(i,a,c);h=h+.25
    t=v['w2c']@m
    p=-t[:3,:3].T@t[:3,3]
    ray=np.stack([pts%480+.5,pts//480+.5,np.ones_like(pts)],1)@np.linalg.inv(v['k']).T@t[:3,:3]
    ray=np.where(abs(ray)<1e-9,1e-9,ray)
    t1=(-h-p)/ray;t2=(h-p)/ray
    lo=np.minimum(t1,t2).max(1);hi=np.maximum(t1,t2).min(1)
    ok=(hi>0)&(hi>lo)
    z=v['dep'].flat[pts]/scale
    return counts(slab_hit=ok,slab_far=ok&(z>hi),slab_near=ok&(z<lo),slab_inside=ok&(z>=lo)&(z<=hi))

def numerical(v,a):
    # Full-image loss from original runtime. Vary visible dynamic alpha and
    # *metric* surface depth independently, not a Gaussian-space backward pass.
    md=torch.from_numpy(v['md']).float()[None]
    valid=torch.from_numpy(v['valid']).float()[None]
    alpha=torch.full_like(md,.5,requires_grad=True)
    l=cfg['hybrid_lambda_dynamic_opacity']*hybrid.full_dynamic_opacity_mse(alpha*valid,md)
    g=torch.autograd.grad(l,alpha)[0]
    assert torch.allclose(g,(1-2*md)*valid*100/size,atol=1e-10,rtol=1e-6)
    xy=v['xy'][v['ids']==a]
    z=v['z'][v['ids']==a]
    gt=torch.from_numpy(v['dep'])[None].double()
    pred=torch.ones_like(gt)
    pred.flatten()[xy]=torch.from_numpy(z)
    pred.requires_grad_(True)
    alpha_vis=torch.ones_like(pred)
    expected=pred*scale
    dep=1/(alpha_vis/expected.clamp_min(1.e-5)+(1-alpha_vis)/900).clamp_min(1.e-5)
    gradient=torch.autograd.grad(paper.sparse_inverse_depth_loss(dep,gt),pred)[0]
    assert int(torch.count_nonzero(gradient[gt==0]))==0
    w=np.where(v['dep'].flat[xy]>0,np.sign(z*scale-v['dep'].flat[xy])*scale/(z*scale+depth_eps)**2/size,0.)
    assert np.allclose(w,gradient.numpy().ravel()[xy],rtol=1e-9,atol=1e-15)
    return dict(alpha_at_0p5_gain=float(g.min()),alpha_at_0p5_suppress=float(g.max()),zero_depth_nonzero_grad=0,
                sparse_max_error=float(np.max(np.abs(w-gradient.numpy().ravel()[xy]),initial=0.)))

def extract(i,c,v,a,reference,add,st):
    lab=v['labels']==a
    core=v['cores']==a
    dep=v['dep']
    sel=v['ids']==a
    pix=v['xy'][sel];z=v['z'][sel]
    label=v['labels'].flat[pix]
    md=v['md'].flat[pix]
    val=v['valid'].flat[pix]
    source=v['source'].flat[pix]
    semveh=v['semveh'].flat[pix]
    gt=dep.flat[pix]/scale;pos=gt>0
    delta=gt-z
    ref=reference[sel]
    corepix=core.flat[pix]
    h=v['sub'].flat[pix]
    trusted=(label==a)&pos
    bg=label==0
    far=pos&(delta>.30)
    near=pos&(delta<-.30)
    d=counts(instance=v['source']==a,gt=lab,identity=core,gt_md=lab&v['md'],gt_target=lab&(dep>0),gt_core_target=core&(dep>0),
             gt_sub=v['sub'][lab],gt_sub_md=v['sub'][lab&v['md']],rays=sel,rgb=val,dyn_rgb=md,id=corepix,correct=label==a,
             wrong_vehicle=md&(label!=a),suppressed=val&~md,invalid=~val,background=bg,
             bad_instance=source!=a,sem_cut=(source==a)&~semveh,missing_lens=(source==a)&semveh&~val,
             high_dyn=h[md],high_rgb=h[val],road=add.flat[pix],
             depth=pos,depth_30=pos&(abs(delta)<=.30),depth_10=pos&(abs(delta)<=.10),depth_far=far,depth_near=near,
             depth_same=trusted,depth_same_30=trusted&(abs(delta)<=.30),depth_far_gt=far&(label==a),depth_near_gt=near&(label==a),
             ref=ref,ref_correct=ref&(label==a),ref_suppressed=ref&val&~md,ref_core=ref&corepix,ref_depth=ref&pos,ref_bad_depth=ref&(far|near),ref_far=ref&far,
             ref_wrong=ref&md&(label!=a),ref_invalid=ref&~val,ref_road=ref&add.flat[pix],ref_ct=ref&corepix&pos)
    d.update(slab(i,c,a,v,lab))
    d['ncore_actors']=v['ncore']
    # Per metre derivative of full-grid L1 inverse depth. Stable sign only for abs gap>.30m.
    magnitude=scale/(z*scale+depth_eps)**2/size
    for tag,p in [('far',far),('near',near),('match',pos&~(far|near))]:
        d[tag+'_grad_before_weight']=float(magnitude[p].sum())
    d['id_grad_before_weight']=float(corepix.sum()/max(int(core.sum()),1)/max(v['ncore'],1)/.501)
    d['bad_depth_far_excess_m']=float(delta[far].sum())
    d['ref_owner_sum']=float(v['owner'].flat[pix][ref].sum())
    d['ref_geom_sum']=float(v['geometry'].flat[pix][ref].sum())
    return dict(raw=i,camera=c,actor=names[a],stats=d)
def sample(i,cache,hist,verify):
    pts=readframe(i)
    stats=[]
    for c in 'FR':
        v=loadview(i,c,cache,pts)
        ids=v['ids'];nz=ids>0
        ref=np.zeros_like(ids,bool)
        add=np.zeros(shape,bool)
        if c=='F':
            ref[nz]=reference_front(i,pts,v['source_idx'][nz])
        else:
            ref[nz]=v['cores'].flat[v['xy'][nz]]==ids[nz]
            add=road.fetch(i,CAM[c])[0].numpy()
            assert not np.any(v['valid']&add)
        if i in (40,45,53,75,80,85):
            verify[f'{i}{c}']=numerical(v,18 if i<60 else 4)
        for a in set(np.unique(ids[nz])).union(np.unique(v['labels'])):
            if int(a) in actors:
                stats.append(extract(i,c,v,int(a),ref,add,hist[i,c]))
    return stats

