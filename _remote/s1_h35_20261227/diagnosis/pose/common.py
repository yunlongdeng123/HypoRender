"""Matched sparse rigid actor projections in an identical CPU rasterizer.
All models and measurements stay read-only. Changes are diagnostic in-memory only."""
from sparse import *
from replay import splats
from scipy.special import expit
from scipy.spatial.transform import Rotation
import gc
O=W/'scene065_consistency_20261221/omni'
SR=O/'runtime/vendor/drivestudio'
P=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065'
A=W/'s1_registration_20261227/omni'
keys=['Z_stock','Z_raw_label','Omni_learned','Omni_raw_label','Z_raw_learned']
def camera_rot(vec):
    u=vec[:3];v=vec[3:]
    u=u/np.linalg.norm(u)
    v=v-u*(u@v);v=v/np.linalg.norm(v)
    return np.stack([u,v,np.cross(u,v)],0)
def omni():
    complete=read(A/'complete.json');source=complete['sources']
    plan=read(O/'plan.json')
    assert sha(O/'plan.json')==source['plan'] and sha(SR/'models/trainers/base.py')==source['base']
    assert complete['trained_on_all_597'] and complete['novel_view'] and plan['omni_split']==[597,0]
    cp=A/'cache/full_040000.pt';assert sha(cp)==complete['checkpoint']
    obj=torch.load(str(cp),map_location='cpu',mmap=True,weights_only=False)
    assert obj['model']['step']==40000 and obj['config']['data']['pixel_source']['test_image_stride']==0
    models=obj['model']['models'];nodes=models['RigidNodes']
    ref=read(P/'instances/instances_info.json')
    tags=read(W/'scene065_edit_20261213/metric/candidates.json')['aliases']
    actors={};origin=np.asarray(plan['source_to_omni'])
    for name in ['a3','a17']:
        k,=[k for k,v in ref.items() if v['id']==tags[name]]
        r=ref[k]['frame_annotations']
        idx=np.asarray(r['frame_idx'])
        pose=origin@np.asarray(r['obj_to_world'])
        assert np.array_equal(idx,np.arange(199))
        # Match by activity, native median dimensions and trajectory, not by an assumed rigid node ID.
        delta=np.median(np.linalg.norm(nodes['instances_trans'].numpy()-pose[:,None,:3,3],axis=-1),axis=0)
        j=int(np.argmin(delta))
        assert delta[j]<.25 and np.sort(delta)[1]>2.
        assert np.max(abs(nodes['instances_size'][j].numpy()-np.mean(r['box_size'],0)))<1.e-4
        select=nodes['points_ids'].numpy().ravel()==j
        xyz=nodes['_means'].numpy()[select].copy()
        s=np.exp(nodes['_scales'].numpy()[select]);q=nodes['_quats'].numpy()[select].copy()
        o=expit(nodes['_opacities'].numpy()[select].ravel())
        p=nodes['instances_trans'][:,j].numpy().copy()
        rot=Rotation.from_quat(nodes['instances_quats'][:,j].numpy()[:,[1,2,3,0]])
        actors[name]=dict(id=j,label=pose,p=p,rot=rot,active=nodes['instances_fv'][:,j].numpy().copy(),
            x=xyz,sd=s,q=q,op=o,size=s.max(1))
    cameras={(v['raw'],v['camera']):v for v in plan['rows']}
    cam_corr=models['CamPose']['embeds.weight'].numpy().copy()
    cam_corr[:,3:]+=models['CamPose']['identity'].numpy()
    meta=dict(checkpoint=source['checkpoint'],config_source=source['base'],split=plan['omni_split'],
        instances=sha(P/'instances/instances_info.json'),mapping={k:dict(node=a['id'],n=len(a['x'])) for k,a in actors.items()},
        train_camera=sha(SR/'datasets/waymo/waymo_sourceloader.py'),camera_module=sha(SR/'models/modules.py'),
        rigid_module=sha(SR/'models/nodes/rigid.py'),pose_optim=obj['config']['model']['RigidNodes']['optim'],
        affine_embeddings=list(models['Affine']['embedding.weight'].shape),camera_embeddings=list(cam_corr.shape))
    return actors,cameras,cam_corr,origin,meta
def project(car,rot,pos,cam,K,pix,gt):
    origin=cam[:3,3];rot_cam=cam[:3,:3]
    cr=(rot.apply(car['x'])+pos-origin)@rot_cam
    sub=dict(op=car['op'],sd=car['sd'],q=(rot*Rotation.from_quat(car['q'][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]])
    ix,ray,w,tile,depth=splats(sub,(cr,K,rot_cam),pix)
    ix,ray,w,depth=[v[tile] for v in [ix,ray,w,depth]]
    weights=np.zeros(len(w));segments=np.r_[0,np.bincount(ray,minlength=len(gt)).cumsum()]
    for lo,hi in zip(segments,segments[1:]):
        if hi==lo:continue
        t=np.cumprod(1.-w[lo:hi]);n=int((t>=1.e-4).sum())
        if n:weights[lo:lo+n]=w[lo:lo+n]*np.r_[1.,t[:n-1]]
    a=np.bincount(ray,weights,minlength=len(gt))
    z=np.bincount(ray,weights*depth,minlength=len(gt))/np.maximum(a,1.e-6)
    return a,z-gt
def test(state,rec,actors,cameras,correction,origin,trans):
    row,x,_=rec;raw=row['raw'];name=row['actor'];tag=x['tag'][0]
    o=actors[name];assert o['active'][raw]
    ref=o['label'][raw];p0=ref[:3,3];q0=Rotation.from_matrix(ref[:3,:3])
    learned_p=o['p'][raw];learned_q=o['rot'][raw]
    z=dict(state['dyn'][tag]);z['x']=z['x']/fac;index=state['ids'].index(tag)
    # Canonical axes of S1 and Omni are the same Waymo actor frame. Compare world pose in Omni coordinates.
    model_to_world=np.linalg.inv(T)
    model_to_omni=origin@model_to_world
    rotation=Rotation.from_matrix(model_to_omni[:3,:3]*fac)
    def as_omni(p,q):
        pos=model_to_omni[:3,:3]@(p-state['bank']['corr'][raw])+model_to_omni[:3,3]
        return pos,rotation*q
    z0p,z0q=as_omni(state['bank']['base_positions'][raw,index],
        Rotation.from_quat(state['bank']['base_quaternions'][raw,index][[1,2,3,0]]))
    assert np.linalg.norm(p0-z0p)<1.e-4 and (q0.inv()*z0q).magnitude()<1.e-5,(row['name'],p0,z0p)
    detail=[];packs=[]
    fr=trans@np.loadtxt(P/'ego_pose'/f'{raw:03}.txt')
    cv=np.array([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,0.,1.]])
    for ix,j in enumerate([1,3]):
        camera=b.CAM[j-1];v=state['views'][raw,camera]
        packet=cameras[raw,camera];cam=np.asarray(packet['T_omnire_from_camera'])
        K=np.diag([2.,2.,1.])@packet['K']
        assert packet['K']==v['K'] and packet['image_index']==3*raw+j-1
        zs=np.asarray(v['T_source_world_from_camera'])
        zs[2,3]-=OBS['units'][row['name']]['matched_shift_m']
        assert np.max(abs(origin@zs-cam))<1.e-7
        p,q,_=actor_pose(state,v)
        zp,zq=as_omni(p[index],q[index])
        p,q,_=actor_pose(state,dict(v,model_timestamp=(raw-99)*.02))
        zrp,zrq=as_omni(p[index],q[index])
        pix=np.floor(x['uv'][:,ix]+.5).astype(int);gt=x['gt'][:,ix]
        allparams=[(z,zq,zp),(z,q0,p0),(o,learned_q,learned_p),(o,q0,p0),(z,zrq,zrp)]
        ret=[project(*a,cam,K,pix,gt) for a in allparams]
        packs.append({k:np.stack(v,1) for k,v in zip(['a','err'],zip(*ret))})
        tr=correction[3*raw+j-1]
        mc=np.eye(4);mc[:3,:3]=camera_rot(tr[3:]);mc[:3,3]=tr[:3]
        nominal=fr@np.loadtxt(P/'extrinsics'/f'{j-1}.txt')@cv
        corr=nominal@mc
        qv=np.c_[x['uv'][:,ix],np.ones(len(gt))]@np.linalg.inv(K).T*gt[:,None]
        point=qv@cam[:3,:3].T+cam[:3,3]
        def move(pose):
            xyz=(point-pose[:3,3])@pose[:3,:3];proj=xyz@K.T
            return (proj[:,:2]/proj[:,2:]-x['uv'][:,ix])*[832/960,555/640]
        def pose_sensor(center,rot):
            # Project an ideal label-bound surface after a rigid pose adjustment.
            moved=rot.apply(q0.inv().apply(point-p0))+center
            xyz=(moved-cam[:3,3])@cam[:3,:3];proj=xyz@K.T
            return (proj[:,:2]/proj[:,2:]-x['uv'][:,ix])*[832/960,555/640]
        detail.append(dict(camera=camera,train_campose_translation_m=float(np.linalg.norm(tr[:3])),
            train_campose_angle_deg=float(np.degrees(Rotation.from_matrix(mc[:3,:3]).magnitude())),
            train_to_eval_projection_xy=mean(-move(corr)),train_pose_learned_minus_raw_xy=mean(move(corr)-move(nominal)),
            omni_object_projection_xy=mean(pose_sensor(learned_p,learned_q)),
            z_object_projection_xy=mean(pose_sensor(zp,zq))))
    out={k:np.stack([p[k] for p in packs],1) for k in packs[0]}
    return out,dict(camera=detail,omni_pose_displacement_m=float(np.linalg.norm(learned_p-p0)),
        omni_pose_angle_deg=float(np.degrees((q0.inv()*learned_q).magnitude())),
        z_pose_displacement_m=float(np.linalg.norm(zrp-p0)),z_pose_angle_deg=float(np.degrees((q0.inv()*zrq).magnitude())))
def summary(x,data):
    g=digest(x)
    covered=data['a']>=.5;good=covered&(abs(data['err'])<=g['tol'])
    mismatch=int((good[:,:,0]!=g['solo_ok'][:,:,1]).sum())
    assert mismatch<=1
    common=covered.all((1,2));pair=covered[:,:,[1,3]].all((1,2))
    bymode={}
    for i,k in enumerate(keys):
        bymode[k]=dict(good=int(good[:,:,i].all(1).sum()),covered=int(covered[:,:,i].all(1).sum()),
            mae_m=mean(abs(data['err'][common,:,i])),bias_m=mean(data['err'][common,:,i]),
            alpha_mean=mean(data['a'][:,:,i]),same_pose_mae_m=mean(abs(data['err'][pair,:,i])) if i in (1,3) else None)
    return dict(n=len(common),common=int(common.sum()),label_pose_common=int(pair.sum()),modes=bymode,z_stock_flips=mismatch)
def run(step):
    rows,_,proof=load(step)
    actors,cameras,correction,origin,meta=omni()
    state=foreground(restore(step,1))
    units={};data={}
    for k in OBS['units']:
        data[k],detail=test(state,rows[k],actors,cameras,correction,origin,origin)
        con=summary(rows[k][1],data[k])
        units[k]=dict(con,**detail)
        print(k,[a['good'] for a in con['modes'].values()],flush=True)
    groups={}
    for name in ['a3','a17']:
        ks=[k for k in units if rows[k][0]['actor']==name]
        x=stack([rows[k] for k in ks])
        obs={q:np.concatenate([data[k][q] for k in ks]) for q in data[ks[0]]}
        s=summary(x,obs)
        for f in ('train_to_eval_projection_xy','train_pose_learned_minus_raw_xy','omni_object_projection_xy','z_object_projection_xy'):
            shift=np.array([np.subtract(units[k]['camera'][1][f],units[k]['camera'][0][f]) for k in ks])
            s[f]=dict(right_minus_front=mean(shift),mean_norm=float(np.linalg.norm(shift,axis=1).mean()))
        for f in ['omni_pose_displacement_m','omni_pose_angle_deg','z_pose_displacement_m','z_pose_angle_deg']:
            s[f]=np.percentile([units[k][f] for k in ks],[0,50,100]).tolist()
        groups[name]=s
        print(name,s,flush=True)
    assert not torch.cuda.is_initialized()
    output(D/f'common_raster_{step}.json',dict(script=sha(__file__),step=step,inputs=proof,engine=sha(VD/'replay.py'),omni=meta,units=units,groups=groups,notes=[
        'Ten units, 1918 fixed FRONT/RIGHT beam pairs. Isolated S1 and Omni rigid nodes share the S1 CPU conic evaluator, ray pixels and physical camera pose. Discrepancies from native gsplat are not controlled. Native Omni full depth is not used as a solo measurement.',
        'Z_stock is the stock S1 actor trajectory at camera time with learned residual. Z_raw_learned queries the trajectory AND residual at raw. Omni_learned is the stored fitted rigid transform at raw. Both *_raw_label arms use the SAME unoptimized actor pose. No foreign coordinates used without verifying identical base transform.',
        'Same-label comparison isolates remaining differences in learned canonical geometry, opacity, density and any compensations baked into each representation. They are not guaranteed to share an identical learned rest frame. Translation and angle summaries are min/median/max over the ten selected units by actor.',
        'Omni has a fitted camera pose parameter for each training image, enabled during training and bypassed at novel_view=True physical evaluation. Object trajectory stays enabled. Projection shifts are the first-order diagnostic on backprojected physical reference rays, not actual rendered correspondence. Poses use the same raw identity and the Omni physical camera input was verified.',
        'There are 597 fitting images in Omni vs 480 in S1. Training data, method, rasterization during training and duration are confounded. Do not attribute the residual to a unique training component.']))
if __name__=='__main__':run(int(sys.argv[1]))
