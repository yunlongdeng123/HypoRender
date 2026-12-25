"""Frozen SH, identical native passes, plus passive attribution channels; no updates."""
from anchor import *
from types import SimpleNamespace
import numpy as np,fcntl,subprocess,shutil,gzip
from PIL import Image

def export(b,i,k,stage,out,prep,manifest):
    import torch
    from gaussian_renderer import merge_kwargs
    from pair_render import settings
    from common import ACTORS
    key=f'{i:03}_{k}'; meta=prep['views'][key]
    path=H/'pre'/(key+'.npz')
    assert sha(path)==meta['sha']
    rays=np.load(path)['rays']
    cam=b.scene.get_physical(i,CAM[k])
    assert cam.raw==i and cam.camera_name==meta['camera'] and cam.timestamp==meta['time']
    assert prep['frames'][str(i)]['tag']==4 and meta['world']==prep['frames'][str(i)]['delete']['roster']
    cfg=settings(cam,b.args,b.static.active_sh_degree)
    assert np.array_equal(np.float32([cfg.tanfovx,cfg.tanfovy]),np.float32([240/float(cam.fx),160/float(cam.fy)]))
    scale=b.scale
    idx=ACTORS.index(4)
    owner=5+idx
    p,q,av=b.bank.pose(cam.timestamp)
    p0,q0=b.bank.base_pose(cam.timestamp)
    assert av[idx] and b.bank.index[4]==idx
    location=float(torch.linalg.norm(p[idx]-p0[idx])/scale)
    angle=float(torch.acos(torch.abs(torch.dot(q[idx],q0[idx])).clamp_max(1))*360/np.pi)
    caster=b.shadow.strength.detach().clone()
    keep=b.render(cam,aux=True)
    with b.muted_shadow_caster(4):mute=b.render(cam,aux=False)
    assert torch.equal(caster,b.shadow.strength)
    edit=b.render(cam,delete=4,aux=False)
    assert torch.equal(mute['feature'],keep['feature']) and torch.equal(mute['alpha'],keep['alpha'])
    assert not edit['feature'][owner].count_nonzero()
    s,d=b.states(cam)
    sd,dd=b.states(cam,delete=4)
    a3=b.dynamic._actor_id==4
    assert torch.equal(dd['mask'],d['mask']&~a3)
    for a,c in [(s,sd),(d,dd)]:
        for name in ['means3D','opacities','rotations','scales','features']:
            assert torch.equal(a[name],c[name]),name
    assert torch.equal(s['mask'],sd['mask']) and torch.equal(d['colors_precomp'],dd['colors_precomp'])
    assert int((a3&d['mask']).sum())>0
    del sd,dd
    # Attribute the visible a3 by zeroing all other colors, without changing occlusion.
    # Partition its mass into 20 intervals of optical Z; 2 outer bins are unbounded.
    st=merge_kwargs(s,d)
    tags=st['features'][:,owner]
    z=st['features'][:,-2]/scale
    assert torch.equal(tags[len(s['means3D']):]>0,a3)
    centre=float((p[idx]@cam.world_view_transform[:3,2]+cam.world_view_transform[3,2])/scale)
    edges=torch.arange(-9,10,device='cuda',dtype=z.dtype)*.3+centre
    feat=torch.zeros_like(st['features'])
    bins=torch.bucketize(z.contiguous(),edges,right=True)
    feat.scatter_(1,bins[:,None],tags[:,None])
    feat[:,20]=tags*z
    st['features']=feat
    st['colors_precomp']=st['colors_precomp']*tags[:,None]
    contribution,hist,_,_,_,_,_=b._pass(cam,st)
    a=keep['feature'][owner]
    diff=float(abs(hist[:20].sum(0)-a).max())
    assert diff<.00005,diff
    actorz=hist[20]/a.clamp_min(1e-6)
    hd=hist[:20].cpu().numpy()
    y,x=rays[:,1].astype(int),rays[:,0].astype(int)
    rz=rays[:,2];tolerance=.15+.025*rz
    edges=edges.cpu().numpy()
    # Guaranteed in front, and possibly in front, under the two edge bounds.
    h=hd[:,y,x]
    def limits(cut):
        return [(h*(e[:,None]<=cut)).sum(0) for e in (np.r_[edges,np.inf],np.r_[-np.inf,edges])]
    low,high=limits(rz-tolerance)
    strict,_=limits(rz-2*tolerance)
    def cpu(t):
        ar=t.detach().cpu().numpy()
        assert np.isfinite(ar).all()
        return ar[0] if ar.ndim==3 and ar.shape[0]==1 else ar.transpose(1,2,0) if ar.ndim==3 else ar
    def rgb(x):return np.rint(cpu(x).clip(0,1)*255).astype('B')
    def depth(v):return cpu(v['depth']/v['alpha'].clamp_min(1e-6)/scale)
    def identities(v):return cpu(v['feature'][4:].argmax(0)).astype('B')
    def vehicles(v):return cpu(v['feature'][5:].sum(0))
    other=[5+j for j in range(len(ACTORS)) if j!=idx]
    payload=dict(keep=rgb(keep['render']),mute=rgb(mute['render']),delete=rgb(edit['render']),
        static=rgb(keep['render_s']),contribution=rgb(contribution),a3=cpu(a),a3z=cpu(actorz),
        alpha=cpu(keep['alpha']),delete_alpha=cpu(edit['alpha']),static_alpha=cpu(keep['static_alpha']),
        depth=depth(keep),delete_z=depth(edit),
        static_z=cpu(keep['static_depth']/keep['static_alpha'].clamp_min(1e-6)/scale),
        keep_id=identities(keep),delete_id=identities(edit),delete_vehicles=vehicles(edit),
        other_delta=cpu((keep['feature'][other]-edit['feature'][other]).abs().sum(0)),
        front_lower=low,front_upper=high,front_strict=strict)
    ref={}
    if i%5==4:
        row=manifest[i,CAM[k]]
        for field,name,f in [('keep','output','pred'),('delete','delete_a3','delete')]:
            if name not in row:continue
            src=ROOT/'job/holdout'/f/f'{i:03}_{CAM[k]}.png'
            assert sha(src)==row[name]['sha256']
            err=abs(np.array(Image.open(src),int)-payload[field])
            ref[field]=dict(max=int(err.max()),mean=float(err.mean()),changed=int((err!=0).sum()))
    fn=out/(key+'.npz')
    np.savez(fn,**payload)
    return dict(raw=i,k=k,sha=sha(fn),roster=meta['world'],camera_time=cam.timestamp,active=int((a3&d['mask']).sum()),
          shadow_strength=float(caster[idx]),pose_residual_m=location,pose_residual_deg=angle,scale=scale,
          mass_closure_max=diff,replay=ref,delete_a3_max=float(edit['feature'][owner].abs().max()),
          other_masks_match=True,shadow_only_geometry_equal=True,bin_edges_m=edges.tolist())

def run(stage,tag):
    import torch
    torch.set_num_threads(2)
    prep=read(REC/'pre.json')
    if stage=='clip':
        gate=read(REC/'gate.json')
        assert gate['pass'] and gate['checkpoint']==PIN
    assert boot()!=prep['boot'] and shutil.disk_usage(H).free>1200000000
    iso=pin()
    with iso.L.LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hw=iso.L.hardware()
        print(hw,flush=True)
        out=H/tag
        out.mkdir()
        root,r=iso.setup('road')
        sys.path.insert(0,str(r/'code'))
        import train
        from phase_barrier import phase
        import source_transform
        old=read(ROOT/'job/complete.json')
        assert old['sha256']==PIN and sha(ROOT/'job/holdout/manifest.json')==old['evaluation']['sha256']
        manifest={(row['raw'],row['camera']):row for row in read(ROOT/'job/holdout/manifest.json')['views']}
        cli=SimpleNamespace(method='SH',phase='formal',until=5000,resume=str(FILE),shared=False,evaluate_only=True,
            shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
        tic=time.monotonic()
        try:
            scene,b,_,counts,_,step,_=train.setup(cli,out,write_restore_probe=False)
        finally:
            source_transform.reset('road','a3_'+tag)
        assert step==5000 and not counts['smoke'] and b.shadow_enabled and b.bank.enabled_residual
        assert b.handoff is None and not b.args.neg_fov
        assert read(r/'evidence/actor_roster.json')['4']=='FDoqPvKui7wiOzIdTqqYiw'
        load_time=time.monotonic()-tic
        results={}
        with torch.no_grad(),phase(True,'a3_export'):
            for i,k in pairs(stage):
                result=export(b,i,k,stage,out,prep,manifest)
                results[f'{i:03}_{k}']=result
                print('OK',i,k,result['replay'],flush=True)
        torch.cuda.synchronize()
        assert iso.verify('road')==BUILD
        save(out/'complete.json',dict(tag=tag,stage=stage,checkpoint=PIN,hardware=hw,updates=0,
            inputs=sha(REC/'pre.json'),source=sha(HERE/'probe.py'),views=results,
            load_s=load_time,total_s=time.monotonic()-tic,peak_mib=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':run(*sys.argv[1:])

