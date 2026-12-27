"""One 3D state, two image grids. The trainable difference is the native RGB sampling."""
import copy
import torch
from pair_losses import masked_photo,photo,erode
from front3_data import historical_front
from utils.hybrid30k_runtime import preserve_rng
from road_masks import fetch
from native_rgb import get_rgb,get_physical_valid
from functools import lru_cache

@lru_cache(None)
def optical(name):return get_physical_valid(name).cuda()

def up(x,n=2):
    return x if n==1 else x.repeat_interleave(n,-2).repeat_interleave(n,-1)

def hi_camera(cam):
    hi=copy.copy(cam)
    assert (cam.image_width,cam.image_height)==(480,320)
    hi.image_width,hi.image_height=hi.resolution=(960,640)
    hi.fx,hi.fy,hi.cx,hi.cy=[k*2 for k in (cam.fx,cam.fy,cam.cx,cam.cy)]
    grid=cam.grid
    u,v=torch.arange(960,device=grid.device,dtype=grid.dtype),torch.arange(640,device=grid.device,dtype=grid.dtype)
    hi.grid=torch.stack([u[None].expand(640,960),v[:,None].expand(640,960)],-1)
    assert hi.full_proj_transform is cam.full_proj_transform and hi.timestamp==cam.timestamp
    return hi

def paired(b,cam,shift):
    assert b.arm=='SH' and b.handoff is None and cam.raw%5!=4
    assert historical_front(cam)==(cam.camera_name=='CAM_FRONT')
    high=hi_camera(cam)
    # Reuse the exact differentiable SH colors, pose, shadow, order, mask and time.
    calls=[]
    old=b._pass
    assert '_pass' not in b.__dict__
    def render_both(c,state):
        assert c is cam
        low=old(cam,state)
        hr=old(high,state)
        calls.append((hr[0],hr[3],hr[-1] if not calls else None))
        return low
    b._pass=render_both
    try:lo=b.render(cam,time_shift=shift,training=True)
    finally:del b._pass
    assert len(calls)==3
    # Only the old 480 jitter advances the random stream used in densification.
    with preserve_rng():
        env=b.env(high.get_world_directions(True).permute(1,2,0)).permute(2,0,1)
    hi={k:x+(1-a)*env for k,(x,a,_) in zip(('render','render_s','render_d'),calls)}
    hi['viewspace_points']=calls[0][-1]
    assert hi['viewspace_points'].shape==lo['viewspace_points'].shape
    return lo,hi

def rgb_terms(pkg,target,valid,md,sky,weights):
    whole=pkg['render'] if valid is None else pkg['render']*valid
    static=pkg['render_s'] if valid is None else pkg['render_s']*valid
    raw={'global_rgb':photo(whole,target),
         'dynamic_rgb':photo(pkg['render_d']*md,target*md),
         'static_rgb':photo(static*(1-md),target*(1-md)),
         'sky_rgb':photo(pkg['render_s']*sky,target*sky)}
    return sum(weights[k]*v for k,v in raw.items())

def adjoints(pkg,target,info,args,row,n,lens=None):
    bg=(info['labels']==0).float()*row['owner'][None]
    sky=erode(info['sky']*(info['labels']==0).float(),2)
    w=args.hybrid_lambda_static_rgb
    v=args.hybrid_lambda_sky_rgb
    bg_h,sky_h=up(bg,n),up(sky,n)
    if lens is not None:
        bg_h=bg_h*lens
        sky_h=sky_h*lens
    routed=masked_photo(pkg['render'],target,bg_h)+w*masked_photo(pkg['render_s'],target,bg_h)
    sky_static=masked_photo(pkg['render_s'],target,sky_h)
    routed=routed+v*sky_static
    env_loss=masked_photo(pkg['render'],target,sky_h)+(w+v)*sky_static
    return routed,env_loss,bg

def losses(hi,cam,info,args,result,maps,stats):
    # Training targets are genuine 960 observations. Only masks use nearest-neighbor.
    rgb=get_rgb(int(cam.raw),cam.camera_name).to(hi['render'])
    assert rgb.shape==hi['render'].shape==(3,640,960) and not rgb.requires_grad
    lens=None if historical_front(cam) else optical(cam.camera_name)
    valid=up(cam.valid_pixels.to(rgb.device))*lens if lens is not None else None
    gt=rgb if valid is None else rgb*valid
    md,sky=up(info['md']),up(info['sky'])
    if lens is not None:md,sky=md*lens,sky*lens
    value=rgb_terms(hi,gt,valid,md,sky,result.weights)
    routed,env_loss,bg=adjoints(hi,gt,info,args,maps.row(cam),2,lens)
    if not historical_front(cam):
        if not hasattr(cam,'_road_color_only'):
            mask,n=fetch(cam.raw,cam.camera_name)
            assert not (mask & cam.valid_pixels.detach().cpu().bool().reshape(320,480)).any()
            cam._road_color_only=(mask.to(rgb.device),n,cam.raw,cam.camera_name)
        mask,n,i,c=cam._road_color_only
        assert (i,c)==(cam.raw,cam.camera_name)
        stats.update(road_added_pixels=n,road_added_l1=0.,road_rgb_subpixels=int((up(mask)&lens).sum()))
        if n:
            added=.8*((hi['render_s']-rgb).abs()*(up(mask)&lens)[None]).mean()
            stats['road_added_l1']=float(added.detach())
            routed=routed+added
    stats.update(rgb_width=960,rgb_height=640,rgb_loss=float(value.detach()),
                 rgb_static=float(routed.detach()),rgb_env=float(env_loss.detach()))
    return value,routed,env_loss,bg

def backward(loss,static_loss,env_loss,b,lo,hi,stats):
    # Native CUDA already returns screen-space gradients in NDC on both grids.
    # Static uses the routed objective and dynamic uses the full objective.
    sp=[getattr(b.static,k) for k in ['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']]
    low,high=lo['viewspace_points'],hi['viewspace_points']
    direct=torch.autograd.grad(static_loss,sp+[low,high],retain_graph=True,allow_unused=True)
    ep=list(b.env.parameters())
    eg=torch.autograd.grad(env_loss,ep,retain_graph=True,allow_unused=True)
    low.grad=high.grad=None
    loss.backward()
    with torch.no_grad():
        for p,g in zip(sp,direct[:-2]):p.grad=g.detach().clone() if g is not None else torch.zeros_like(p)
        for p,g in zip(ep,eg):p.grad=g.detach().clone() if g is not None else torch.zeros_like(p)
        ns=len(b.static.get_xyz)
        low.grad[:ns]=direct[-2][:ns]+direct[-1][:ns]
        low.grad[ns:]+=high.grad[ns:]
        norms=torch.stack([direct[-1][:ns].norm(),high.grad[ns:].norm(),direct[-2][:ns].norm(),low.grad.norm()])
        assert torch.isfinite(norms).all()
        stats.update(zip(('screen_static_hr','screen_dynamic_hr','screen_static_lr','screen_combined'),norms.tolist()))

