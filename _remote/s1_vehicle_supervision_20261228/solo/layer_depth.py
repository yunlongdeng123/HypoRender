"""Prototype for the S3 side-depth slot only. No edits to cameras or shared state.

Pass native normalized first moments, not metres or already normalized depth.
The caller retains the original inverse-depth loss, full image and schedule.
"""
import torch

MODES=('scene','vehicles','actor','actor_conditional')

def readout(moment,alpha,conditional=False):
    """Match pair_losses.base_loss(depth_blend_mode=0) unless explicitly separated."""
    z=moment/alpha.clamp_min(1e-5)
    if conditional:
        # Empty rays keep a finite far residual on the SAME target denominator.
        # No geometry derivative exists if no primitive reaches a pixel.
        return torch.where(alpha>1e-5,z,torch.full_like(z,900.))
    return 1/(alpha/z.clamp_min(1e-5)+(1-alpha)/900).clamp_min(1e-5)

def groups(pix,owner,roster,hw):
    """Build once on CPU, send each group's indices to the training device once."""
    if pix.device.type!='cpu' or owner.device.type!='cpu':
        raise ValueError('Group the immutable CPU cache before training')
    if pix.dtype!=torch.long or owner.dtype!=torch.long or pix.shape!=owner.shape or pix.ndim!=1:
        raise ValueError('Expected flat long side cache')
    if len(pix)!=len(pix.unique()) or (pix<0).any() or (pix>=hw).any():
        raise ValueError('Each accepted ray must own exactly one valid pixel')
    if not set(owner.tolist()).issubset(set(roster)):
        raise ValueError('Non-roster target')
    return {i:pix[owner==i] for i in sorted(set(owner.tolist()))}

def compact_moments(state,owner,roster,cam,bundle,raster):
    """Select the exact current pose/owner state before rasterization.

    Use the same pair_render.raster settings, preserve row order, and render
    only [normalized optical Z, 1]. This path has not been exercised on CUDA.
    """
    f=state['features']
    if f.ndim!=2 or f.shape[1]!=4+1+len(roster)+2:
        raise ValueError('Unexpected dynamic ABI')
    if owner not in roster or state['mask'].shape!=(len(f),):
        raise ValueError('Invalid owner or mask')
    if state.get('cov3D_precomp') is not None:
        raise ValueError('Expected scales and rotations')
    col=5+roster.index(owner)
    with torch.no_grad():
        rows=torch.nonzero(state['mask']&(f[:,col]==1),as_tuple=True)[0]
    if not len(rows):
        # Lack of an available actor despite a trusted return is a data error.
        raise ValueError(('No active Gaussians for target',owner))
    subset={k:state[k].index_select(0,rows) for k in (
        'means3D','opacities','scales','rotations','mask')}
    subset.update(features=f[:,-2:].index_select(0,rows).contiguous(),
                  colors_precomp=torch.zeros_like(subset['means3D']),
                  shs=None,cov3D_precomp=None)
    _,buffer,_,_=raster(cam,bundle.args,bundle.static.active_sh_degree,subset,retain=False)
    if buffer.shape!=(2,cam.image_height,cam.image_width):
        raise ValueError('Check the feature-channel ABI before training')
    return buffer[:1],buffer[1:]

def prediction(composed,by_owner,mode,pkg,solo=None):
    """Replace only the depth prediction on the fixed S3 side pixels.

    composed is the already-blended scene depth passed to sparse_inverse_depth_loss.
    No new label, loss, alpha gate, RGB mask, denominator, support or weighting.
    Call only for the side depth slot; leave smoothness and all other uses intact.
    """
    if mode not in MODES:
        raise ValueError(mode)
    if mode=='scene' or not by_owner:
        return composed
    flat=composed.reshape(-1)
    if mode=='vehicles':
        ix=torch.cat(tuple(by_owner.values()))
        z=pkg['dynamic_depth'].reshape(-1).index_select(0,ix)
        a=pkg['dynamic_alpha'].reshape(-1).index_select(0,ix)
        replace=readout(z,a)
    else:
        values=[]
        for owner,rows in by_owner.items():
            z,a=solo(owner)
            if z.shape!=composed.shape or a.shape!=z.shape:
                raise ValueError('Expected one full camera per actor')
            values.append(readout(z.reshape(-1).index_select(0,rows),
                                  a.reshape(-1).index_select(0,rows),
                                  conditional=mode=='actor_conditional'))
        ix=torch.cat(tuple(by_owner.values()))
        replace=torch.cat(values)
    return flat.index_copy(0,ix,replace).reshape_as(composed)

