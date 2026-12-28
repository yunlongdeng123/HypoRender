"""Replace only accepted side-vehicle depth rays. No global coefficient here.

Inputs are already in model units. A slot is prepared on CPU before training.
The caller supplies selected predictions in exactly the same per-ray order,
using slot.low at 480 or slot.high at 960. Background remains at 480.
"""
from dataclasses import dataclass
import torch

AREA=320*480

@dataclass(frozen=True)
class Rays:
    low: torch.Tensor
    high: torch.Tensor
    def device(self,dev):
        return Rays(self.low.to(dev),self.high.to(dev))

def index(low,high):
    for ids,limit in ((low,AREA),(high,AREA*4)):
        if ids.device.type!='cpu' or ids.dtype!=torch.long or ids.ndim!=1:
            raise ValueError('Require a CPU long vector')
        if len(ids)!=len(ids.unique()) or (ids<0).any() or (ids>=limit).any():
            raise ValueError('Invalid or repeated ray')
    if not torch.equal((high//1920)*480+(high%960)//2,low):
        raise ValueError('High resolution correspondence mismatch')
    return Rays(low.clone(),high.clone())

def split_loss(native,scene,target,slot,selected,denominator='frame',support=None):
    """Use the existing native sparse loss twice with disjoint target sets.

    selected is a vector read from exactly the fixed slot coordinates. No
    rerounding, coverage filtering or re-selection. Weight once, after return.
    support is an externally measured training support, not a tuned default.
    """
    if scene.shape!=(1,320,480) or target.shape!=scene.shape:
        raise ValueError('Original loss grid must remain 480 x 320')
    if selected.shape!=slot.low.shape or target.requires_grad:
        raise ValueError('Check selected depth shape and fixed target')
    n=slot.low.numel()
    if not n:
        return native(scene,target)
    if denominator=='frame':
        den=AREA
    elif denominator=='valid':
        den=n
    elif denominator in ('fixed','floor') and type(support) is int and 0<support<=AREA:
        den=support if denominator=='fixed' else max(support,n)
    else:
        raise ValueError('Invalid normalization')
    target_flat=target.reshape(-1)
    vehicle=target_flat.index_select(0,slot.low)
    remaining=target_flat.index_fill(0,slot.low,0.).reshape_as(target)
    other=native(scene,remaining)
    part=native(selected.reshape(1,1,n),vehicle.reshape(1,1,n))
    return other+part*(n/den)
