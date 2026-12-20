"""Small CPU numerical references, no model loading or sensor data."""
from types import SimpleNamespace
import ast
import json
import math
import numpy as np
import torch
from adapter import ROOT, check_sources
from model_runtime import torch_daf


def test_aggregation():
    torch.manual_seed(692)
    shape=torch.tensor([[[3,5],[1,2]], [[4,4],[2,3]], [[3,6],[1,2]]])
    flat=shape.prod(dim=-1).flatten()
    offsets=(flat.cumsum(0)-flat).reshape(3,2)
    col=torch.randn(2,int(flat.sum()),8)
    points=torch.rand(2,4,9,3,2)
    # Exact clipping and half-pixel border behavior.
    points[:,:,0,:]=torch.tensor([0.,.5])
    points[:,:,1,:]=torch.tensor([.5,1.])
    points[:,:,2,:]=torch.tensor([.001,.999])
    points[:,:,3,:]=torch.tensor([-.1,.25])
    weights=torch.randn(2,4,9,3,2,4)
    out=torch_daf(col,shape,offsets,points,weights)
    values=col.numpy()
    expected=np.zeros(out.shape)
    for b,a,p,c,l,g in np.ndindex(*weights.shape):
        u,v=points[b,a,p,c].tolist()
        if not (0<u<1 and 0<v<1):
            continue
        h,w=shape[c,l].tolist()
        x,y=u*w-.5,v*h-.5
        for row in (math.floor(y), math.floor(y)+1):
            for j in (math.floor(x), math.floor(x)+1):
                if not(0<=row<h and 0<=j<w):
                    continue
                ix=int(offsets[c,l])+row*w+j
                scale=(1-abs(y-row))*(1-abs(x-j))*float(weights[b,a,p,c,l,g])
                expected[b,a,g*2:g*2+2]+=values[b,ix,g*2:g*2+2].astype(float)*scale
    return float(np.max(np.abs(expected-out.numpy())))


def test_sdpa():
    # Test the exact nested inference function in the pinned loader without importing any detector.
    tree=ast.parse((ROOT/'model_runtime.py').read_text())
    body=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='sdpa')
    ns={'torch':torch}
    exec(compile(ast.Module(body=[body],type_ignores=[]),'<sdpa-test>','exec'),ns)
    torch.manual_seed(692)
    q=torch.randn(2,4,3,8)
    kv=torch.randn(2,6,2,3,8)
    model=SimpleNamespace(training=False,softmax_scale=None)
    errs=[]
    for masked in (False,True):
        mask=torch.rand(2,6)>.3 if masked else None
        out,_=ns['sdpa'](model,q,kv,key_padding_mask=mask)
        k,v=kv.double().unbind(2)
        logit=torch.einsum('bthd,bshd->bhts',q.double(),k)/math.sqrt(8.)
        if masked:
            logit.masked_fill_(~mask[:,None,None,:],-torch.inf)
        ref=torch.einsum('bhts,bshd->bthd',logit.softmax(-1),v)
        errs.append(float((ref-out).abs().max()))
    return max(errs)


if __name__=='__main__':
    check_sources()
    errs=dict(torch_daf=test_aggregation(),sdpa=test_sdpa())
    if not all(x<1e-5 for x in errs.values()):
        raise ValueError(errs)
    print(json.dumps(dict(method='small CPU inputs vs independent float64 formulas',
        max_abs=errs,threshold=1e-5,native_cuda_compared=False),indent=2))
