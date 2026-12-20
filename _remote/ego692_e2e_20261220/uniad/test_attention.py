"""Check tiled fallback against MMCV and independent scalar CUDA index arithmetic."""
from types import SimpleNamespace
import json
import math
import torch
import adapter

adapter.bootstrap()
import mmcv.ops.multi_scale_deform_attn as mmcv_op
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch as base


def ref_legacy(value, height, width, loc, attn):
    # mmcv v1.7.2 CUDA reads only spatial_shapes.size(0) levels. Recompute
    # bilinear samples by scalar flat addresses without using the adapter.
    v = value.numpy()
    x = loc.numpy().reshape(-1)
    w = attn.numpy().reshape(-1)
    _, queries, heads, _, samples = attn.shape
    d = v.shape[-1]
    result = torch.zeros((1, queries, heads*d))
    y = result.numpy()
    for q in range(queries):
        for h in range(heads):
            for s in range(samples):
                i = (q*heads+h)*samples+s
                u0, v0 = x[2*i]*width - .5, x[2*i+1]*height - .5
                for row in (math.floor(v0), math.floor(v0)+1):
                    for col in (math.floor(u0), math.floor(u0)+1):
                        if 0 <= row < height and 0 <= col < width:
                            factor = (1-abs(col-u0)) * (1-abs(row-v0)) * w[i]
                            y[0,q,h*d:(h+1)*d] += factor*v[0,row*width+col,h]
    return result


def check():
    torch.manual_seed(692)
    model = SimpleNamespace(module=SimpleNamespace(img_backbone=SimpleNamespace(training=False, forward=None)))
    adapter.cpu_chunks(model)
    tiled = mmcv_op.multi_scale_deformable_attn_pytorch
    assert tiled is not base
    cases = []
    for b, q, levels, used in [(2,1101,1,1), (6,561,4,4), (1,19,4,1)]:
        shape = torch.tensor([[5,7]]*used)
        value = torch.randn(b,35*used,8,4)
        loc = torch.rand(b,q,8,levels,4,2)*1.2 - .1
        weight = torch.softmax(torch.randn(b,q,8,4*levels), dim=-1).view(b,q,8,levels,4)
        actual = tiled(value, shape, loc, weight)
        ref = base(value, shape, loc, weight) if used == levels else ref_legacy(value,5,7,loc,weight)
        err = float((actual-ref).abs().max())
        assert err <= 1e-6, err
        cases.append(dict(batch=b, queries=q, learned_levels=levels, spatial_levels=used,
                          against='mmcv_cpu' if used == levels else 'scalar_bilinear_flat_indices',
                          max_abs_error=err))
    print(json.dumps({'cpu': cases, 'cuda_measured':False, 'adapter_sha256':adapter.digest(adapter.HERE/'adapter.py')}, indent=2))


if __name__ == '__main__':
    check()
