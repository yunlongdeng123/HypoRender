"""Compare CPU tiled and whole-query attention on deterministic FP32 inputs."""
import json
import torch
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch as kernel
from adapter import attention_cpu

torch.manual_seed(692)
rows = []
for batch, sides, points in [(2, [64], 4), (6, [48,24,12,6], 8)]:
    shape = torch.tensor([(n,n) for n in sides])
    v = torch.randn(batch, sum(n*n for n in sides), 8, 8)
    loc = torch.rand(batch, 801, 8, len(sides), points, 2) * 1.4 - .2
    weights = torch.randn(loc.shape[:-1])
    ref = kernel(v,shape,loc,weights)
    result = attention_cpu(v,shape,loc,weights)
    assert torch.equal(ref,result)
    rows.append({'shape':list(loc.shape), 'max_delta':(ref-result).abs().max().item()})
print(json.dumps(rows))
