"""SparseDrive Stage 2, inference only. Preserve the released modules and state."""
import hashlib, os, sys, types
from pathlib import Path

import numpy as np
import torch

V = Path(__file__).resolve().parent
SRC = V / 'src'
WEIGHTS_SHA = 'a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def torch_daf(col, shapes, offsets, points, weights):
    """Torch translation of ops/src/*cuda*.cu for inference, exact clipping at 0 and 1."""
    b,n,p,c,l,g = weights.shape
    d = col.shape[-1]
    assert col.shape[0] == b and d % g == 0
    y = col.new_zeros((b,n,g,d//g))
    offsets = offsets.tolist()
    shapes = shapes.tolist()
    for cam in range(c):
        grid = points[:,:,:,cam,:]
        inside = ((grid > 0) & (grid < 1)).all(-1, keepdim=True)
        grid = torch.where(inside, grid*2-1, 3.)
        for level in range(l):
            h,w = shapes[cam][level]
            s = offsets[cam][level]
            feat = col[:,s:s+h*w].reshape(b,h,w,d).permute(0,3,1,2)
            samples = torch.nn.functional.grid_sample(feat,grid,mode='bilinear',padding_mode='zeros',align_corners=False)
            samples = samples.permute(0,2,3,1).reshape(b,n,p,g,d//g)
            samples.mul_(weights[:,:,:,cam,level,:,None])
            y.add_(samples.sum(2))
    return y.reshape(b,n,d)

def sdpa(self,q,kv,causal=False,key_padding_mask=None):
    assert not self.training
    k,v = kv.unbind(dim=2)
    mask = None if key_padding_mask is None else key_padding_mask[:,None,None,:].bool()
    tensors = [t.transpose(1,2) for t in (q,k,v)]
    if q.is_cuda:
        tensors = [t.half() for t in tensors]
    out = torch.nn.functional.scaled_dot_product_attention(*tensors,attn_mask=mask,
         dropout_p=0.,is_causal=causal,scale=self.softmax_scale)
    return out.transpose(1,2).to(q.dtype),None

def build(device):
    from mmcv import Config
    from mmdet.models import build_detector
    import projects
    # Keep model definitions and pipeline math. Skip training dataset evaluators.
    plugin = 'projects.mmdet3d_plugin'
    for name in [plugin,plugin+'.datasets']:
        pkg=types.ModuleType(name)
        pkg.__path__=[str(SRC.joinpath(*name.split('.')))]
        sys.modules[name] = pkg
        setattr(sys.modules[name.rsplit('.',1)[0]],name.rsplit('.',1)[1],pkg)
    if device == 'cpu':
        # Upstream formatter and inverse stay intact. Only the forward CUDA kernel is translated.
        kernel = types.ModuleType(plugin+'.ops.deformable_aggregation')
        class TorchOp:
            apply = staticmethod(torch_daf)
        kernel.DeformableAggregationFunction = TorchOp
        sys.modules[kernel.__name__] = kernel
        # Replace only the unavailable external FlashAttention inner kernel.
        path = SRC/'projects/mmdet3d_plugin/models/attention.py'
        assert sha(path)=='d3b9fdf870b0b684721507510b69d0b46d025f5583e5d543923ddc6517fcdd0e'
        source = path.read_text()
        source = source[:source.index("try:\n    from flash_attn")] + source[source.index("def _in_projection_packed"):]
        attention = types.ModuleType(plugin+'.models.attention')
        sys.modules[attention.__name__] = attention
        exec(compile(source,str(path),'exec'),attention.__dict__)
        attention.FlashAttention.forward = sdpa 
    else:
        # GPU uses the untouched CUDA and FlashAttention operators only.
        from projects.mmdet3d_plugin.ops import deformable_aggregation_ext
        import flash_attn
        assert flash_attn.__version__=='2.5.8'
    import projects.mmdet3d_plugin.models
    cfg = Config.fromfile(str(SRC/'projects/configs/sparsedrive_small_stage2.py'))
    cfg.model.img_backbone.pretrained=None
    cfg.model.train_cfg=None
    path = V/'stage2.pth'
    assert sha(path) == WEIGHTS_SHA
    sd = torch.load(str(path),map_location='cpu',mmap=True,weights_only=True)['state_dict']
    km = V/'anchors'
    km.mkdir(exist_ok=True)
    for key,field in [('det_head.instance_bank','anchor'),('map_head.instance_bank','anchor'),
                      ('motion_plan_head','motion_anchor'),('motion_plan_head','plan_anchor')]:
        module = cfg.model.head
        for attr in key.split('.'):
            module=module[attr]
        anchor = sd['head.'+key+'.'+field]
        f = km/Path(module[field]).name
        if not f.exists():
            np.save(f,anchor.numpy())
        assert np.array_equal(np.load(f),anchor.numpy())
        module[field]=str(f)
    model = build_detector(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    model.load_state_dict(sd,strict=True)
    count = len(sd)
    del sd
    model.eval().to('cpu' if device=='cuda_import_only' else device)
    for k,v in model.state_dict().items():
        if not torch.isfinite(v).all():
            raise FloatingPointError(k)
    if device == 'cpu':
        # Eval BN uses stored statistics. Run one camera at a time to reduce peak CPU RSS.
        original = model.extract_feat
        def extract(img, return_depth=False, metas=None):
            assert not return_depth
            features = [original(im,return_depth=False,metas=metas) for im in img.split(1,dim=1)]
            return [torch.cat([f[0] for f in features],dim=1),
                    torch.cat([f[1] for f in features],dim=0),
                    torch.cat([f[2]+i*features[0][0].shape[1] for i,f in enumerate(features)],dim=0)]
        model.extract_feat=extract
    model.head.det_head.instance_bank.reset()
    model.head.map_head.instance_bank.reset()
    model.head.motion_plan_head.instance_queue.reset()
    print("strict, finite",count,"states")
    return model,count
