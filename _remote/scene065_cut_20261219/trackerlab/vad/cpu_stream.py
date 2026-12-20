"""Keep the same VAD operators and all six views under the CPU-only RAM limit."""
import ctypes
import os
import resource
import sys
import threading
import time
from pathlib import Path

import torch

MEM_KIB = min(2990000,int(os.environ.get('VAD_CPU_RSS_KIB','2200000')))
_start = 0.


def watch():
    while True:
        rss = int(Path('/proc/self/statm').read_text().split()[1])*(os.sysconf('SC_PAGE_SIZE')//1024)
        if rss > MEM_KIB:
            print('VAD CPU memory guard', rss, file=sys.stderr, flush=True)
            os._exit(83)
        time.sleep(.01)


def trim():
    ctypes.CDLL(None).malloc_trim(0)


def timing(stage):
    print('VAD CPU',stage,round(time.perf_counter()-_start,3),
          resource.getrusage(0).ru_maxrss, flush=True)


def split_attn(func):
    # Each query samples the complete original feature maps and reduces over
    # every scale/point. The output query axis is independent.
    def chunked(value, shapes, locations, weights):
        bs, nq = locations.shape[:2]
        output = value.new_empty((bs,nq,value.shape[2]*value.shape[3]))
        # A single batch element avoids copying all 40k BEV positions per chunk
        # when MMCV flattens permuted batch and head dimensions.
        for b in range(bs):
            batch = slice(b,b+1)
            for i in range(0,nq,512):
                sl = slice(i,i+512)
                output[batch,sl] = func(value[batch], shapes, locations[batch,sl], weights[batch,sl])
        return output
    return chunked


def split_camera_attention(forward):
    def chunked(**kwargs):
        assert set(kwargs)=={'query','key','value','reference_points','spatial_shapes','level_start_index'}
        output = torch.empty_like(kwargs['query'])
        for i in range(output.shape[0]):
            args = {k:(v if k in ('spatial_shapes','level_start_index') else v[i:i+1]) 
                    for k,v in kwargs.items()}
            output[i:i+1] = forward(**args)
        return output
    return chunked


def split_backbone(extract):
    def process(img, img_metas=None, len_queue=None):
        assert img.shape[:2] == (1,6) and len_queue is None
        result = None
        for i in range(6):
            # VAD.extract_img_feat squeezes singleton dimensions in place.
            # Feed ordinary NxCxHxW and obtain (B=1, cam=1, C,H,W) at each level.
            levels = extract(img[:,i], img_metas)
            if result is None:
                result = [x.new_empty((1,6,*x.shape[2:])) for x in levels]
            for dst,src in zip(result,levels):
                assert src.shape[:2] == (1,1)
                dst[:,i] = src[:,0]
            del levels
        trim()
        timing('resnet50_fpn')
        return result
    return process


def install(model):
    global _start
    from projects.mmdet3d_plugin.VAD.modules import temporal_self_attention as temporal
    from projects.mmdet3d_plugin.VAD.modules import spatial_cross_attention as spatial
    assert not model.training and not model.grid_mask.training and not torch.cuda.is_available()
    _start = time.perf_counter()
    threading.Thread(target=watch, daemon=True).start()
    original = spatial.multi_scale_deformable_attn_pytorch
    assert original is temporal.multi_scale_deformable_attn_pytorch
    fn = split_attn(original)
    gen = torch.Generator().manual_seed(41)
    test = (torch.rand(2,20,4,8,generator=gen), torch.tensor([[4,4],[2,2]]),
            torch.rand(2,1031,4,2,4,2,generator=gen), torch.rand(2,1031,4,2,4,generator=gen))
    assert torch.equal(original(*test), fn(*test))
    temporal.multi_scale_deformable_attn_pytorch = fn
    spatial.multi_scale_deformable_attn_pytorch = fn
    model.extract_feat = split_backbone(model.extract_feat)
    split = 0
    for layer in model.modules():
        if isinstance(layer, spatial.MSDeformableAttention3D):
            layer.forward = split_camera_attention(layer.forward)
            split += 1
    assert split == 6
    for i,layer in enumerate(model.pts_bbox_head.transformer.encoder.layers):
        layer.register_forward_hook(lambda _m,_a,_o,num=i:timing('bev_encoder_'+str(num+1)))
    trim()
    timing('ready')
    return dict(camera_batch=1,query_chunk=512,full_attention_reference_test=True,
                max_rss_guard_kib=MEM_KIB,device='cpu')
