"""Exact ReCam rendering attention reuse, strictly inside one generation call.

Keep the released block, attention backend, time-dependent gates, both
projections, cross-attention and scheduler. Check every per-layer input bit.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import time


def digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def check(value, why):
    if not value:
        raise RuntimeError(why)


def identical(torch, a, b):
    return (a.shape==b.shape and a.dtype==b.dtype and a.device==b.device and
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


@contextmanager
def cached_attention(model, torch, stats, steps):
    """All cache entries and method replacements die at the window boundary."""
    check(torch.is_inference_mode_enabled() and not torch.is_grad_enabled(), "Inference only")
    entries, undo = {}, []
    calls = [0 for _ in model.blocks]
    check(len(calls)==30 and not model.training, "Unexpected ReCam architecture or mode")

    def wrap(index, raw):
        def render(x, frequencies):
            calls[index]+=1
            check(calls[index]<=steps and x.dtype==torch.bfloat16 and x.is_cuda and
                  tuple(x.shape)==(1,48360,1536), "Unexpected condition tensor")
            if index in entries:
                prior, rope, result = entries[index]
                check(identical(torch, x, prior) and identical(torch, frequencies, rope),
                      f"Rendering condition changed inside window, layer {index}")
                stats["hits"]+=1
                return result
            result=raw(x, frequencies)
            check(result.dtype==x.dtype and result.shape==x.shape, "Bad attention result")
            # Clone inputs for bitwise checks, including signed zero and RoPE.
            entries[index]=(x.clone(), frequencies.clone(), result)
            stats["cache_bytes"]+=sum(v.numel()*v.element_size() for v in entries[index])
            stats["misses"]+=1
            return result
        return render
    try:
        for index,block in enumerate(model.blocks):
            node=block.rendering_attention
            check("forward" not in vars(node), "Conflicting attention override")
            node.forward=wrap(index,node.forward)
            undo.append(node)
        yield
        check(calls==[steps]*len(calls) and stats["hits"]==30*(steps-1)
              and stats["misses"]==30, "Incomplete attention cache trace")
    finally:
        for node in undo:
            del node.forward
        entries.clear()


@contextmanager
def installed(steps, restored=False):
    """Only for a single isolated, pinned driver process, one pair per process."""
    import torch
    from recamdriving.pipeline import ReCamDrivingPipeline as pipeline
    stats=dict(engine_sha256=digest(),steps=steps,hits=0,misses=0,cache_bytes=0,vae_hits=0,
               vae_calls=0,restored=restored,windows=0,vae_wall_s=[])
    encode,generate=pipeline.encode_video,pipeline.generate_from_latents
    encoded=[]
    def once(self,video,*args,**kwargs):
        check(not args and not kwargs and not restored and not stats["windows"], "Unexpected VAE call")
        start=time.monotonic()
        if encoded:
            owner,prior,latent=encoded.pop()
            check(owner is self and identical(torch,prior,video),"Source and condition differ")
            stats["vae_hits"]+=1
            result=latent.clone()
        else:
            check(not stats["vae_calls"],"Unexpected additional video")
            original=video.clone()
            result=encode(self,video)
            encoded.append((self,original,result))
            stats["vae_calls"]+=1
        torch.cuda.synchronize()
        stats["vae_wall_s"].append(time.monotonic()-start)
        return result

    def run(self,source,condition,offset,*,config):
        check(stats["windows"]==0 and config.num_inference_steps==steps and config.seed==0
              and offset==0. and identical(torch,source,condition) and not encoded,
              "Unsupported window or unequal inputs")
        stats["windows"]+=1
        with cached_attention(self.model,torch,stats,steps):
            return generate(self,source,condition,offset,config=config)
    try:
        pipeline.encode_video=once
        pipeline.generate_from_latents=run
        yield stats
        check(stats["windows"]==1 and stats["vae_calls"]==stats["vae_hits"]==int(not restored),
              "Missing or repeated generation")
    finally:
        pipeline.encode_video=encode
        pipeline.generate_from_latents=generate
        encoded.clear()
