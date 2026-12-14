"""Process-local residency wrapper for the released Qwen Image 2.1 runner.

Use the reference_inference command line, model, runtime and PYTHONPATH.
TRI_RESIDENT_LOG selects a JSONL sidecar. The official runner owns all of the
normal prediction files, call verification, model loading and CUDA RNG seeds.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time


MODE = "resident_dit_vae_fixed_second_vae"
GIB = 1 << 30
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _rng_state(generator):
    generators = generator if isinstance(generator, (tuple, list)) else (generator,)
    return tuple(g.get_state().cpu().numpy().tobytes() for g in generators)


class FixedVAE:
    """One deterministic second-image VAE result per initialized model."""

    def __init__(self, torch):
        self.torch = torch
        self.key = self.input = self.output = None

    def encode(self, key, image, generator, original):
        if key is None or generator is None:
            return original(image, generator), None
        torch = self.torch
        before = _rng_state(generator)
        # Compare the bytes of the actual tensor after resize, RGBA conversion,
        # dtype conversion and transfer, including alpha and signed zeros.
        x = image.detach().contiguous().view(torch.uint8)
        signature = (key, tuple(image.shape), image.dtype, image.device, tuple(image.stride()))
        hit = self.key == signature and torch.equal(x, self.input)
        if hit:
            result = self.output.clone()
        else:
            saved = x.clone()
            result = original(image, generator)
        if _rng_state(generator) != before:
            raise RuntimeError("Fixed-reference VAE consumed generator state")
        if not hit:
            self.key, self.input, self.output = signature, saved, result.detach().clone()
        return result, hit


class Frame:
    """Take completed wall and stream event timings only at stage boundaries."""

    def __init__(self, context, cuda, torch):
        self.torch, self.cuda = torch, cuda
        job, call = context["job"], context["call"]
        binding = job.get("new_source_binding", {})
        self.record = Path(context["record_path"])
        self.attempt = Path(context["attempt"])
        self.start = context["started"]
        self.log = Path(os.environ.get("TRI_RESIDENT_LOG") or context["root"] / "tri_resident.jsonl")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        images = call["ordered_images"]
        self.fixed_key = None
        if (job["group"] == "C" and len(images) == 2 and
                [i["role"] for i in images] == ["current_geometry", "fixed_appearance"]):
            self.fixed_key = (job["layer"], images[1]["path"], binding.get("fixed_reference_sha256"))
        self.n_images = self.n_forwards = self.n_steps = 0
        self.kv = {}
        self.stats = dict(mode=MODE, script_sha256=SCRIPT_SHA, pid=os.getpid(),
                          camera=binding.get("camera"), raw=job["raw"], layer=job["layer"],
                          group=job["group"], record=str(self.record), attempt=str(self.attempt),
                          cap_gib=min(27., float(context["cap_gib"])),
                          cache_hits=0, cache_misses=0, kv_released_bytes=0, stages={})
        self.prev = None
        self.stage = None
        self.peak_allocated = self.peak_reserved = 0

    def switch(self, next_stage):
        device, api = self.cuda, self.torch.cuda
        event = api.Event(enable_timing=True)
        event.record(api.current_stream(device))
        event.synchronize()
        now = time.monotonic()
        self.peak_allocated = max(self.peak_allocated, api.max_memory_allocated(device))
        self.peak_reserved = max(self.peak_reserved, api.max_memory_reserved(device))
        if self.prev is not None:
            old, earlier = self.prev
            self.stats["stages"][self.stage] = dict(
                seconds=now-earlier, cuda_event_seconds=old.elapsed_time(event)/1000.,
                allocated_bytes=api.memory_allocated(device), reserved_bytes=api.memory_reserved(device),
                peak_allocated_so_far=self.peak_allocated, peak_reserved_so_far=self.peak_reserved)
        self.stage, self.prev = next_stage, (event, now)

    def release_prefix(self):
        # This is called only after the scheduler consumes the final prediction.
        # The released pipeline retains the local cache object through VAE decode.
        total = 0
        for cache in self.kv.values():
            for layer in cache.layer_caches:
                for key in ("k", "v"):
                    tensor = getattr(layer, key)
                    if tensor is not None:
                        total += tensor.numel() * tensor.element_size()
                        setattr(layer, key, None)
        self.kv.clear()
        self.stats["kv_released_bytes"] = total

    def append(self):
        # The official worker has written its receipt by the next invocation
        # or by exit. Read the untouched receipt, including its full-call peaks.
        data = self.stats
        path = self.record if self.record.exists() else self.attempt
        if path.exists():
            payload = path.read_bytes()
            completed = json.loads(payload)
            data.update(receipt_sha256=hashlib.sha256(payload).hexdigest())
        else:
            completed = {}
        data.update(status=completed.get("status", "incomplete"),
                    seconds=completed.get("seconds", time.monotonic()-self.start),
                    peak_allocated_gib=completed.get("peak_allocated_gib", self.peak_allocated/GIB),
                    peak_reserved_gib=completed.get("peak_reserved_gib", self.peak_reserved/GIB),
                    vae_inputs=self.n_images, transformer_forwards=self.n_forwards, steps=self.n_steps)
        if "error" in completed:
            data["error"] = completed["error"]
        with self.log.open("a", encoding="utf8") as out:
            out.write(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
        if data["peak_reserved_gib"] > data["cap_gib"]:
            raise RuntimeError("Resident Qwen exceeded its allocator cap")


class Resident:
    def __init__(self):
        self.pipe = self.frame = self.fixed = None
        self.hooks = []
        self.restore = []

    def _wrap(self, instance, name, method):
        self.restore.append((instance, name, name in vars(instance), getattr(instance, name)))
        setattr(instance, name, method)

    def attach(self, pipe, cuda, torch):
        self.pipe = pipe
        self.fixed = FixedVAE(torch)
        # The caller has already installed accelerate.cpu_offload for the VL
        # model and placed the VAE on CUDA. Never move the whole pipeline.
        pipe.transformer.to(cuda)
        pipe.vae.to(cuda)
        encode, decode = pipe._encode_vae_image, pipe.vae.decode

        def encode_one(image, generator):
            f = self.frame
            f.n_images += 1
            f.switch("vae_input_"+str(f.n_images))
            key = f.fixed_key if f.n_images == 2 else None
            value, hit = self.fixed.encode(key, image, generator, encode)
            if hit is not None:
                f.stats["cache_hits" if hit else "cache_misses"] += 1
            f.switch("after_input_"+str(f.n_images))
            return value

        def decode_image(*args, **kwargs):
            self.frame.switch("vae_decode")
            output = decode(*args, **kwargs)
            self.frame.switch(None)
            return output

        def before_text(module, args):
            self.frame.switch("text_encoder_"+str(self.frame.stats.get("text_calls", 0)+1))

        def after_text(module, args, output):
            f = self.frame
            f.stats["text_calls"] = f.stats.get("text_calls", 0)+1
            f.switch("after_text_"+str(f.stats["text_calls"]))

        def before_transformer(module, args, kwargs):
            f = self.frame
            if f.n_forwards == 0:
                f.switch("dit_prefill")
            f.n_forwards += 1
            cache = kwargs.get("kv_cache")
            if cache is not None:
                f.kv[id(cache)] = cache

        self._wrap(pipe, "_encode_vae_image", encode_one)
        self._wrap(pipe.vae, "decode", decode_image)
        self.hooks.append(pipe.text_encoder.register_forward_pre_hook(before_text))
        self.hooks.append(pipe.text_encoder.register_forward_hook(after_text))
        self.hooks.append(pipe.transformer.register_forward_pre_hook(before_transformer, with_kwargs=True))

    def after_step(self, pipeline, index, timestep, values):
        f = self.frame
        f.n_steps += 1
        if index+1 == len(pipeline.scheduler.timesteps):
            f.switch("release_prefix")
            f.release_prefix()
            f.switch("before_decode")
        elif index == 0:
            f.switch("dit_cached_steps")
        return values

    def flush(self):
        if self.frame is not None:
            ended, self.frame = self.frame, None
            ended.append()

    def denoise_residency(self, pipe, cuda, torch):
        self.flush()
        # This pinned runner's callback takes no job argument. Extract only its
        # current call identity for the log, never retain a frame or its inputs.
        self.frame = Frame(sys._getframe(1).f_locals, cuda, torch)
        if self.pipe is None:
            total = torch.cuda.get_device_properties(cuda).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., self.frame.stats["cap_gib"]*GIB/total), cuda)
            self.frame.switch("placement")
            self.attach(pipe, cuda, torch)
        elif pipe is not self.pipe:
            raise RuntimeError("Unexpected pipeline replacement inside resident run")
        self.frame.switch("preprocess")
        return {"callback_on_step_end": self.after_step}

    def close(self):
        for hook in self.hooks:
            hook.remove()
        for obj, name, local, value in reversed(self.restore):
            if local:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self.flush()


def main(argv=None):
    from motion_proj.worldsim_v9 import reference_inference as official
    session = Resident()
    previous = official.denoise_residency
    official.denoise_residency = session.denoise_residency
    try:
        return official.main(argv)
    finally:
        official.denoise_residency = previous
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
