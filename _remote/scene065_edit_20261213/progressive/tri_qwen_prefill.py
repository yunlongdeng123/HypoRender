"""Sequential multimodal prefill for the frozen static-C Qwen Image 2.1 runner.

Same CLI and PYTHONPATH as tri_qwen_resident.py. TRI_RESIDENT_LOG records each
prediction. TRI_PREFILL_LOG defaults to prefill.jsonl in the same directory.
The text encoder is placed on CUDA once before the worker installs its normal
CPU offload hooks. Each scheduled job owns exactly one private CPU tuple.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

import tri_qwen_resident as resident

MODE = "sequential_vl_prefill_resident_dit_vae"
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def rgba(image):
    require(image.mode == "RGBA", "Expected full four-channel Qwen vision input")
    return dict(size=list(image.size), mode=image.mode, sha256=hashlib.sha256(image.tobytes()).hexdigest())


def encode_identity(kwargs):
    """Hash every supplied argument of the actual bound encode_prompt call."""
    require(set(kwargs) == {"prompt", "image", "prompt_embeds", "prompt_embeds_mask",
                            "num_images_per_prompt", "device"} and
            kwargs["prompt_embeds"] is kwargs["prompt_embeds_mask"] is None,
            "Unexpected encode_prompt arguments")
    args = dict(kwargs, device=str(kwargs["device"]), image=[rgba(img) for img in kwargs["image"]])
    return digest(args)


def tensor_info(values, torch):
    info = []
    for t in values:
        if t is None:
            info.append(None)
            continue
        require(t.device.type == "cpu", "Embeddings must be held on CPU")
        flat = t.detach().contiguous().view(torch.uint8).numpy()
        info.append(dict(dtype=str(t.dtype), shape=list(t.shape), stride=list(t.stride()),
                         sha256=hashlib.sha256(flat.tobytes()).hexdigest(), bytes=flat.nbytes))
    return info


def pending(ctx):
    """Respect the frozen runner's ordered skip-existing and --limit contract."""
    root, jobs = ctx["root"], []
    for job in ctx["jobs"]:
        dest = root / job["output"]
        marker = dest.with_suffix(".json")
        if dest.exists() or marker.exists():
            require(dest.is_file() and marker.is_file(), "Incomplete existing prediction")
            continue
        require(job["group"] == "C" and job["layer"] == "static" and job["bypass"] is None,
                "Only static group C supports this prefill path")
        jobs.append(job)
        if len(jobs) == ctx["limit"]:
            break
    require(jobs and jobs[0] == ctx["job"] and len({j["output"] for j in jobs}) == len(jobs),
            "Pending inputs do not match the current frozen call")
    return jobs


def prefill_inputs(official, pipe, root, manifest, job, device, calculate_dimensions):
    # Mirror just pipeline_qwenimage21.py:657-669 and :689-696. During inference
    # validate the actual arguments again before returning the CPU copy.
    call = official.conditions(root, manifest, job)
    ordered = call["ordered_images"]
    require([v["role"] for v in ordered] == ["current_geometry", "fixed_appearance"]
            and not call["history_candidates"], "Expected only the current geometry and fixed reference")
    sampling = call["sampling"]
    require(sampling["true_cfg_scale"] == 1 and sampling["negative_prompt"] is None
            and sampling.get("num_images_per_prompt", 1) == 1, "Expected a single conditional prompt")
    images = official.load_conditions(root, call)
    call["actual_image_metadata"] = [official.image_info(root / item["path"]) for item in ordered]
    size = sampling["output_resolution"]
    inputs, originals = [], []
    for img in images:
        image = img if img.mode == "RGBA" else img.convert("RGBA")
        originals.append(rgba(image))
        width, height, _ = calculate_dimensions(size * size, image.width / image.height)
        inputs.append(pipe.image_processor.resize(image, width=width, height=height))
    kwargs = dict(image=inputs, prompt=call["prompt"], prompt_embeds=None, prompt_embeds_mask=None,
                  device=device, num_images_per_prompt=1)
    trace = dict(call_sha256=digest(call), prompt_sha256=digest(call["prompt"]),
                 original_rgba=originals, processed_rgba=[rgba(im) for im in inputs],
                 encode_kwargs_sha256=encode_identity(kwargs))
    return kwargs, trace


def append(log, snapshot):
    with log.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


class Prefill(resident.Resident):
    def __init__(self, official, offload):
        super().__init__()
        self.official = official
        self.offload = offload
        self.pending_embeddings = {}
        self.prepared = self.used = 0
        self.load_seconds = self.unload_seconds = 0.
        self.vl = None

    def intercept(self, model, execution_device=None, *args, **kwargs):
        # Intercept the single explicit cpu_offload in the audited official run.
        # Unrelated Accelerate calls are left alone.
        caller = sys._getframe(1)
        if caller.f_code is self.official.run.__code__:
            ctx = caller.f_locals
            require(ctx["pipe"].text_encoder is model and not self.prepared,
                    "Unexpected text encoder or repeated prefill")
            self.prepare(ctx, execution_device)
        return self.offload(model, execution_device, *args, **kwargs)

    def prepare(self, ctx, cuda):
        pipe, torch, root = ctx["pipe"], ctx["torch"], ctx["root"]
        calculate = importlib.import_module(type(pipe).__module__).calculate_dimensions
        jobs = pending(ctx)
        memory = Path(os.environ.get("TRI_RESIDENT_LOG") or root / "tri_resident.jsonl")
        log = Path(os.environ.get("TRI_PREFILL_LOG") or memory.with_name("prefill.jsonl"))
        require(memory.resolve() != log.resolve(), "Use distinct prefill and prediction logs")
        log.parent.mkdir(parents=True, exist_ok=True)
        api = torch.cuda
        cap = min(27., float(ctx["cap_gib"]))
        total = api.get_device_properties(cuda).total_memory
        api.set_per_process_memory_fraction(min(1., cap * resident.GIB / total), cuda)
        self.vl = pipe.text_encoder
        require(not self.vl.training, "Expected the released inference-mode encoder")
        api.synchronize(cuda)
        t0 = time.monotonic()
        self.vl.to(cuda)
        api.synchronize(cuda)
        self.load_seconds = time.monotonic() - t0
        try:
            for position, job in enumerate(jobs):
                api.reset_peak_memory_stats(cuda)
                start = time.monotonic()
                params, trace = prefill_inputs(self.official, pipe, root, ctx["manifest"], job, cuda, calculate)
                if position == 0:
                    require(trace["call_sha256"] == digest(ctx["call"]), "First call mismatch")
                key = str((root / job["output"]).with_suffix(".json"))
                require(key not in self.pending_embeddings, "Duplicate output key")
                cpu_rng, gpu_rng = torch.get_rng_state(), api.get_rng_state(cuda)
                api.synchronize(cuda)
                encoding_started = time.monotonic()
                with torch.inference_mode():
                    values = pipe.encode_prompt(**params)
                    require(len(values) == 3 and values[0] is not None and values[2] is not None
                            and values[0].shape[0] == 1, "Wrong multimodal output tuple")
                    stored = tuple(None if t is None else t.detach().to("cpu", copy=True) for t in values)
                    require(all(t is None or (t.dtype == u.dtype and t.shape == u.shape and
                                               t.stride() == u.stride()) for t, u in zip(values, stored)),
                            "Original multimodal layout changed on CPU")
                    del values
                api.synchronize(cuda)
                encoding_seconds = time.monotonic() - encoding_started
                require(torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, api.get_rng_state(cuda)),
                        "Multimodal prefill consumed random state")
                info = tensor_info(stored, torch)
                require(api.max_memory_reserved(cuda) <= cap * resident.GIB, "Text encoder exceeded memory cap")
                row = dict(trace, status="prefilled", mode=MODE, script_sha256=SCRIPT_SHA,
                           resident_sha256=resident.SCRIPT_SHA, pid=os.getpid(), index=position,
                           camera=job.get("new_source_binding", {}).get("camera"), raw=job["raw"],
                           layer=job["layer"], record=key, tensors=info, rng_unchanged=True,
                           encoder_seconds=encoding_seconds, seconds=time.monotonic()-start,
                           load_seconds=self.load_seconds if not position else 0.,
                           peak_allocated_gib=api.max_memory_allocated(cuda)/resident.GIB,
                           peak_reserved_gib=api.max_memory_reserved(cuda)/resident.GIB)
                self.pending_embeddings[key] = (row, stored)
                self.prepared += 1
                append(log, row)
                print("PREFILLED", self.prepared, len(jobs), job["raw"], round(row["seconds"], 3), flush=True)
        finally:
            unload = time.monotonic()
            self.vl.to("cpu")
            api.synchronize(cuda)
            api.empty_cache()
            self.unload_seconds = time.monotonic() - unload

    def attach(self, pipe, cuda, torch):
        require(self.prepared and pipe.text_encoder is self.vl and pipe._execution_device == cuda,
                "Wrong pipeline or device after text prefill")
        super().attach(pipe, cuda, torch)
        self._wrap(pipe, "encode_prompt", self.fetch)

    def fetch(self, **kwargs):
        f = self.frame
        key = str(f.record)
        require(key in self.pending_embeddings, "No unused prefill for "+key)
        row, stored = self.pending_embeddings.pop(key)
        started = self.official.read(f.attempt)
        require(started["status"] == "started" and digest(started["effective_call"]) == row["call_sha256"]
                and row["raw"] == f.stats["raw"] and row["camera"] == f.stats["camera"]
                and row["index"] == self.used and kwargs["device"] == f.cuda,
                "Pending frame or arguments changed")
        require(encode_identity(kwargs) == row["encode_kwargs_sha256"]
                and digest(kwargs["prompt"]) == row["prompt_sha256"], "RGBA or prompt mismatch")
        require(tensor_info(stored, f.torch) == row["tensors"], "Stored embeddings changed")
        outputs = tuple(None if t is None else t.to(f.cuda, copy=True) for t in stored)
        require(all(t is None or (t.dtype == u.dtype and t.shape == u.shape and t.stride() == u.stride())
                    for t, u in zip(stored, outputs)), "Embedding layout changed")
        f.stats.update(mode=MODE, script_sha256=SCRIPT_SHA, resident_sha256=resident.SCRIPT_SHA,
                       prefill_hits=1, prefill_seconds=row["seconds"],
                       prefill_peak_reserved_gib=row["peak_reserved_gib"],
                       prefill_peak_allocated_gib=row["peak_allocated_gib"],
                       prefill_sha256=digest(row), prefill_call_sha256=row["call_sha256"],
                       prefill_load_seconds=self.load_seconds if self.used == 0 else 0.,
                       prefill_unload_seconds=self.unload_seconds if self.used == 0 else 0.)
        self.used += 1
        return outputs


def main(argv=None):
    from motion_proj.worldsim_v9 import reference_inference as official
    args = list(sys.argv[1:] if argv is None else argv)
    if any(arg in args for arg in ("--dry-run", "--help", "-h")):
        return official.main(args)
    import accelerate
    session = Prefill(official, accelerate.cpu_offload)
    previous = official.denoise_residency
    accelerate.cpu_offload = session.intercept
    official.denoise_residency = session.denoise_residency
    try:
        status = official.main(args)
        require(session.used == session.prepared and not session.pending_embeddings, "Unconsumed prefill")
        return status
    finally:
        accelerate.cpu_offload = session.offload
        official.denoise_residency = previous
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
