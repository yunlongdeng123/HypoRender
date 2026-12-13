"""Apply the official Qwen Image 2.1 editor to same-frame native A20 RGBA images."""
import argparse
import hashlib
import inspect
import json
import time
from pathlib import Path

import accelerate
import diffusers
import torch
import transformers
from diffusers import QwenImage21Pipeline
from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-root", type=Path)
    parser.add_argument("--frames", nargs="+", default=["raw038", "raw119", "raw134", "raw170"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--cap-gib", type=float, default=19)
    parser.add_argument("--stream", action="store_true", help="Prefetch DiT blocks from a CPU backing store")
    parser.add_argument("--resident-denoise",action="store_true")
    args = parser.parse_args()
    if args.batch_root:
        root = args.batch_root
        jobs = [(root / "model_inputs" / f"{name}.png", root / "prompts" / name / "prompt.json",
                 root / "edited" / f"{name}.png") for name in args.frames]
    elif args.image and args.prompt_file and args.output:
        jobs = [(args.image, args.prompt_file, args.output)]
    else:
        parser.error("Provide --batch-root or --image, --prompt-file and --output together.")
    return args, jobs


def denoise_residency(pipe, cuda):
    """The VAE is needed before and after the DiT loop. Exchange their placement at the boundaries."""
    def before_first_step(module, _):
        hook.remove()
        pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        module.to(cuda)

    def after_step(pipeline, index, timestep, values):
        if index + 1 == len(pipeline.scheduler.timesteps):
            pipeline.transformer.to("cpu")
            torch.cuda.empty_cache()
            pipeline.vae.to(cuda)
        return values

    hook = pipe.transformer.register_forward_pre_hook(before_first_step)
    return {"callback_on_step_end": after_step}


def main():
    args, jobs = arguments()
    download = json.loads(args.model_receipt.read_text(encoding="utf8"))
    if not download["complete"]:
        raise ValueError("Incomplete model download")
    cuda = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(cuda).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.cap_gib * 2**30 / total))
    pipe = None
    for image_path, pe_path, dest in jobs:
        pe = json.loads(pe_path.read_text(encoding="utf-8"))
        if pe["image_sha256"] != sha(image_path) or not pe["rewritten_prompt"].strip():
            raise ValueError(f"PE input or prompt mismatch: {pe_path}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        record_path = dest.with_suffix(".json")
        with Image.open(image_path) as source:
            rgb = source.copy()
            if rgb.mode != "RGBA":
                raise ValueError("RGBA input required")
        record = dict(input_sha256=pe["image_sha256"], pe_receipt_sha256=sha(pe_path),
                      input_prompt=pe["input_prompt"], prompt=pe["rewritten_prompt"],
                      model=download["repo"], revision=download["revision"], seed=args.seed,
                      input_path=str(image_path), input_mode=rgb.mode, input_alpha_extrema=rgb.getchannel("A").getextrema(), size=list(rgb.size), output_path=str(dest),
                      runtime=dict(torch=str(torch.__version__), diffusers=diffusers.__version__,
                                   transformers=transformers.__version__, accelerate=accelerate.__version__))
        if dest.exists() and record_path.exists():
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            if all(previous.get(k) == v for k, v in record.items()) and previous["output_sha256"] == sha(dest):
                print("VERIFIED EXISTING", dest, flush=True)
                continue
            raise ValueError(f"Conflicting result {dest}")
        if any(n % 32 for n in rgb.size):
            raise ValueError(f"Qwen requires both output dimensions divisible by 32: {rgb.size}")
        if pipe is None:
            pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True)
            accelerate.cpu_offload(pipe.text_encoder, cuda, offload_buffers=True)
            if not args.resident_denoise:
                pipe.transformer.enable_group_offload(onload_device=cuda, offload_type="block_level",
                                                      num_blocks_per_group=1 if args.stream else 4,
                                                      use_stream=args.stream, record_stream=args.stream,
                                                      non_blocking=args.stream, low_cpu_mem_usage=args.stream)
            pipe.vae.to(cuda)
            # Inspect the actual VAE condition tensor, leaving all tensor values unchanged.
            observed = []
            original_preprocess = pipe.image_processor.preprocess
            def observed_preprocess(*positional, **keywords):
                tensor = original_preprocess(*positional, **keywords)
                if tensor.shape[1] != 4:
                    raise ValueError(f"Expected a 4-channel RGBA condition: {tensor.shape}")
                alpha = tensor[:, 3]
                observed.append(dict(shape=list(tensor.shape), alpha_min=float(alpha.min()),
                                     alpha_max=float(alpha.max()),
                                     alpha_negative_fraction=float((alpha<0).float().mean())))
                return tensor
            pipe.image_processor.preprocess = observed_preprocess
            print("MODEL_READY", pipe._execution_device, flush=True)
        defaults = inspect.signature(type(pipe).__call__).parameters
        record.update(pipeline=type(pipe).__name__, recipe="installed pipeline call defaults",
                      defaults={k: defaults[k].default for k in
                                ("num_inference_steps", "true_cfg_scale", "negative_prompt",
                                 "output_resolution", "use_kv_cache", "sigmas")},
                      scheduler=dict(pipe.scheduler.config), scheduler_class=type(pipe.scheduler).__name__,
                      sample_sigmas=pipe.config.sample_sigmas, gpu_cap_gib=args.cap_gib,
                      offload=("accelerate text encoder, streamed DiT blocks, transient pinned CPU buffers, GPU VAE"
                               if args.stream else "accelerate text encoder, transformer groups of 4, full GPU VAE"))
        print("EDITING", image_path.name, flush=True)
        placement_kwargs = {}
        if args.resident_denoise:
            record["offload"] = "accelerate text encoder, resident DiT only during sampling, full-frame GPU VAE"
            placement_kwargs = denoise_residency(pipe, cuda)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        observed.clear()
        with torch.inference_mode():
            result = pipe(prompt=pe["rewritten_prompt"], image=rgb, width=rgb.width, height=rgb.height,
                          generator=torch.Generator(cuda).manual_seed(args.seed), **placement_kwargs).images[0]
        if result.size != rgb.size:
            raise ValueError(f"Editor returned {result.size} for {rgb.size}")
        temporary = dest.with_suffix(".tmp")
        result.save(temporary, format="PNG")
        temporary.replace(dest)
        record.update(condition_vae_rgba=observed, output_sha256=sha(dest), output_mode=result.mode, output_extrema=result.getextrema(),
                      seconds=time.monotonic()-start, num_steps=len(pipe.scheduler.timesteps),
                      timesteps=pipe.scheduler.timesteps.detach().cpu().tolist(),
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        temporary = record_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        temporary.replace(record_path)
        print("DONE", dest, flush=True)


if __name__ == "__main__":
    main()
