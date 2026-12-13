"""运行有序多图条件；模型与 PE 冻结，原始预测在后处理前落盘。"""
from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path

from .reference_probe import conditions, image_info, load_conditions, read, write


def denoise_residency(pipe, cuda, torch):
    """沿用已执行入口的 VAE / DiT 分阶段驻留。"""
    def before(module, _):
        hook.remove()
        pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        module.to(cuda)

    def after(pipeline, index, timestep, values):
        if index + 1 == len(pipeline.scheduler.timesteps):
            pipeline.transformer.to("cpu")
            torch.cuda.empty_cache()
            pipeline.vae.to(cuda)
        return values

    hook = pipe.transformer.register_forward_pre_hook(before)
    return {"callback_on_step_end": after}


def run(root, group, limit, model=None, model_receipt=None, cap_gib=27, dry_run=False):
    root = Path(root).resolve()
    manifest = read(root / "manifest.json")
    jobs = [job for job in manifest["jobs"] if job["group"] == group and job["bypass"] is None]
    calls, pipe = [], None
    for job in jobs:
        dest = root / job["output"]
        record_path = dest.with_suffix(".json")
        call = conditions(root, manifest, job)
        images = load_conditions(root, call)
        call["actual_image_metadata"] = [image_info(root / item["path"]) for item in call["ordered_images"]]
        # 已完成的调用必须对应同一最终文本、图像顺序、历史选择和采样设置。
        if dest.exists() or record_path.exists():
            if not (dest.is_file() and record_path.is_file()):
                raise ValueError(f"不完整输出需先保留排查：{dest}")
            previous = read(record_path)
            if previous.get("status") != "prediction_complete" or previous.get("effective_call") != call:
                raise ValueError(f"已有输出与当前调用不一致：{dest}")
            continue
        if len(calls) >= limit:
            break
        if dry_run:
            calls.append(call)
            continue
        if manifest.get("reuse_identical_C") and group == "D" and call.get("history_fallback_to_C"):
            from .history_probe_runtime import reuse_C, complete_pairs
            reuse_C(root, manifest, job, call)
            if manifest.get("compose_after_prediction"):complete_pairs(root, group)
            continue
        # GPU 依赖延迟导入；CPU 的协议准备与 dry-run 不要求安装 torch。
        if pipe is None:
            import accelerate
            import diffusers
            import torch
            import transformers
            from diffusers import QwenImage21Pipeline

            receipt = read(model_receipt)
            recipe = manifest["model_recipe"]
            if not receipt.get("complete") or (receipt.get("repo"), receipt.get("revision")) != (recipe["model"], recipe["revision"]):
                raise ValueError("模型收据与冻结配方不一致")
            actual_runtime = {"torch": str(torch.__version__), "diffusers": diffusers.__version__,
                              "transformers": transformers.__version__, "accelerate": accelerate.__version__}
            if actual_runtime != recipe["runtime"]:
                raise ValueError(f"GPU 环境需使用冻结配方：{recipe['runtime']}，实际为 {actual_runtime}")
            cuda = torch.device("cuda:0")
            total = torch.cuda.get_device_properties(cuda).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gib * 2**30 / total))
            pipe = QwenImage21Pipeline.from_pretrained(model, torch_dtype=torch.bfloat16, local_files_only=True)
            accelerate.cpu_offload(pipe.text_encoder, cuda, offload_buffers=True)
            pipe.vae.to(cuda)
            if pipe._execution_device != cuda:
                raise ValueError("无法确认实际 CUDA 执行设备")
            observed = []
            original = pipe.image_processor.preprocess

            def observed_preprocess(*args, **kwargs):
                tensor = original(*args, **kwargs)
                if tensor.shape[1] != 4:
                    raise ValueError(f"条件 VAE 未收到四通道：{tensor.shape}")
                observed.append({"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                 "alpha_min": float(tensor[:, 3].min()), "alpha_max": float(tensor[:, 3].max())})
                return tensor

            pipe.image_processor.preprocess = observed_preprocess
            runtime = {"versions": actual_runtime, "pipeline": type(pipe).__name__,
                       "scheduler": dict(pipe.scheduler.config), "sample_sigmas": pipe.config.sample_sigmas,
                       "pipeline_signature": str(inspect.signature(type(pipe).__call__)),
                       "placement": "text CPU offload; resident DiT during denoising; GPU VAE", "gpu_cap_gib": cap_gib}
        started = time.monotonic()
        attempt = root / f"attempts/{time.time_ns()}_{group}_{job['layer']}_{job['raw']:03d}.json"
        write(attempt, {"status": "started", "effective_call": call, "runtime": runtime})
        try:
            observed.clear()
            torch.cuda.reset_peak_memory_stats()
            placement_kwargs = denoise_residency(pipe, cuda, torch)
            with torch.inference_mode():
                result = pipe(prompt=call["prompt"], image=images, width=images[0].width, height=images[0].height,
                              num_inference_steps=call["num_inference_steps"],
                              generator=torch.Generator(cuda).manual_seed(call["seed"]),
                              **call["sampling"], **placement_kwargs).images[0]
            if result.size != images[0].size or (job["layer"] == "a20" and result.mode != "RGBA"):
                raise ValueError(f"输出尺寸或 RGBA 模式不匹配：{result.size}, {result.mode}")
            steps = len(pipe.scheduler.timesteps)
            if steps != manifest["num_inference_steps"]:
                raise ValueError(f"实际去噪步数 {steps} 与合同不同")
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix(".tmp")
            result.save(temporary, format="PNG")
            record = {"status": "prediction_complete", "job": job, "effective_call": call,
                      "raw_prediction_before_postprocessing": True, "runtime": runtime,
                      "condition_vae": observed.copy(), "num_steps": steps,
                      "timesteps": pipe.scheduler.timesteps.detach().cpu().tolist(),
                      "seconds": time.monotonic()-started,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                      "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
                      "semantic_quality": "unreviewed_generated_prediction"}
            temporary.replace(dest)
            write(record_path, record)
            write(attempt, record)
            calls.append(call)
            print(f"DONE {group} {job['layer']} raw{job['raw']:03d}, conditions={len(images)}", flush=True)
        except Exception as error:
            write(attempt, {"status": "failed", "effective_call": call, "runtime": runtime,
                            "seconds": time.monotonic()-started, "error": repr(error)})
            raise
        if manifest.get("compose_after_prediction"):
            from .history_probe_runtime import complete_pairs
            complete_pairs(root, group)
    if dry_run:
        write(root / f"checks/{group}_dry_run.json", {"status": "CPU_CALL_PREVIEW", "gpu_executed": False, "calls": calls})
    return {"group": group, "dry_run": dry_run, "new_calls": len(calls)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--group", choices=list("BCD"), required=True)
    parser.add_argument("--limit", type=int, default=2, help="本次新调用上限；真实 smoke 后再扩大")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-receipt", type=Path)
    parser.add_argument("--cap-gib", type=float, default=27, help="本次 32GB GPU 真实预检使用 27GiB 进程上限")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit 必须为正数")
    if not args.dry_run and (not args.model or not args.model_receipt):
        parser.error("真实推理需要 --model 和 --model-receipt")
    try:
        result = run(args.run, args.group, args.limit, args.model, args.model_receipt, args.cap_gib, args.dry_run)
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.exit(2, f"reference inference: {error}\n")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
