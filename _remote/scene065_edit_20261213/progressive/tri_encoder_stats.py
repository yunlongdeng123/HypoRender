"""Measure one real encoder call with no denoising or change to production inputs."""
import cProfile
import faulthandler
import json
import os
from pathlib import Path
import pstats
import sys
import time


def worker():
    from motion_proj.worldsim_v9 import reference_inference as official
    import accelerate
    import tri_qwen_prefill as candidate
    log=Path(os.environ["TRI_RESIDENT_LOG"]).parent
    class Complete(Exception):
        pass
    prev=accelerate.cpu_offload
    def trace(model,execution_device=None,*args,**kwargs):
        if sys._getframe(1).f_code is not official.run.__code__:
            return prev(model,execution_device,*args,**kwargs)
        ctx=sys._getframe(1).f_locals
        torch=ctx["torch"]
        pipe=ctx["pipe"]
        marks=[]
        def mark(key):
            torch.cuda.synchronize()
            marks.append((key,time.monotonic()))
            print(key,round(marks[-1][1]-marks[0][1],4),flush=True)
        for name,mod in model.named_modules():
            if name in ("model.visual","model.visual.patch_embed","model.language_model",
                        "model.language_model.layers.0","model.language_model.layers.35",
                        "model.visual.blocks.0","model.visual.blocks.31","lm_head"):
                mod.register_forward_pre_hook(lambda mod,args,n=name:mark(n+".start"))
                mod.register_forward_hook(lambda mod,args,output,n=name:mark(n+".end"))
        profiler=cProfile.Profile()
        faulthandler.dump_traceback_later(12,repeat=True)
        try:
            mark("start")
            profiler.enable()
            candidate.Prefill(official,prev).prepare(ctx,execution_device)
            profiler.disable()
            mark("end")
        finally:
            faulthandler.cancel_dump_traceback_later()
            pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(18)
            pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(24)
        (log/"stages.json").write_text(json.dumps(marks))
        (log/"memory.jsonl").write_text(json.dumps(dict(diagnostic=True,encoder_only=True))+"\n")
        raise Complete
    accelerate.cpu_offload=trace
    try:
        official.main()
    except Complete:
        return
    finally:
        accelerate.cpu_offload=prev
    raise ValueError("No encoder call")


def main(work):
    from tri_text_gate import speed, q, gpu_queue, read, require, flow, save
    source=work/"formal/front"
    out=work/"text_benchmark/profile"
    out.mkdir()
    m=read(source/"manifest.json")
    j,=[j for j in m["jobs"] if j["raw"]==70]
    for f in [j["primary"],"fixed_road.png"]:
        flow.copy_once(source/f,out/f,True)
    save(out/"manifest.json",dict(m,jobs=[j]))
    save(out/"prepared.json",dict(profiling=True))
    speed.DRIVER=Path(__file__).resolve()
    with (q.R/"queue/gpu.lock").open("rb") as lease:
        gpu_queue.lock(lease)
        require(gpu_queue.device(idle=True)==read(work/"text_benchmark/identity.json")["hardware"],"Wrong card")
        speed.invoke(out,1,out/"profile")


if __name__=="__main__":
    if sys.argv[1]=="profile":
        main(Path(sys.argv[2]).resolve(strict=True))
    elif "--dry-run" in sys.argv:
        from motion_proj.worldsim_v9 import reference_inference as official
        raise SystemExit(official.main())
    else:
        worker()
