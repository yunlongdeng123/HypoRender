"""Optional profiler and resident Qwen gate for a3. Never runs alongside sampling."""
from pathlib import Path
import subprocess
import time
from a3_reference import gpu_queue as q, save
from tri_a3_audit import read, sha, require

HERE=Path(__file__).resolve().parent
SCRIPTS=("tri_qwen_speed.py","tri_qwen_resident.py","tri_speed_plan.py","tri_cache_probe.py",
         "tri_gpu_cache.py","tri_batch_bench.py")


def selection(work):
    path=work/"engineering.json"
    if not path.is_file():
        return {}
    plan=read(path)
    require(plan["scripts"]=={s:sha(HERE/s) for s in SCRIPTS} and plan["resident"] is True
            and plan["root"]==str(work) and work.resolve().parent.name=="delete_a3_full01"
            and plan["order"]==["batch","cache"],"Unexpected GPU acceleration plan")
    return dict(plan,plan_sha256=sha(path))


def arm(work):
    require(not (work/"engineering.json").exists() and not (work/"binding.json").exists(),
            "Only arm a fresh a3 job")
    save(work/"engineering.json",dict(root=str(work),scripts={s:sha(HERE/s) for s in SCRIPTS},
                                     resident=True,order=["batch","cache"]))
    return selection(work)


def preflight(work):
    plan=selection(work)
    if not plan:
        return
    for name,script,args in [
        ("batch","tri_batch_bench.py",["--run","--out","logs/tri_batch_bench01.json"]),
        ("cache","tri_cache_probe.py",["run","logs/tri_cache01"])]:
        marker=work/(name+"_probe.json")
        if marker.exists():
            require(read(marker)["plan"]==plan["plan_sha256"],"Different plan")
            continue
        log=work/(name+"_"+str(time.time_ns())+".log")
        start=time.time()
        print("GPU engineering check",name,log,flush=True)
        with log.open("xb") as file:
            proc=subprocess.run([q.RECAM,"-Bu",script,*args],cwd=HERE,env=q.env(q.RECAM),stdout=file,
                                stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        # A probe is not a production dependency. Only validated caches can be selected.
        save(marker,dict(plan=plan["plan_sha256"],returncode=proc.returncode,
                         wall_s=time.time()-start,log=str(log),log_sha256=sha(log)))
        print("GPU engineering return",name,proc.returncode,flush=True)
