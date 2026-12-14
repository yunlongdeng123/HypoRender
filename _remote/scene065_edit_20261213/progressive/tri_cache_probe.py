"""Real replay of a historical ReCam gate. No production outputs are modified."""
import argparse
import os
from pathlib import Path
import subprocess
import time
import tri_gpu_cache as memory
import tri_run as tr
from tri_run import q, HERE, LEASE, read, sha, save, require


def engine():
    vendor = tr.sampler.c.VENDOR/"src/recamdriving/models"
    pins = {"recamdriving_dit.py":"0032feadc908066a7e5b8ac28edda0bb42053e6bb19d3bb1959c841ba8c89992",
            "attention.py":"ad3c6ab7c9279137fe61e9a748bcdf4fc1449bb09e5917711314f00269e6233b"}
    tr.sampler.vendor_check()
    require(all(sha(vendor/k)==d for k,d in pins.items()),"Unrecognized ReCam blocks")
    return dict(cache=memory.digest(),driver=sha(__file__),blocks=pins)


def origin():
    container=Path("/proc/1/stat").read_text().split()[21]
    base=HERE/"gpu_runs/creep05_full01/tri/front_left"/("boot_"+container)
    pin=read(base/"binding.json")
    require(pin["container"]==container and pin["hardware"]==q.device()
            and pin["code"]==tr.code() and pin["method"]=="native"
            and pin["dependencies"]==read(tr.old.PREP)["dependencies"]
            and pin["checkpoint"]==tr.MODEL and pin["camera"]=="front_left"
            and pin["case"]=="creep05", "Reference binding mismatch")
    require(read(base/"gate.json")==tr.gate(pin,base,False),"Unverified source smoke")
    return base,pin


def sample(pair,out,phase,steps,restore=None):
    backend=engine()
    require(not (out/"complete.json").exists(),"Use fresh probe outputs")
    with memory.installed(steps,restore is not None) as stats:
        result=tr.sampler.run(pair,out,phase,steps,restore)
    require(result["identity"]["steps"]==steps and result["identity"]["pair_sha256"]==sha(pair)
            and result["peak_reserved_bytes"]<29*2**30 and backend==engine(),"Bad accelerated run")
    record=dict(stats,receipt_sha256=sha(out/"complete.json"),pair_sha256=sha(pair),
                engine=backend,peak_reserved_bytes=result["peak_reserved_bytes"])
    save(out/"engine.json",record)
    return result


def child(path,job,fd):
    require(os.path.samestat(os.fstat(fd),LEASE.stat()),"GPU lease lost")
    base,pin=origin()
    require(tr.runtime()["hardware"]==pin["hardware"],"GPU changed")
    start=78 if job=="entry" else 0
    phase,steps=tr.old.policy(job)
    original,ref=tr.validated(pin,start,job,base)
    pair=base/str(start)/"inputs/pair.json"
    out=path/job
    if job=="restore":
        steps=12
    result=sample(pair,out,phase,steps,path/"smoke" if job=="restore" else None)
    import torch
    inputs=[torch.load(x["encoded_latents"]["path"],weights_only=True,map_location="cpu")
            for x in (result,original)]
    require(all(memory.identical(torch,inputs[0][name],inputs[1][name])
              for name in ("source","condition")),"VAE latent differs")
    require(result["identity"]==original["identity"] and result["hardware"]==original["hardware"]
            and len(result["frames"])==121 and all(x["rgb_sha256"]==y["rgb_sha256"]
              for x,y in zip(result["frames"],original["frames"])),"Uncached reference RGB differs")
    stats=read(out/"engine.json")
    line=dict(stage=job,reference_sha256=ref["receipt_sha256"],receipt_sha256=stats["receipt_sha256"],
              stats_sha256=sha(out/"engine.json"),reference_cuda_s=ref["cuda_s"],
              cuda_s=result["real_cuda_sampling_seconds"],peak_bytes=result["peak_reserved_bytes"],
              reference_peak_bytes=original["peak_reserved_bytes"],cache_bytes=stats["cache_bytes"],
              hits=stats["hits"],misses=stats["misses"],vae_hits=stats["vae_hits"],
              reference_wall_s=original["wall_seconds"],wall_s=result["wall_seconds"],rgb_equal=121,
              latent_bit_equal=True,steps=steps)
    save(out/"compare.json",line)
    print("GPU_COMPARE",line,flush=True)


def verify(path):
    base,pin=origin()
    stats=[]
    for job in ("smoke","restore","entry"):
        out=path/job
        line=read(out/"compare.json")
        item=read(out/"engine.json")
        original=base/("78" if job=="entry" else "0")/job/"complete.json"
        a,b=read(out/"complete.json"),read(original)
        steps=1 if job=="entry" else 12
        require(sha(out/"complete.json")==item["receipt_sha256"]==line["receipt_sha256"]
            and sha(out/"engine.json")==line["stats_sha256"] and sha(original)==line["reference_sha256"]
            and a["identity"]==b["identity"] and a["hardware"]==pin["hardware"]
            and item["engine"]==engine() and item["misses"]==30 and item["hits"]==30*(steps-1)
            and steps==a["identity"]["steps"]==len(a["calls"]) and line["latent_bit_equal"]
            and len(a["frames"])==len(b["frames"])==line["rgb_equal"]==121
            and all(x["rgb_sha256"]==y["rgb_sha256"] for x,y in zip(a["frames"],b["frames"]))
            and a["real_cuda_sampling_seconds"]==line["cuda_s"]
            and b["real_cuda_sampling_seconds"]==line["reference_cuda_s"],"Gate comparison changed")
        if job=="restore":
            require(a["cold_restore_all_frame_hashes_equal"] and
                    a["cold_restore_receipt_sha256"]==stats[0]["receipt_sha256"],"Cold restore")
        stats.append(line)
    seconds=sum(r["cuda_s"] for r in stats)
    ratio=sum(r["cuda_s"] for r in stats[:2])/sum(r["reference_cuda_s"] for r in stats[:2])
    require(seconds>=600 and ratio<1 and max(x["peak_bytes"] for x in stats)<29*2**30,"Gate failed")
    return dict(verified=True,engine=engine(),hardware=pin["hardware"],container=pin["container"],
                base_gate_sha256=sha(base/"gate.json"),sampler=tr.code(),steps=25,checks=stats,
                inference_cuda_s=seconds,reference_relative_time=ratio,training_updates=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","child","run","verify"])
    parser.add_argument("path",type=Path)
    parser.add_argument("--job",choices=["smoke","restore","entry"])
    parser.add_argument("--fd",type=int)
    args=parser.parse_args()
    path=args.path.resolve()
    require(path.parent==HERE/"logs" and path.name.startswith("tri_cache"),"Fresh local logs required")
    tr.configure(False)
    if args.action=="child":
        return child(path,args.job,args.fd)
    if args.action=="check":
        print(origin()[0],engine(),flush=True)
        return
    if args.action=="verify":
        require(verify(path)==read(path/"passed.json"),"Different gate")
        return
    path.mkdir(exist_ok=False)
    with LEASE.open("rb") as lease:
        q.lock(lease)
        base,pin=origin()
        require(tr.runtime()["hardware"]==pin["hardware"],"Device mismatch")
        save(path/"start.json",dict(probe=engine(),identity=pin,start=time.time()))
        for job in ("smoke","restore","entry"):
            fd=lease.fileno()
            subprocess.run([q.RECAM,"-Bu",__file__,"child",path,"--job",job,"--fd",str(fd)],
                cwd=HERE,env=q.env(q.RECAM),pass_fds=(fd,),stdin=subprocess.DEVNULL,check=True)
        doc=verify(path)
        save(path/"passed.json",doc)
        print("GPU_CACHE_PASSED",doc["reference_relative_time"],flush=True)


if __name__=="__main__":
    main()
