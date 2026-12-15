"""Read-only timing and reproducibility audit for the paired images."""
from pathlib import Path
from statistics import mean, median
from trial import ROOT, P, ARCHIVE, DRIVER, BATCH, sha, read, check, save, check_archive, profile, check_code

def row(folder,j,p):
    f=folder/j["output"]
    rec=read(f.with_suffix(".json"))
    check(p["receipt_sha256"]==sha(f.with_suffix(".json")) and rec["seconds"]==p["seconds"] and
          p["script_sha256"]==sha(DRIVER) and rec["status"]=="prediction_complete" and
          p["steps"]==p["transformer_forwards"]==rec["num_steps"] and
          p["vae_inputs"]==2 and p["text_calls"]==1 and rec["job"]==j,"Unmatched timing")
    s={k:v["seconds"] for k,v in p["stages"].items()}
    elapsed=p["seconds"]
    stages=dict(encoder=s["text_encoder_1"],denoise=s["dit_prefill"]+s["dit_cached_steps"],
                vae=s["vae_input_1"]+s["vae_input_2"]+s["vae_decode"],placement=s.get("placement",0))
    stages["other"]=elapsed-sum(stages.values())
    check(stages["other"]>0 and p["peak_reserved_gib"]<=27,"Timing bounds")
    return dict(seconds=elapsed,stages=stages,step_count=p["steps"],timesteps=rec["timesteps"],
        peak_reserved_gib=p["peak_reserved_gib"],peak_allocated_gib=p["peak_allocated_gib"],
        cache_hits=p["cache_hits"],cache_misses=p["cache_misses"],vae_images=p["vae_inputs"],
        sha256=sha(f),receipt_sha256=p["receipt_sha256"],cuda_wall_profile=p["stages"])

def aggregate(items):
    a={}
    for k in ("base","turbo"):
        r=[item[k] for item in items]
        s=[p["seconds"] for p in r]
        a[k]=dict(n=len(s),sum_seconds=sum(s),mean_seconds=mean(s),median_seconds=median(s),
                  min_seconds=min(s),max_seconds=max(s),peak_reserved_gib=max(p["peak_reserved_gib"] for p in r),
                  mean_stages={name:mean(p["stages"][name] for p in r) for name in r[0]["stages"]})
    x,y=a["base"],a["turbo"]
    a.update(speedup=x["sum_seconds"]/y["sum_seconds"],
             savings_pct=100*(1-y["sum_seconds"]/x["sum_seconds"]),
             denoise_speedup=x["mean_stages"]["denoise"]/y["mean_stages"]["denoise"],
             turbo_encoder_pct=100*y["mean_stages"]["encoder"]/y["mean_seconds"])
    return a

def run():
    check_code()
    rows=[]
    sources=[]
    for key in BATCH:
        plan=check_archive(key)
        old,new=ARCHIVE/key,ROOT/"turbo"/key
        p=read(new/"manifest.json")
        check(plan["jobs"]==p["jobs"] and plan["sampling"]==p["sampling"] and plan["seed"]==p["seed"]==42
            and len(profile(new))==len(plan["jobs"]),"Manifest difference")
        for folder in [old,new]:
            check(read(folder/"session/end.json")["profile_sha256"]==sha(folder/"session/memory.jsonl"),"Profile provenance")
        sources.append(dict(group=key,models={kind:dict(manifest=sha(folder/"manifest.json"),
            profile=sha(folder/"session/memory.jsonl"),start=sha(folder/"session/start.json"))
            for kind,folder in [("base",old),("turbo",new)]},
            hardware=read(new/"session/start.json")["hardware"],turbo_process_seconds=read(new/"session/end.json")["total_seconds"]))
        for j,b,t in zip(plan["jobs"],profile(old),profile(new)):
            base,turbo=row(old,j,b),row(new,j,t)
            check(all(b[n]==t[n] for n in ("cache_hits","cache_misses","layer","raw","mode","camera","script_sha256","cap_gib")),"Offload mismatch")
            check(turbo["step_count"]==8 and base["step_count"]==40,"Steps")
            rows.append(dict(raw=j["raw"],layer=j["layer"],batch=key,base=base,turbo=turbo,speedup=base["seconds"]/turbo["seconds"]))
    cold=ROOT/"replay40/rest01"
    replay=row(cold,read(cold/"manifest.json")["jobs"][0],profile(cold)[0])
    ref=next(x["base"] for x in rows if x["raw"]==39)
    replay.update(raw=39,png_identical=replay["sha256"]==ref["sha256"],time_delta_pct=(replay["seconds"]/ref["seconds"]-1)*100)
    stats=dict(samples=rows,sources=sources,replay40=replay,
        static=aggregate([i for i in rows if i["layer"]=="static"]),car=aggregate([i for i in rows if i["layer"]=="a10"]),
        warm_static=aggregate([i for i in rows if i["turbo"]["cache_hits"]==1]),all_calls=aggregate(rows),
        stage_unit="wall seconds, per call with CUDA stage synchronization",
        time_scope="After image and model load, including per-call placement, vision-language encoding, sampling, VAE and temporary PNG. Excludes composition, ReCam, final metadata and queue waits.",
        original_40="quick_qwen01/pair01 and rest01 real timings, matching scheduler, placement and cache boundaries per model. Cold replay reported separately.",
        code={f:sha(ROOT/f) for f in ("trial.py","evaluate.py","summarize.py")},resident_sha256=sha(DRIVER),
        checkpoint=plan["checkpoint_sha256"],recam_calls=0,training_updates=0)
    save(ROOT/"timing.json",stats)
    print([(i["layer"],i["raw"],round(i["base"]["seconds"],2),round(i["turbo"]["seconds"],2)) for i in rows])
    print(stats["static"],stats["all_calls"]["sum_seconds"] if "sum_seconds" in stats["all_calls"] else stats["all_calls"]["speedup"],replay["png_identical"],replay["time_delta_pct"])
if __name__=="__main__":run()
