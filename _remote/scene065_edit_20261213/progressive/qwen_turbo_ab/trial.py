"""Paired scene-065 inference using existing 35K primary frames. No video stages."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
J = Path("/root/autodl-tmp/_wsjob")
P = J/"scene065_edit_20261213/metric/progressive"
ARCHIVE = P/"quick_qwen01"
LEASE = J/"S1_front3_recam199_20261211/queue/gpu.lock"
CODE = J/"S1_fixed_reference_108_complete_20261205/code"
RT = J/"S1_qwen_probe_20261201"
PY = Path("/root/autodl-tmp/envs/qwen-image21/bin/python")
DRIVER = P/"tri_qwen_resident.py"
MODEL = Path("/root/autodl-tmp/models/Qwen/Qwen-Image-2.1")
TURBO = MODEL.with_name(MODEL.name+"-Turbo")
BATCH = {
    "pair01": ("5b152a9b770f08cd19fa6b294f9a819263e1346210bf9dfe9556594068bcc2b7",[("a10",145),("static",58)]),
    "rest01": ("369fbc4839dc4fdf84056ced3ec51855c47f780cb984d8d3f8b280fa09282939",[("static",39),("static",77),("static",145)])}
SIGMAS = [1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568]

def check(ok,detail):
    if not ok:
        raise ValueError(detail)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def save(path,value):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(path)

def check_code():
    check(sha(DRIVER)=="9db0cbeb6d2d2216a63e869f3c63c4072ca01a0562fda10b479a69614ae1edba","Driver changed")
    check(sha(CODE/"motion_proj/worldsim_v9/reference_inference.py")=="a8a7146b911a5496ae8edf2cff79e02c43b2cc85a9c5ad7ffd3d8bd05173d91d","Inference changed")
    check(sha(CODE/"motion_proj/worldsim_v9/reference_probe.py")=="c5408cf83b21b6c983db16b9318c4fbdfe3011c87362e3db133bb27a2d492990","Inputs changed")
    check(sha(ARCHIVE/"composite/complete.json")=="a2dbcfa63081405b959776a7ed1d65ebdfbd1a70b9e51f94d0122a006e4e7cf3","Baseline changed")

def profile(folder):
    return [json.loads(line) for line in (folder/"session/memory.jsonl").read_text().splitlines()]

def check_archive(key):
    f=ARCHIVE/key
    digest,order=BATCH[key]
    plan=read(f/"manifest.json")
    check(sha(f/"manifest.json")==digest and [(j["layer"],j["raw"]) for j in plan["jobs"]]==order,key)
    end=read(f/"session/end.json")
    check(end["exit_code"]==0 and end["profile_sha256"]==sha(f/"session/memory.jsonl"),"Profile drift")
    trace=profile(f)
    check(len(trace)==len(order) and plan["seed"]==42 and plan["num_inference_steps"]==40 and plan["history_disabled"],"Origin")
    for job,rec in zip(plan["jobs"],trace):
        record=(f/job["output"]).with_suffix(".json")
        p=read(record)
        check(rec["receipt_sha256"]==sha(record) and rec["steps"]==rec["transformer_forwards"]==40 and
              rec["script_sha256"]==sha(DRIVER) and rec["seconds"]==p["seconds"] and p["job"]==job,"Time binding")
        check(job["new_source_binding"]["input_sha256"]==sha(f/job["primary"]) and
              job["new_source_binding"]["fixed_reference_sha256"]==sha(f/plan["references"][job["layer"]]),"File binding")
    return plan

def config(kind,key):
    check_code()
    plan=copy.deepcopy(check_archive(key))
    if kind=="turbo":
        model=TURBO
        receipt=model/"download_receipt_20261215.json"
        check(sha(receipt)=="f0727fac460c2297e061a35f8d54c329f5d12f484fafb18c587e124d74fe4263" and
              read(model/"model_index.json")["sample_sigmas"]==SIGMAS,"Turbo receipt")
        r=read(receipt)
        plan["num_inference_steps"]=8
        recipe=plan["model_recipe"]
        recipe.update(model=r["repo"],revision=r["revision"],num_steps=8,sample_sigmas=SIGMAS)
        recipe["defaults"]["num_inference_steps"]=8
    else:
        check(kind=="replay40" and key=="rest01","Only cold raw039 is used for clock verification")
        model=MODEL
        receipt=model/"download_receipt_20261201.json"
        check(sha(receipt)=="09f4acd957087242ccecca3d96af6c0ea41f83323166be69b03abe1aa6cbc3f2","Base receipt")
        plan["jobs"]=plan["jobs"][:1]
    return plan,model,receipt

def invoke(kind,key,dry,fd=None):
    plan,model,receipt=config(kind,key)
    f=ARCHIVE/key
    out=ROOT/kind/key
    session=out/"session"
    if dry:
        session.mkdir(exist_ok=True,parents=True)
        for name in set(plan["references"].values())|{j["primary"] for j in plan["jobs"]}:
            dest=out/name
            check(Path(name).name==name and not dest.is_symlink(),"Path")
            if not dest.exists():shutil.copyfile(f/name,dest)
            check(sha(dest)==sha(f/name),name)
        save(out/"manifest.json",plan)
    check(plan==read(out/"manifest.json"),"Plan drift")
    for name in list(plan["references"].values())+[j["primary"] for j in plan["jobs"]]:
        check(sha(out/name)==sha(f/name),"Image drift")
    cmd=list(map(str,[PY,"-Bu",DRIVER,"--run",out,"--group","C","--limit",len(plan["jobs"]),
                      "--model",model,"--model-receipt",receipt,"--cap-gib","27"]))
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[CODE,RT/"compat",RT/"runtime"])),
             HF_HUB_OFFLINE="1",PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
             TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",
             TRI_RESIDENT_LOG=str(session/"memory.jsonl"),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    dryfile=out/"checks/C_dry_run.json"
    if dry:
        subprocess.run(cmd+["--dry-run"],cwd=out,env=dict(env,CUDA_VISIBLE_DEVICES=""),check=True)
        for job,call in zip(plan["jobs"],read(dryfile)["calls"]):
            other=read((f/job["output"]).with_suffix(".json"))["effective_call"]
            check({k:v for k,v in call.items() if k not in ("num_inference_steps","model_recipe")}==
                  {k:v for k,v in other.items() if k not in ("num_inference_steps","model_recipe")},"Call drift")
        save(out/"prepared.json",dict(manifest=sha(out/"manifest.json"),original=sha(f/"manifest.json"),
             receipt=sha(receipt),driver=sha(DRIVER),command=cmd,preview=sha(dryfile)))
        print("Prepared",kind,key,flush=True)
        return
    preview=read(out/"prepared.json")
    check(fd is not None and preview["preview"]==sha(dryfile) and preview["command"]==cmd and
          os.path.samestat(os.fstat(fd),LEASE.stat()),"Missing preflight or lease")
    if (session/"end.json").exists():
        check(read(session/"end.json")["profile_sha256"]==sha(session/"memory.jsonl"),"Prior profile")
        return
    check(not (session/"memory.jsonl").exists(),"Partial run requires separate review")
    dev=gpu()
    save(session/"start.json",dict(utc_epoch=time.time(),hardware=dev,runner=sha(__file__),**preview))
    start=time.monotonic()
    print("Starting",kind,key,time.strftime("%F %T"),flush=True)
    subprocess.run(cmd,cwd=out,env=env,check=True,pass_fds=(fd,))
    elapsed=time.monotonic()-start
    rows=profile(out)
    check(len(rows)==len(plan["jobs"]),"Profile rows")
    for j,r,orig in zip(plan["jobs"],rows,profile(f)):
        path=out/j["output"]
        record=read(path.with_suffix(".json"))
        check(record["status"]=="prediction_complete" and r["steps"]==r["transformer_forwards"]==record["num_steps"]==plan["num_inference_steps"]
           and r["receipt_sha256"]==sha(path.with_suffix(".json")) and r["peak_reserved_gib"]<=27,"Inference trace")
        check(all(orig[k]==r[k] for k in ("camera","layer","raw","cache_hits","cache_misses","script_sha256","vae_inputs","mode")),"Pairing")
        if kind=="turbo":
            check(record["runtime"]["sample_sigmas"]==SIGMAS and len(record["timesteps"])==8 and
                  max(abs(t-1000*s) for t,s in zip(record["timesteps"],SIGMAS))<0.001,"Schedule")
        else:
            print("40-step replay identical PNG",sha(path)==sha(f/j["output"]),flush=True)
    save(session/"end.json",dict(exit_code=0,total_seconds=elapsed,dry_run_sha256=sha(dryfile),profile_sha256=sha(session/"memory.jsonl")))
    print("Finished",kind,key,elapsed,flush=True)

def gpu():
    def query(args):
        return subprocess.check_output(["nvidia-smi",args,"--format=csv,noheader"],text=True).strip()
    name=query("--query-gpu=name,uuid,memory.total")
    check("GPU-c53e61af-abd6-af9f-0c48-2bfbe5bd6b10" in name and not query("--query-compute-apps=pid"),"Shared GPU unavailable")
    return dict(gpu=name,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),container=Path("/proc/1/stat").read_text().split()[21])

JOBS=[("turbo","pair01"),("turbo","rest01"),("replay40","rest01")]
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["prepare","run"])
    parser.add_argument("--first",type=int,default=0)
    parser.add_argument("--stop",type=int,default=3)
    args=parser.parse_args()
    if args.mode=="prepare":
        for kind,key in JOBS:invoke(kind,key,True)
    else:
        with LEASE.open("rb") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for kind,key in JOBS[args.first:args.stop]:
                invoke(kind,key,False,lease.fileno())
