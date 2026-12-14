"""Same 50-step sampler. One device-bound recovery test per matrix and input method.

This driver never grants a gate across a device, container, sampler, model,
method or runtime change. Production calls still verify their own paired inputs.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

import tri_run as tr
from tri_run import HERE, CAM, MODEL, LEASE, read, require, sha, save, immutable, q

DONOR = {"native": ("creep05","front_left"), "qwen": ("delete_a3","front_right")}
INPUTS = ("case","camera","method","checkpoint","root","capture_sha256","native_sha256","source_sha256")
SAME = ("container","hardware","method","checkpoint","dependencies","code")
CACHE_TEST = HERE/"logs/tri_cache01"
ELIGIBLE = ("delete_a3","right025","right05","left05")


def check_engine(pin, live=False):
    """Keep the input/driver hashes separate from the optional execution engine."""
    import tri_cache_probe as probe
    gate_path=CACHE_TEST/"passed.json"
    doc=read(gate_path)
    if live:
        require(doc==probe.verify(CACHE_TEST),"Changed GPU comparison")
    require(doc["verified"] and doc["sampler"]==pin["code"] and doc["engine"]==probe.engine()
            and all(pin[k]==doc[k] for k in ("hardware","container"))
            and doc["inference_cuda_s"]>=600 and doc["reference_relative_time"]<1
            and [c["steps"] for c in doc["checks"]]==[12,12,1]
            and all(c["rgb_equal"]==121 and c["latent_bit_equal"] for c in doc["checks"]),
            "Incomplete or incompatible execution check")
    return dict(test_sha256=sha(gate_path),engine=doc["engine"],driver_sha256=sha(__file__),
                verified_frames=121,allow_uncached_recovery=True)


def attach_engine(base,pin,live):
    marker=base/"gpu_engine.json"
    if not marker.exists() and not (base/"gate.json").exists() and live and pin["case"] in ELIGIBLE:
        if (CACHE_TEST/"passed.json").exists():
            try:
                test=check_engine(pin,True)
            except Exception as error:
                print("Uncached method, incompatible GPU check",repr(error),flush=True)
            else:
                immutable(marker,test)
    if marker.exists():
        require(read(marker)==check_engine(pin,live),"Engine proof mismatch")
        return sha(marker)
    return None


def execution(base,start,receipt):
    where=base/str(start)
    record=where/"formal/engine.json"
    rollback=where/"fallback.json"
    if not record.exists():
        require(rollback.exists() and read(rollback)["source"]==sha(base/"gpu_engine.json")
                and read(rollback)["cause"]=="accelerated_worker_failed","Missing execution proof")
        return dict(mode="uncached_recovery",fallback_sha256=sha(rollback))
    x=read(record)
    require(x["receipt_sha256"]==receipt["receipt_sha256"] and x["pair_sha256"]==receipt["pair_sha256"]
            and x["engine"]==read(base/"gpu_engine.json")["engine"]
            and x["engine_sha256"]==x["engine"]["cache"] and x["steps"]==receipt["steps"]==50
            and x["misses"]==30 and x["hits"]==1470 and x["windows"]==x["vae_hits"]==x["vae_calls"]==1
            and x["peak_reserved_bytes"]==receipt["peak_bytes"]<29*2**30,"Wrong cached execution trace")
    return dict(mode="window_local_attention",stats_sha256=sha(record),hits=x["hits"],
                cache_bytes=x["cache_bytes"],vae_hits=x["vae_hits"])


def prototype(pin, live=False):
    case, cam = DONOR[pin["method"]]
    root=HERE/"gpu_runs"/(case+"_full01")
    dest=tr.folder(root,cam)
    stream=read(dest/"stream.json")
    base=dest/("boot_"+pin["container"])
    require(stream["case"]==case and stream["camera"]==cam and stream["root"]==str(root)
        and stream["verified"] and not stream["legacy"] and stream["frames"]==199
        and stream["formal_steps"]==100 and not stream.get("matrix_gate") and not stream.get("reuse")
        and all(stream[k]==pin[k] for k in SAME) and stream["checkpoint"]==MODEL
        and stream["gate"]==str(base/"gate.json") and stream["gate_sha256"]==sha(base/"gate.json")
        and read(dest/"video.json")["stream_sha256"]==sha(dest/"stream.json")
        and stream["joined_sha256"]==sha(root/"outputs"/case/(cam+".json")), "Incompatible smoke source")
    from tri_audit import check_gate
    check_gate(root,base,stream)
    if live:
        require(stream["code"]==tr.code() and stream["dependencies"]==read(tr.old.PREP)["dependencies"]
            and all(stream[k]==v for k,v in tr.native_check(root,cam).items()),"Smoke input changed")
        require(tr.gate(read(base/"binding.json"),base,False)==read(base/"gate.json"),"Smoke provenance")
    return dict(case=case,camera=cam,stream_sha256=sha(dest/"stream.json"),gate_sha256=stream["gate_sha256"],
                seconds=stream["smoke_seconds"],driver_sha256=sha(__file__),method=pin["method"])


def gate(base,pin,live=False):
    donor=prototype(pin,live)
    engine=attach_engine(base,pin,live)
    if engine:
        donor["execution_proof_sha256"]=engine
    local=[]
    for start in (0,78):
        p=base/str(start)/"inputs/pair.json"
        pair=read(p)
        require(pair["route"]==tr.ROUTE and pair["raw_start"]==start and pair["fps"]==10
                and all(pair[k]==pin[k] for k in ("case","camera","root","method","code"))
                and pair["checkpoint_sha256"]==MODEL and pair["lateral_offset_m"]==0
                and pair["input_sha"]==pin["source_sha256"] and pair["raw_capture_sha"]==pin["native_sha256"]
                and pair["frame_count"]==len(pair["rows"])==121 and all(
                    r["source"]==r["condition"] and r["camera"]==pin["camera"] and r["raw"]==start+j
                    and r["key"]==f"raw{start+j:03d}" and r["timestamp_s"]==(start+j)/10
                    for j,r in enumerate(pair["rows"])), "Target input mismatch")
        local.append(sha(p))
    return dict(verified=True,binding=sha(base/"binding.json"),matrix_gate=donor,prepared_pairs=local,
        cuda_seconds=donor["seconds"],additional_smoke_seconds=0,training=0)


def audit_gate(root,base,stream):
    import tri_fast_v1 as prior
    if stream["matrix_gate"]["driver_sha256"]==sha(prior.__file__):
        return prior.audit_gate(root,base,stream)
    pin=read(base/"binding.json")
    g=gate(base,pin)
    require(not stream["legacy"] and not stream.get("reuse") and stream["root"]==str(root)
        and base==tr.folder(root,stream["camera"])/("boot_"+stream["container"])
        and all(stream[k]==v for k,v in pin.items()) and set(pin)==set(INPUTS)|set(SAME)
        and g==read(base/"gate.json") and stream["gate"]==str(base/"gate.json")
        and stream["gate_sha256"]==sha(base/"gate.json") and stream["matrix_gate"]==g["matrix_gate"]
        and stream["smoke_seconds"]==g["cuda_seconds"]>=600, "Bad matrix gate")
    if "execution_proof_sha256" in g["matrix_gate"]:
        for w in stream["windows"]:
            require(w["execution"]==execution(base,w["start"],w),"Window proof mismatch")


def child(root,cam,base,start,fd):
    require(os.path.samestat(os.fstat(fd),LEASE.stat()),"No lease")
    tr.configure(False)
    pin=read(base/"binding.json")
    require(pin==dict(**tr.native_check(root,cam),**tr.runtime(),dependencies=read(tr.old.PREP)["dependencies"],
                      code=tr.code()),"Input binding or hardware changed")
    require(gate(base,pin)==read(base/"gate.json"),"Changed gate")
    where=base/str(start)
    if (base/"gpu_engine.json").exists() and not (where/"fallback.json").exists():
        from tri_cache_probe import sample
        sample(where/"inputs/pair.json",where/"formal","formal",50)
    else:
        tr.sampler.run(where/"inputs/pair.json",where/"formal","formal",50,None)


def package(root,cam,base):
    tr.configure(False)
    pin=read(base/"binding.json")
    require(all(pin[k]==v for k,v in tr.native_check(root,cam).items()) and pin["code"]==tr.code()
            and base.resolve()==base and base.parent==tr.folder(root,cam),"Original inputs")
    dest=base.parent
    g=gate(base,pin)
    gate_file=base/"gate.json"
    require(g==read(gate_file),"Gate mismatch")
    proofs=[tr.validated(pin,start,"formal",base) for start in (0,78)]
    if "execution_proof_sha256" in g["matrix_gate"]:
        for _,receipt in proofs:
            receipt["execution"]=execution(base,receipt["start"],receipt)
    case=pin["case"]
    out=root/"outputs"/case/(cam+".json")
    data=tr.combine(pin,[proof["frames"] for proof,w in proofs],gate_file)
    immutable(out,data)
    summary=dict(**pin,verified=True,windows=[w for proof,w in proofs],gate=str(gate_file),
              gate_sha256=sha(gate_file),matrix_gate=g["matrix_gate"],smoke_seconds=g["cuda_seconds"],
              legacy=False,frames=199,formal_steps=100,joined_sha256=sha(out),joined=str(out),training=0,
              first_of_second=99,cut_mae=data["cut_mae"],overlap_mean=float(tr.np.mean(data["overlap_mae"])))
    audit_gate(root,base,summary)
    immutable(dest/"stream.json",summary)
    codec=tr.CLIPS["recam"]
    name=case+"_"+cam+"_recam"
    media=dest/"media"
    media.mkdir(exist_ok=True)
    files=[(Path(r["path"]),r["sha256"]) for r in data["rows"]]
    video=codec.encode(codec.ffmpeg_path(),media,name,[name],{name:files})
    video.update(case=case,camera=cam,method=pin["method"],source="ReCam",stream_sha256=sha(dest/"stream.json"))
    immutable(dest/"video.json",video)
    save(dest/"state.json",dict(phase="verified",video=sha(dest/"video.json")))
    print("VERIFIED",case,cam,video["frames"],sha(dest/"stream.json"),flush=True)


def prepare(root,cam,live=True):
    tr.configure(False)
    pin=tr.native_check(root,cam)
    dest=tr.folder(root,cam)
    require(shutil.disk_usage(root).free>10<<30 and not (dest/"stream.json").exists(),"Space or completed")
    container=Path("/proc/1/stat").read_text().split()[21]
    pin.update(container=container,hardware=q.device(idle=live),code=tr.code(),dependencies=read(tr.old.PREP)["dependencies"])
    base=dest/("boot_"+container)
    require(not (base/"0/smoke").exists() and not (base/"78/smoke").exists(),"Keep individual smoke")
    immutable(base/"binding.json",pin)
    for start in (0,78):
        tr.sampler.prepare(root,pin["case"],cam,pin["method"],start,base/str(start)/"inputs")
    return base,pin


def run(root,cam):
    with LEASE.open("rb") as lease:
        q.lock(lease)
        base,pin=prepare(root,cam)
        dest=base.parent
        immutable(base/"gate.json",gate(base,pin,True))
        for start in (0,78):
            require(all(pin[k]==v for k,v in tr.runtime().items()),"Device changed")
            where=base/str(start)
            while not (where/"formal/complete.json").is_file():
                log=base/f"formal_{start}_{time.time_ns()}.log"
                fd=lease.fileno()
                with log.open("xb") as f:
                    proc=subprocess.Popen([q.RECAM,"-Bu",__file__,"child",root,cam,str(base),str(start),str(fd)],
                        cwd=HERE,env=q.env(q.RECAM),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                        pass_fds=(fd,))
                    save(dest/"state.json",dict(pid=proc.pid,log=str(log),job="formal",start=start,phase="running"))
                    rc=proc.wait()
                if rc==0:
                    break
                if not (base/"gpu_engine.json").exists() or (where/"fallback.json").exists():
                    raise RuntimeError(log.read_text(errors="replace")[-1600:])
                require(tr.runtime()["hardware"]==pin["hardware"],"Changed device during recovery")
                failed=where/("unaccepted_"+str(time.time_ns()))
                if (where/"formal").exists():
                    (where/"formal").rename(failed)
                save(where/"fallback.json",dict(source=sha(base/"gpu_engine.json"),log_sha256=sha(log),
                    log=str(log),attempt=str(failed),cause="accelerated_worker_failed",returncode=rc))
            _,receipt=tr.validated(pin,start,"formal",base,False)
            print(cam,"formal",start,receipt["cuda_s"],flush=True)
    package(root,cam,base)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","child","prepare","package"))
    p.add_argument("root",type=Path)
    p.add_argument("camera",choices=CAM)
    p.add_argument("extra",nargs="*")
    a=p.parse_args()
    r=a.root.resolve(strict=True)
    if a.action=="run":
        run(r,a.camera)
    elif a.action=="prepare":
        path,pin=prepare(r,a.camera,False)
        print(path,sha(path/"binding.json"))
    elif a.action=="package":
        package(r,a.camera,Path(a.extra[0]))
    else:
        child(r,a.camera,Path(a.extra[0]),int(a.extra[1]),int(a.extra[2]))
