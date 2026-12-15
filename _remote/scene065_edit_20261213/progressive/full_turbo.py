"""Fixed-reference C on the independent static 35K layer. No ReCam or training here.

Use drivingeditor Python -B full_turbo.py prepare|run|verify four|replay|clip|full.
Only run launches GPU work, taking the existing project lease. An interrupted
attempt stays intact. Retry the same command to validate and reuse each complete
prediction with a matching profile and receipt. No synthesis outside raw021..095.
"""
import argparse
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
from functools import lru_cache
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
from PIL import Image
from tri_observation import MODEL, Scene, NATIVE, png, sha, digest, require, read
from tri_audit import processed
from lateral_eval import baseline
from schedule import HERE

sys.path.insert(0,str(HERE.parent/"gpu_eval"))
from qwen_surface import aligned_delta, rgb8

AB = HERE.parents[2]/"qwen_turbo_ab_20261215/trial.py"
require(sha(AB)=="3d19b9990bf1515ba6f9fd74da330b945c27ea4335538bfeb6bfd16c7e039284","Turbo adapter")
spec = importlib.util.spec_from_file_location("frozen_turbo",AB)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
KERNEL = HERE/"tri_qwen_kernel.py"
CAM = ("front_left","front","front_right")
BOX = dict(front_left=(50,44,338,236),front=(0,210,165,320),front_right=(120,40,480,280))
LABEL = dict(zip(CAM,("左前","正前","右前")))
STAGES = ("four","replay","clip","full")
TIMES = dict(four=[39,58,77,145],replay=[58],clip=list(range(48,65)),full=list(range(199)))
NEW = dict(four=[39,58,77],replay=[58],clip=[i for i in TIMES["clip"] if i!=58])
NEW["full"] = sorted(set(range(21,96))-set(NEW["four"]+NEW["clip"]))
DIMS = (1536,1024)
DRIVER = sha(__file__)


def store(path,data,verify=False):
    path=Path(path)
    if path.exists():
        require(not path.is_symlink() and path.read_bytes()==data,"Changed artifact "+str(path))
        return
    require(not verify and not path.is_symlink(),"Missing artifact "+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix("."+str(time.time_ns())+".part")
    with tmp.open("xb") as f:
        f.write(data)
    os.link(tmp,path)
    tmp.unlink()


def dump(path,obj,verify=False):
    store(path,(json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=1)+"\n").encode(),verify)


def encode(im):
    b=io.BytesIO()
    im.save(b,"PNG")
    return b.getvalue()


def link(src,dst):
    if not dst.exists():
        os.link(src,dst)
    require(not dst.is_symlink() and sha(src)==sha(dst),"Input link")


def entry(file):
    return dict(path=str(file),sha256=sha(file))


def compose(path,rec,primary,prediction):
    def load(name):
        f=path/name
        require(sha(f)==rec["files"][name],"Layer binding")
        a=np.load(f,allow_pickle=False)
        require(a.dtype==np.float32 and np.isfinite(a).all(),"Bad visibility")
        return a
    owner=png(path/"owner.png",rec["files"]["owner.png"],True,NATIVE)
    native=png(path/"native.png",rec["files"]["native.png"],size=NATIVE)
    w,linear=load("static_weight.npy"),load("rgb_linear.npy")
    require(w.shape==owner.shape and linear.shape==native.shape and w.min()>=0 and w.max()<1.001,
            "Visibility range")
    # Same signed BOX transport and native quantisation as quick_clip_compose.
    # The frozen native rasterizer supplied W/alpha directly for these rays.
    delta=aligned_delta(prediction,primary)*w[:,:,None]
    quant=rgb8(linear+delta).astype("i2")-rgb8(linear)
    quant[owner!=0]=0
    out=np.clip(native+quant,0,255).astype("uint8")
    diff=np.any(out!=native,axis=2)
    require(not diff[(owner!=0)|(w==0)].any(),"Static contribution crossed ownership")
    return processed(out),dict(changed=int(diff.sum()),protected=int((owner!=0).sum()),
            protected_changed=0,zero_weight_changed=0,condition_rgb_sha256=digest(processed(native).tobytes()),
            composite_rgb_sha256=digest(out.tobytes()))


@lru_cache(maxsize=6)
def logged(cam,start):
    return baseline(cam,start)[0]['rows']


class Session:
    def __init__(self,args):
        self.case,self.stage,self.verify=args.case,args.stage,args.action=="verify"
        self.root=(args.root or HERE/("full_"+self.case+"_01")).resolve(strict=True)
        self.top=self.root/"turbo"
        require(self.root.parent==HERE and self.top.resolve()==self.top,"Unexpected experiment root")
        self.key={"replay":"four","full":"complete"}.get(self.stage,self.stage)
        self.base,self.model,self.model_receipt=ab.config("turbo","rest01")
        self.prompt=self.base["jobs"][0]["prompt"]
        self.driver=ab.DRIVER if self.stage=="replay" else KERNEL
        require(sha(KERNEL)=="1ec68f400aa340ae4c985186a9e3189acb1d0c13c2260c08e193c7ef3b6a2150"
                and self.base["checkpoint_sha256"]==MODEL and self.base["history_disabled"]
                and self.base["seed"]==42 and self.base["num_inference_steps"]==8
                and not self.base["compose_after_prediction"],"Unverified configuration")
        self.scene=Scene("right025")  # logged sensor lookup only, edits come from the bound new capture
        self.binding=read(self.root/"binding.json")
        self.capture=self.root/(self.key+".json")
        self.head=read(self.capture)
        require(self.binding["case"]==self.head["case"]==self.case and self.head["verified"]
                and self.binding["checkpoint"]==self.head["checkpoint"]==MODEL
                and self.binding["plan_sha256"]==sha(self.root/"plan.json")
                and self.binding["reference_raw"]==70 and self.head["binding"]==sha(self.root/"binding.json")
                and self.head["raws"]==TIMES["four" if self.stage=="replay" else self.stage],"Native receipt")
        self.cameras={cam:self.prepare_camera(cam) for cam in CAM}

    def prepare_camera(self,cam):
        source=self.root/"native"/self.case/cam
        receipt=source/(self.key+".json")
        data=read(receipt,self.head["receipts"][cam])
        require(data["camera"]==cam and data["verified"] and data["pins"]==self.head["binding"]
                and data["checkpoint"]==MODEL and [r["raw"] for r in data["rows"]]==self.head["raws"],
                "Camera receipt")
        assets=self.top/"assets"/cam
        ref=self.root/"reference"/(cam+".png")
        v=self.scene.photos[70,cam]
        require(sha(ref)==self.binding["references"][cam]==v["input_sha256"]["image"],"Fixed camera")
        original=self.case=="right025" and cam=="front_left"
        box=BOX[cam] if not original else (0,0,480,320)
        static_ref=assets/"static_reference.png"
        labels=png(v["instance"],v["input_sha256"]["instance"],True,NATIVE)
        x,y,r,b=box
        count=int((labels[y:b,x:r]!=0).sum())
        require(original or count==0,"Fixed reference contains an annotated object")
        with Image.open(ref) as image:
            require(image.mode=="RGB" and image.size==NATIVE,"Reference grid")
            blob=ref.read_bytes() if original else encode(image.crop(box))
        store(static_ref,blob,self.verify)
        meta=dict(camera=cam,reference_raw=70,reference_crop=list(box),reference_labeled_pixels=count,
                  reference_kind="original_AB" if original else "same_camera_unlabelled_crop",
                  original_reference_sha256=sha(ref),fixed_reference_sha256=sha(static_ref))
        frames={}
        for row in data["rows"]:
            i=row["raw"]
            folder=source/f"raw{i:03d}"
            record=folder/"receipt.json"
            sensor=self.scene.photos[i,cam]
            moved=20<i<96
            require(row==read(record) and row["gold_error"]==0 and row["static"]==moved
                    and abs(sensor["timestamp_s"]-row["camera_timestamp_s"])<1e-6
                    and row["edit"]["delete"] is None and not any(row["edit"]["a9_delta"])
                    and (np.linalg.norm(row["edit"]["ego_delta"])>1e-8)==moved
                    and row["files"]["native.png"]==sha(folder/"native.png"),"Exposure or edit drift")
            job=None
            if moved and i in TIMES[self.stage]:
                raw_image=png(folder/"static.png",row["files"]["static.png"],size=NATIVE)
                primary=assets/f"static_{i:03d}.png"
                rgb=Image.fromarray(raw_image).resize(DIMS,Image.Resampling.LANCZOS)
                store(primary,encode(rgb),self.verify)
                binding=dict(meta,input_sha256=sha(primary),proof=sha(record),case=self.case,
                             static_sha256=row["files"]["static.png"],checkpoint=MODEL)
                job=dict(group="C",window=f"static{i}",raw=i,layer="static",primary=primary.name,
                         output=f"groups/C/static/raw{i:03d}.png",bypass=None,new_source_binding=binding,
                         prompt=self.prompt.replace("同一左前摄像头","同一"+LABEL[cam]+"摄像头"))
                if i in NEW[self.stage] and not self.verify:
                    identity,stat=compose(folder,row,np.asarray(rgb),np.asarray(rgb))
                    require(not stat["changed"],"Zero residual is not an identity")
            frames[i]=(folder,row,job)
        return dict(assets=assets,receipt=receipt,frames=frames,meta=meta)

    def plan(self,cam,ids):
        return dict(self.base,references={"static":"static_reference.png"},
                    jobs=[self.cameras[cam]["frames"][i][2] for i in ids])

    def command(self,out,n):
        cmd=list(map(str,[ab.PY,"-Bu",self.driver,"--run",out,"--group","C","--limit",n,
                         "--model",self.model,"--model-receipt",self.model_receipt,"--cap-gib","27"]))
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[ab.CODE,ab.RT/"compat",ab.RT/"runtime"])),
                 HF_HUB_OFFLINE="1",PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
                 TOKENIZERS_PARALLELISM="false",TRI_RESIDENT_LOG=str(out/"memory.jsonl"),
                 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        return cmd,env

    def batch(self,cam,ids,parent):
        plan=self.plan(cam,ids)
        for out in reversed(sorted(parent.glob("batch_*"))):
            if (out/"prepared.json").exists() and not (out/"start.json").exists() and read(out/"manifest.json")==plan:
                self.preflight(out,cam)
                return out
        out=parent/f"batch_{time.time_ns()}"
        out.mkdir(parents=True)
        assets=self.cameras[cam]["assets"]
        for key in ["static_reference.png"]+[j["primary"] for j in plan["jobs"]]:
            link(assets/key,out/key)
        dump(out/"manifest.json",plan)
        cmd,env=self.command(out,len(ids))
        subprocess.run(cmd+["--dry-run"],cwd=out,env=dict(env,CUDA_VISIBLE_DEVICES=""),check=True)
        dump(out/"prepared.json",dict(command=cmd,source=DRIVER,driver=sha(self.driver),
            manifest=sha(out/"manifest.json"),preview=sha(out/"checks/C_dry_run.json")))
        self.preflight(out,cam)
        return out

    def preflight(self,out,cam):
        p=read(out/"prepared.json")
        plan=read(out/"manifest.json",p["manifest"])
        ids=[job["raw"] for job in plan["jobs"]]
        preview=read(out/"checks/C_dry_run.json",p["preview"])
        require(plan==json.loads(json.dumps(self.plan(cam,ids))) and set(ids)<=set(NEW[self.stage])
                and not preview["gpu_executed"] and len(preview["calls"])==len(ids)
                and p["source"]==DRIVER and p["driver"]==sha(self.driver)
                and self.command(out,len(ids))[0]==p["command"],"Batch drift")
        for j,c in zip(plan["jobs"],preview["calls"]):
            expected=[dict(role="current_geometry",path=j["primary"]),
                      dict(role="fixed_appearance",path="static_reference.png")]
            b=j["new_source_binding"]
            require(c["ordered_images"]==expected and c["job"]==j and not c["history_candidates"]
                    and not c["history_fallback_to_C"] and c["num_inference_steps"]==8 and c["seed"]==42
                    and sha(out/j["primary"])==b["input_sha256"]
                    and sha(out/"static_reference.png")==b["fixed_reference_sha256"],"Ordered C inputs")
        return preview["calls"]

    def collect(self,cam,parent):
        found={}
        for out in sorted(parent.glob("batch_*")):
            profile=out/"memory.jsonl"
            if not profile.is_file():
                continue
            expected=self.preflight(out,cam)
            start=read(out/"start.json")
            require(start["prepared"]==sha(out/"prepared.json"),"Incorrect attempt")
            for k,line in enumerate(profile.read_bytes().splitlines(keepends=True)):
                if not line.endswith(b"\n"):
                    break
                trace=json.loads(line)
                if trace["status"]!="prediction_complete":
                    continue
                call=expected[k]
                job=call["job"]
                i=job["raw"]
                path=out/job["output"]
                record=path.with_suffix(".json")
                status=read(record,trace["receipt_sha256"])
                require(trace["script_sha256"]==sha(self.driver) and trace["camera"]==cam and
                        trace["raw"]==i and trace["steps"]==trace["transformer_forwards"]==8 and
                        trace["vae_inputs"]==2 and trace["text_calls"]==1 and trace["peak_reserved_gib"]<=27
                        and trace["seconds"]==status["seconds"]>0 and status["num_steps"]==8
                        and status["raw_prediction_before_postprocessing"] and status["job"]==job
                        and status["effective_call"]==call and status["status"]=="prediction_complete"
                        and status["runtime"]["sample_sigmas"]==ab.SIGMAS and len(status["timesteps"])==8
                        and np.allclose(status["timesteps"],np.array(ab.SIGMAS)*1000,atol=.001,rtol=0),
                        "Unexpected Turbo execution")
                if self.driver==KERNEL:
                    require(trace["resident_sha256"]==sha(ab.DRIVER) and
                            (k or trace.get("reference_check")),"Projection trace")
                with Image.open(path) as im:
                    require(im.mode in ("RGBA","RGB") and im.size==DIMS and im.format=="PNG","Unexpected result")
                    px=digest(im.convert("RGB").tobytes())
                proof=dict(**entry(path),rgb_sha256=px,seconds=trace["seconds"],stage=self.stage,
                           record=entry(record),manifest=entry(out/"manifest.json"),profile=str(profile),
                           profile_row_sha256=digest(line),steps=8,seed=42,peak_gib=trace["peak_reserved_gib"])
                require(i not in found,"Duplicate prediction")
                found[i]=proof
        return found

    def run_cam(self,cam,action,fd):
        parent=self.top/self.stage/cam
        found=self.collect(cam,parent)
        ids=[i for i in NEW[self.stage] if i not in found]
        if ids:
            require(action!="verify","Incomplete camera")
            out=self.batch(cam,ids,parent)
            print(self.stage,cam,"pending",len(ids),out,flush=True)
            if action=="run":
                require(fd is not None and os.path.samestat(os.fstat(fd),ab.LEASE.stat()),"Missing GPU lease")
                require(shutil.disk_usage(out).free>2_000_000_000,"Insufficient headroom")
                cmd,env=self.command(out,len(ids))
                dump(out/"start.json",dict(prepared=sha(out/"prepared.json"),time=time.time(),
                    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
                then=time.monotonic()
                run=subprocess.run(cmd,cwd=out,env=env,pass_fds=(fd,))
                dump(out/"end.json",dict(exit_code=run.returncode,elapsed_s=time.monotonic()-then))
                run.check_returncode()
                found=self.collect(cam,parent)
        if action!="prepare":
            require(sorted(found)==NEW[self.stage],"Missing generated RGB")
        return found

    def previous(self,stage):
        result=read(self.top/(stage+".json"))
        require(result["verified"] and result["case"]==self.case and result["stage"]==stage
                and result["checkpoint"]==MODEL and result["driver"]==DRIVER,"Missing prior "+stage)
        return result

    def camera_release(self,cam,items):
        meta=self.cameras[cam]
        dest=self.root/"source"/self.case/cam
        out=dest/(self.key+".json")
        if self.stage=="replay":
            out=self.top/"replay"/cam/"complete.json"
        cached={}
        for prev in (["four"] if self.stage in ("replay","clip") else
                     ["four","clip"] if self.stage=="full" else []):
            h=self.previous(prev)["cameras"][cam]
            for r in read(h["path"],h["sha256"])["rows"]:
                cached[r["raw"]]=r
        rows=[]
        for i in TIMES[self.stage]:
            path,row,job=meta["frames"][i]
            generated=items.get(i)
            if i in cached:
                old=cached[i]
                require(old["receipt_sha256"]==sha(path/"receipt.json") and
                        sha(old["source"]["path"])==old["source"]["sha256"],"Previous source changed")
                if self.stage!="replay":
                    if old["prediction"]:
                        p=old["prediction"]
                        require(sha(p["path"])==p["sha256"] and sha(p["record"]["path"])==p["record"]["sha256"]
                                and sha(p["manifest"]["path"])==p["manifest"]["sha256"],"Prior C result changed")
                    rows.append(old)
                    continue
                require(generated["rgb_sha256"]==old["prediction"]["rgb_sha256"],"Cold RGB changed")
            if job:
                with Image.open(generated["path"]) as im:
                    pred=np.array(im.convert("RGB"))
                primary=png(meta["assets"]/job["primary"],job["new_source_binding"]["input_sha256"],size=DIMS)
                rgb,quality=compose(path,row,primary,pred)
                file=dest/f"raw{i:03d}.png"
                store(file,encode(Image.fromarray(rgb)),self.verify or self.stage=="replay")
                source=dict(**entry(file),rgb_sha256=digest(rgb.tobytes()),width=832,height=480)
                require(np.array_equal(png(file,source["sha256"]),rgb),"Source image decode")
            else:
                start=0 if i<99 else 78
                un=logged(cam,start)[i-start]
                source=un["source"]
                native=png(path/"native.png",row["files"]["native.png"],size=NATIVE)
                v=self.scene.photos[i,cam]
                require(un["raw"]==i and row["base"]==row["rgb"]
                        and np.array_equal(processed(native),png(un["condition"]["path"],un["condition"]["sha256"]))
                        and np.array_equal(processed(png(v["image"],v["input_sha256"]["image"],size=NATIVE)),
                                           png(source["path"],source["sha256"])),"Restored input changed")
                quality=dict(changed=0,protected_changed=0,condition_rgb_sha256=un["condition"]["rgb_sha256"])
            rows.append(dict(raw=i,source=source,prediction=generated,condition_sha256=row["files"]["native.png"],
                             receipt_sha256=sha(path/"receipt.json"),same_pose=not bool(job),quality=quality))
        dump(out,dict(verified=True,case=self.case,checkpoint=MODEL,camera=cam,stage=self.stage,rows=rows,
                      frames=len(rows),fps=10,fixed=meta["meta"],capture=entry(meta["receipt"]),
                      method="fixed_reference_C_turbo8_or_original_photo",training=0,recam=False),self.verify)
        return entry(out)

    def execute(self,action,fd):
        if action!="prepare":
            pos=STAGES.index(self.stage)
            if pos:
                self.previous(STAGES[pos-1])
            if pos>=2:
                gate=self.previous("replay")
                require(gate["matched_rgb"]==3 and gate["real_cuda_s"]>=600,"Missing cold replay")
        cameras={}
        calls=0
        seconds=0.
        for cam in CAM:
            items=self.run_cam(cam,action,fd)
            if action=="prepare":
                continue
            calls+=len(items)
            seconds+=sum(r["seconds"] for r in items.values())
            cameras[cam]=self.camera_release(cam,items)
        if action=="prepare":
            return
        proof=dict(verified=True,case=self.case,stage=self.stage,cameras=cameras,checkpoint=MODEL,
            driver=DRIVER,capture=entry(self.capture),calls=calls,seconds=seconds,steps=8,seed=42,
            training=0,formal_recam=False,model_receipt=sha(self.model_receipt),visual_acceptance=False)
        if self.stage=="replay":
            proof.update(matched_rgb=3,real_cuda_s=seconds+self.previous("four")["seconds"])
            require(proof["real_cuda_s"]>=600,"Insufficient smoke time")
        dump(self.top/(self.stage+".json"),proof,self.verify)
        print(json.dumps(proof),flush=True)


@contextlib.contextmanager
def lease(fd):
    if fd is not None:
        require(os.path.samestat(os.fstat(fd),ab.LEASE.stat()),"Lease path")
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield fd
    else:
        with ab.LEASE.open("rb") as file:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield file.fileno()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","verify"))
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--root",type=Path)
    p.add_argument("--case",choices=("right10","right025"),default="right10")
    p.add_argument("--lease-fd",type=int)
    args=p.parse_args()
    root=args.root or HERE/("full_"+args.case+"_01")
    require(root.is_dir() and root.resolve().parent==HERE,"Unbound root")
    log=root/"turbo/logs"/f"{args.stage}_{time.time_ns()}.json"
    try:
        with lease(args.lease_fd) if args.action=="run" else contextlib.nullcontext() as fd:
            obj=Session(args)
            obj.execute(args.action,fd)
        if args.action!="verify":
            dump(log,dict(state="success",action=args.action,stage=args.stage))
    except BaseException as exc:
        if args.action!="verify":
            dump(log,dict(state="failed",action=args.action,stage=args.stage,error=repr(exc)[-1500:]))
        raise


if __name__=="__main__":
    main()
