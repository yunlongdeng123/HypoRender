"""Keep raw and aligned copies separate. Apply the very same audit to both versions."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import time
import numpy as np
from PIL import Image
import tri_audit as a
import tri_align as alg
import tri_cut
import tri_register
from tri_audit import read, require, sha, png, visual, COUNT, CAM
from tri_run import immutable, save


def aligned(root,name):
    raw_file=root/"tri/audit.json"
    raw=read(raw_file)
    require(raw["verified"] and (raw["sync_pass"] or tri_register.profile(raw)) and raw["frames"]==COUNT and raw["limits"]==visual.LIMITS
            and raw["code"]["tri_audit_vision.py"]==sha(visual.__file__),"Raw timestamps or thresholds")
    base=root/"tri"/name
    case=raw["case"]
    base.mkdir(exist_ok=True)
    require(not base.is_symlink() and shutil.disk_usage(root).free>5<<30,"Unsafe destination")
    raw_hash=sha(raw_file)
    cut,handover=tri_cut.choose(root,raw)
    plan=tri_register.profile(raw) if not handover else {}
    pin=dict(raw_audit_sha256=raw_hash,alignment=sha(alg.__file__),driver=sha(__file__),
             case=case,checkpoint=raw["checkpoint"],limits=visual.LIMITS,
             first_of_second=cut,handover=handover,selector=sha(tri_cut.__file__),
             registration=plan,registration_sha256=sha(tri_register.__file__))
    immutable(base/"binding.json",pin)
    media=base/"media"
    media.mkdir(exist_ok=True)
    videos={}
    aligned={}
    codec=a.gpu.CLIPS["recam"]
    exe=codec.ffmpeg_path()
    begin=time.time()
    cameras={}

    class Post(a.Camera):
        def __init__(self,root,scene,cam,done):
            super().__init__(root,scene,cam,done)
            require(self.digest==raw["streams"][cam],"Wrong input")
            self.dest=base/cam
            self.dest.mkdir(exist_ok=True)
            self.hash=hashlib.sha256()
            self.rows=[]
            self.diff=[]
            self.preview=[]
            self.temporal=[]
            self.raw_delta=[]
            self.last=None
            cameras[cam]=self

        def frame(self,i):
            info=super().frame(i)
            start=0 if i<cut else 78
            j=self.windows[start][1][i-start]
            require(j["key"]==f"raw{i:03d}" and j["timestamp_s"]==i/10,"Changed frame index")
            y=png(j["path"],j["sha256"])
            r=self.windows[start][0][i-start]["source"]
            info["original"]=png(r["path"],r["sha256"])
            peers=visual.SIDES if self.cam=="front" else ["front"]
            mask=np.maximum.reduce([alg.taper(info,self.scene.calibration(i,k,cameras[k].native[i])) for k in peers])
            x=y.astype('f')
            ref=info["original"].astype('f')
            origin=x
            if plan:
                x=tri_register.apply(plan,self.cam,i,x,ref)
            img=x.copy()
            for strip in [slice(0,204),slice(-204,None)]:
                if mask[:,strip].max()>.001:
                    img[:,strip]=alg.stabilize(x[:,strip],ref[:,strip],mask[:,strip])
            z=np.rint(img).clip(0,255).astype(np.uint8)
            require(np.isfinite(img).all() and np.array_equal(img[mask==0],x[mask==0])
                and np.array_equal(img[:,204:-204],x[:,204:-204]),"Changed pixels outside overlap")
            path=self.dest/f"raw{i:03d}.png"
            if not path.exists():
                part=path.with_suffix(".part")
                Image.fromarray(z).save(part,format="PNG",compress_level=2)
                part.replace(path)
            h=sha(path)
            require(np.array_equal(z,png(path,h)),"Aligned replay mismatch")
            self.rows.append(dict(raw=i,path=str(path),sha256=h))
            self.outputs[-1]=a.digest(z.tobytes())
            self.hash.update(z.tobytes())
            self.preview.append(z[::4,::4].copy())
            self.diff.append(float(np.abs(origin-z).mean()))
            if self.last is not None:
                self.temporal.append(float(np.abs(z.astype("i2")-self.last[1]).mean()))
                self.raw_delta.append(float(np.abs(origin-self.last[0]).mean()))
            self.last=y,z
            info["output"]=visual.half(z)
            if i%25==0 and self.cam=="front":
                print(case,i,round(time.time()-begin,2),flush=True)
            return info

        def finish(self):
            original=super().finish()
            require(original["video_sha256"]==raw["stream_stats"][self.cam]["video_sha256"],"Original changed")
            f=self.dest/"frames.json"
            immutable(f,dict(case=case,camera=self.cam,rows=self.rows))
            aligned[self.cam]=sha(f)
            video_name=case+"_"+self.cam+"_aligned"
            files=[(Path(r["path"]),r["sha256"]) for r in self.rows]
            v=codec.encode(exe,media,video_name,[video_name],{video_name:files})
            v.update(case=case,camera=self.cam,method="aligned",source="ReCam")
            decoded=codec.decode(exe,media/v["file"],832,self.preview)
            require(v["input_rgb_sha256"]==[self.hash.hexdigest()] and all(v[k]==x for k,x in decoded.items())
                    and v["frames"]==COUNT and v["fps"]==10,"Corrected video mismatch")
            videos[self.cam]=v
            return dict(method="aligned",video_sha256=v["sha256"],input_rgb_sha256=self.hash.hexdigest(),
                    original_video_sha256=original["video_sha256"],formal_windows=original["formal_windows"],
                    mean_change=visual.summary(self.diff),frame_delta=visual.summary(self.temporal),
                    pre_correction_delta=visual.summary(self.raw_delta),cut_mae=self.temporal[cut-1],pts_checked=COUNT)

    result=a.audit(root,Post)
    require(result["streams"]==raw["streams"] and result["states_sha256"]==raw["states_sha256"]
            and result["timestamp_us"]==raw["timestamp_us"] and sha(raw_file)==raw_hash,"State drift")
    result.update(aligned=aligned,raw_audit_sha256=raw_hash,binding_sha256=sha(base/"binding.json"),
        first_of_second=cut,handover=handover,registration=plan,
        videos=videos,version=name,correction="ReCam, per-camera overlap flow and exposure correction",
        alignment_code_sha256=pin["alignment"],alignment_driver_sha256=pin["driver"],training_updates=0)
    require(not result["accepted"] or tri_cut.valid(raw,result),"Unverified switch")
    require(len(json.dumps(result))<1_300_000,"Review size")
    target=base/"audit.json"
    if not target.exists():
        temp=base/"audit.part"
        temp.write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
        temp.replace(target)
    require(read(target)==result,"Review replay mismatch")
    print(case,sha(target),time.time()-begin,result["sync_pass"],result["cross_view_pass"],
        result["sync_failures"][:4],result["cross_view_failures"][:4],flush=True)
    if not result["accepted"]:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--name",default="align04",choices=("align04",))
    args=p.parse_args()
    aligned(args.root.resolve(strict=True),args.name)
