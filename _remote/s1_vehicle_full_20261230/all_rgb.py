"""Scene-065 all-frame 960 RGB, isolated to the full training process.

Run --build on the CPU once. In a fresh training child call install(tr)
immediately after early_rgb.install. Physical evaluation remains unchanged.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import MethodType
import ast
import json
import operator
import os
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.nice(19 - os.nice(0))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
H = HERE.parent/"s1_d_hires_20261227"
E = HERE.parent/"s1_vehicle_timing_20261229/early"
W = Path("/root/autodl-tmp/_wsjob")
ROOT = W/"s1_vehicle_full_20261230/rgb"
MANIFEST = ROOT/"manifest.json"
CAMS = ("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT")
EXTRA = range(4,199,5)
PIN = "d7b49bbb32a82f2d39bafc9e9b8cd4581762d9b4937587cab442bbcd58716dc9"
OLD = "4f38d8ff46a098a46573d4a2b3bf3a991cb03bae562c3531863420c4fe8b096b"
PINS = {
    H/"native_rgb.py": "92c51c9e72e160deb00a0c8856564bab93f29749f7043b877cf3841c06f58110",
    H/"records/rgb_check.json": "d1bfe76560b9a9d12877cf2c40761af428a1814f1f15ad3b6c161af2416920c7",
    H/"dual.py": "bcb3f9b4daee3ac40be71caa525bdc859aa4949bfbabbd892803c76b6addaa17",
    E/"early_rgb.py": "d5922a6121d053e31df572fe3b7e91fde0377f6a8f96970340430f704523d2fb",
}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def extra_key(raw):
    return f"legacy_front/{raw:03}.u16"


@lru_cache(1)
def native():
    require(__debug__, "assertions required")
    for path,expected in PINS.items():
        require(sha(path.read_bytes())==expected, f"source drift {path}")
    sys.path.insert(0,str(H))
    try:
        import native_rgb as loader
    finally:
        sys.path.pop(0)
    require(Path(loader.__file__).resolve()==H/"native_rgb.py" and
            loader.CAMS==CAMS and loader.SSD==W/H.name/"rgb","wrong RGB loader")
    old=json.loads(loader.checked(loader.SSD/"manifest.json",OLD))
    require(old==loader._manifest() and len(old)==757,"old RGB count or digest mismatch")
    return loader


@lru_cache(1)
def manifest():
    extra=json.loads(native().checked(MANIFEST,PIN))
    require(set(extra)=={extra_key(i) for i in EXTRA},"front supplement incomplete")
    return extra


def binding():
    return dict(training_views=597,training_times=199,legacy_front=199,
                new_front=len(manifest()),rectified_sides=398,
                manifest_sha256=PIN,original_manifest_sha256=OLD,
                source_sha256=sha(Path(__file__).read_bytes()))


def get_rgb(raw,camera_name):
    """CPU float32 RGB [3,640,960]. Read-only, per-sample SHA-256 verification."""
    if isinstance(raw,bool):
        raise ValueError("boolean raw")
    i=operator.index(raw)
    if i not in range(199) or camera_name not in CAMS:
        raise ValueError((raw,camera_name))
    loader=native()
    if camera_name!=CAMS[0] or i not in EXTRA:
        return loader._load(i,camera_name,camera_name==CAMS[0])
    import numpy as np
    key=extra_key(i)
    data=loader.checked(ROOT/key,manifest()[key])
    a=np.frombuffer(data,dtype="<u2").reshape(640,960,3)
    x=np.ascontiguousarray(a.transpose(2,0,1),dtype=np.float32)
    x/=1020.
    return loader.torch.from_numpy(x)


def paired_function(path,scope,*,timed=False):
    """Rebuild only the two frame guards from the pinned source."""
    text=path.read_text()
    cls=path==E/"early_rgb.py"
    source=ast.parse(text).body
    if cls:
        grid,=[n for n in source if isinstance(n,ast.ClassDef) and n.name=="Grid"]
        source=grid.body
    node,=[n for n in source if isinstance(n,ast.FunctionDef) and n.name=="paired"]
    body=ast.get_source_segment(text,node)
    require(body.count("cam.raw%5!=4")==1,"unexpected paired guard")
    if cls:
        body=body.replace(" and cam.raw%5!=4","")
    else:
        body=body.replace("cam.raw%5!=4","0<=cam.raw<199")
        if timed:
            require(body.count("b.arm=='SH'")==1,"unexpected phase guard")
            body=body.replace("b.arm=='SH'","b.arm==('R' if b.step<=2000 else 'SH')")
    require("cam.raw%5" not in body and "0<=cam.raw<199" in body,"paired rewrite failed")
    env=dict(scope,get_rgb=get_rgb)
    exec(compile(body,str(path),"exec"),env)
    return env["paired"]


def install(tr):
    """Install once per training child. Reject a preflight without the real grid."""
    grid=getattr(tr,"_timing_rgb",None)
    if grid is None or getattr(tr,"dual",None) is not grid:
        raise RuntimeError("all_rgb.install requires early_rgb.install(tr, ...) first")
    early=sys.modules[type(grid).__module__]
    dual=grid.base
    loader=native()
    require(Path(dual.__file__).resolve()==H/"dual.py" and
            Path(early.__file__).resolve()==E/"early_rgb.py" and
            isinstance(grid,early.Grid),"unexpected training grid")
    info=binding()
    if getattr(grid,"_all_rgb",None)==info:
        require(loader.get_rgb is dual.get_rgb is get_rgb,"RGB binding lost")
        return info
    require(dual.get_rgb is loader.get_rgb and
            dual.losses.__globals__["get_rgb"] is loader.get_rgb,"unexpected loss loader")
    require(grid._paired.__code__.co_filename==str(H/"dual.py") and
            grid.paired.__func__ is early.Grid.paired,"grid already patched")
    pair=paired_function(H/"dual.py",vars(dual))
    timed=paired_function(H/"dual.py",grid._paired.__globals__,timed=True)
    front=paired_function(E/"early_rgb.py",vars(early))
    # The grid already copied dual's globals, so replacing dual.get_rgb alone
    # does not relax the per-step checks in the generated functions.
    loader.get_rgb=dual.get_rgb=get_rgb
    dual.paired=pair
    grid._paired=timed
    grid.paired=MethodType(front,grid)
    grid._all_rgb=info
    require(grid.base.losses.__globals__["get_rgb"] is get_rgb,"loss did not bind full RGB")
    return info


def put(p,data):
    require(ROOT in p.parents and ROOT.resolve()==ROOT and p.resolve()==p,"unsafe cache path")
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        require(p.read_bytes()==data,f"existing cache differs {p}")
    else:
        tmp=p.with_suffix(p.suffix+".part")
        with tmp.open("xb") as f:
            f.write(data)
        require(sha(tmp.read_bytes())==sha(data),f"cache read-back {p}")
        os.link(tmp,p)
        tmp.unlink()
    return sha(data)


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()


def build():
    """Regenerate the 39 missing targets only. Recompute all 597 from source."""
    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    loader=native()
    require(not torch.cuda.is_initialized(),"CPU only")
    require(ROOT.resolve()==ROOT and not ROOT.is_symlink(),"unsafe output root")
    receipt=json.loads(loader.RECORD.read_bytes())
    jpeg_digest=sha256()
    png_digest=sha256()
    extra={}
    old=loader._manifest()
    storage=0
    for j,camera in enumerate(CAMS):
        mx,my=loader.maps(camera)
        for raw in range(199):
            jpg=(loader.ORIGINAL/f"{raw:03}_{j}.jpg").read_bytes()
            jpeg_digest.update(sha256(jpg).digest())
            image=cv2.imdecode(np.frombuffer(jpg,np.uint8),1)
            require(image.shape==(1280,1920,3),"JPEG shape")
            if j==0:
                png=(loader.FRONT/f"0065{raw:03}.png").read_bytes()
                png_digest.update(sha256(png).digest())
                frame=cv2.imdecode(np.frombuffer(png,np.uint8),1)
                require(np.array_equal(frame,image),f"legacy PNG source changed {raw}")
                z=frame[:,:,::-1].astype("<u2")
                sums=z[::2,::2]+z[::2,1::2]+z[1::2,::2]+z[1::2,1::2]
                b=sums.tobytes()
                if raw in EXTRA:
                    k=extra_key(raw)
                    extra[k]=put(ROOT/k,b)
                    storage+=len(b)
                else:
                    require(sha(b)==old[loader._key(raw,camera,True)],f"legacy sum {raw}")
            else:
                rect=cv2.remap(image,mx,my,cv2.INTER_LINEAR)
                require(sha(rect[:,:,::-1].copy().tobytes())==old[loader._key(raw,camera,False)],
                        f"rectified side {raw} {camera}")
    require(receipt["input_jpeg_digest_camera_then_raw"]==jpeg_digest.hexdigest(),"raw digest")
    require(sha(encoded(extra))==PIN,"supplement differs from expected legacy sums")
    put(MANIFEST,encoded(extra))
    # Resolve every training tensor through the exact runtime path and
    # verify the old and new files under their own pinned hashes.
    check=sha256()
    for cam in CAMS:
        for raw in range(199):
            x=get_rgb(raw,cam)
            require(x.shape==(3,640,960) and x.is_contiguous() and x.dtype==torch.float32
                    and x.device.type=="cpu" and not x.requires_grad and 0<=x.min()<=x.max()<=1,
                    f"training tensor {raw} {cam}")
            check.update(sha256(x.numpy().tobytes()).digest())
    require(storage==39*960*640*6 and not torch.cuda.is_initialized(),"unexpected build state")
    info=dict(**binding(),status="VERIFIED",old_front_matched=160,new_bytes=storage,
              legacy_png_digest=png_digest.hexdigest(),jpeg_digest=jpeg_digest.hexdigest(),
              tensor_digest=check.hexdigest(),opencv=cv2.__version__,
              digest_order="SHA256 of ordered binary SHA256s, camera then raw",
              front="Unrectified RGB 2x2 uint16 sums divided by 1020",
              sides="Brown remap RGB uint8 divided by 255")
    put(ROOT/"verified.json",encoded(info))
    print(json.dumps(info))


def main():
    import argparse
    import subprocess
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",action="store_true")
    args=p.parse_args()
    if args.build:
        subprocess.run(["df","-B1","-T","/",str(HERE),str(W)],check=True)
        build()
    else:
        print(json.dumps(binding()))


if __name__=="__main__":
    main()
