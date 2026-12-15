"""Four independent left-front static-layer Qwen inputs. CPU only.

Run from progressive with restricted CPU affinity and CUDA_VISIBLE_DEVICES="".
The frozen rasterizer is read only. A private observer reads per-ray static
weight from its existing Gaussian compositing loop.
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
JOB=HERE/"quick_qwen01/static"
RAWS=(39,58,77,145)
CASE="right025"
CAM="front_left"
CPP="b323b4319afb14454e115b0d688a2e5f1ad60552a4c1c702c4f13a0a08d4b796"
PROMPT=("编辑第一张图像中的独立静态街景层，修复高斯重建造成的模糊、重影、破碎边缘、路面暗斑和漂浮噪点，"
        "恢复自然清晰的路面、树木、天空和远景纹理。严格保留第一张图的当前机位、透视、构图、道路布局、"
        "真实标线、路缘、树木投影、交通设施及电线。保持已有灯杆的数量、位置、宽度、倾斜和连续轮廓，"
        "不得复制或移动物体，不添加车辆、行人和车辆关联阴影。第二张仅提供同一左前摄像头的固定外观、"
        "材质和色彩参考，不复制其构图、物体、标线和阴影位置。输出的空间布局、视角和可见性始终由第一张确定。")


def instrument(be):
    from tri_observation import require,sha
    src=HERE.parent/"splat_metric.cpp"
    require(sha(src)==CPP,"Raster source mismatch")
    code=src.read_text()
    first='extern "C" void render('
    second='int a=(j+x)*3;float f=trans[y][x];'
    require(code.count(first)==code.count(second)==1,"Expected stable rasterizer")
    extra='extern "C" { float native_layers[320*480*4]; }\n'
    tap="""int s4=(j+x)*4;
       native_layers[s4]=weight[0][y][x];
       native_layers[s4+1]=r[y][x]+f*sky[a];
       native_layers[s4+2]=g[y][x]+f*sky[a+1];
       native_layers[s4+3]=b[y][x]+f*sky[a+2];"""
    obs=JOB/"observer.cpp"
    obs.write_text(code.replace(first,extra+first).replace(second,second+tap))
    so=JOB/"observer.so"
    subprocess.run(["g++","-O3","-march=native","-fopenmp","-fPIC","-shared",str(obs),"-o",str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    lib.render.argtypes=be._splat.lib.render.argtypes
    lib.render.restype=None
    be._splat.lib.render=lib.render
    return np.ctypeslib.as_array((ctypes.c_float*(320*480*4)).in_dll(lib,"native_layers")).reshape(320,480,4)


def prepare():
    sys.path[:0]=[str(HERE/"lane_render01"),str(HERE.parent),str(HERE.parent/"gpu_eval")]
    import lane_render as lr
    import qwen_probe as q
    from tri_observation import read,sha,require,png,NATIVE,MODEL,digest
    from qwen_surface import rgb8
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not (JOB/"complete.json").exists(),"Fresh CPU run")
    JOB.mkdir(parents=True,exist_ok=True)
    prior,template,oldref=q.recipe()
    route=lr.Route(HERE/"lane_render01/tri_lane_change.json")
    fixed=route.views[70,"CAM_FRONT_LEFT"]
    photo=png(fixed["image"],fixed["input_sha256"]["image"],size=NATIVE)
    shutil.copyfile(fixed["image"],JOB/"reference.png")
    Image.fromarray(photo[221:253,197:229]).resize((64,64),q.RESIZE).save(JOB/"road64.png")
    (JOB/"prompt.txt").write_text(PROMPT,encoding="utf-8")
    native=HERE/"gpu_runs/right025_full01/native"/CASE/CAM
    top=read(native.parents[2]/"complete.json")
    source=read(native/"complete.json",top["receipts"][CAM])
    require(top["verified"] and MODEL==source["checkpoint"]==top["checkpoint"]==q.SHA
            and source["camera"]==CAM and source["case"]==CASE,"Binding")
    worker=lr.TimedRig(route,0,JOB)
    be=worker.backend
    layers=instrument(be)
    rows=[]
    try:
        for raw in RAWS:
            key=f"raw{raw:03d}"
            rec=source["rows"][raw]
            folder=native/key
            D=lr.translation(rec["edit"]["ego_delta"])
            route.states[CASE,raw]=D@route.original[raw],D,0.
            full=worker.query(raw,CASE)
            require(read(folder/"receipt.json")==rec and full["exposure"]==rec["exposure"]
                    and np.max(abs(full["T_map_camera"]-rec["camera"]))<1e-8
                    and np.max(abs(full["K"]-rec["K"]))<1e-8,"Camera drift")
            original=png(folder/"native.png",rec["files"]["native.png"],size=NATIVE)
            owner=png(folder/"owner.png",rec["files"]["owner.png"],True,NATIVE)
            err=abs(original.astype(float)-full["rgb"])
            visible=layers[:,:,0].copy()
            linear=layers[:,:,1:].copy()
            require(err.mean()<.12 and np.percentile(err,99.9)<=6 and np.mean(owner!=full["owner"])<.005
                    and abs(rgb8(linear).astype(float)-full["rgb"]).max()<=1,"Joint drift")
            solo=be.render(worker.expected@np.linalg.inv(be.T),{},be.tags)
            alpha=solo["alpha"]
            require(not solo["owner"].any() and np.max(abs(layers[:,:,0]-alpha))<2e-4
                    and (visible-alpha).max()<2e-4 and not ((alpha==0)&(visible>0)).any(),"Static weights")
            static=solo["rgb"]
            primary=JOB/(key+".png")
            Image.fromarray(static).save(JOB/(key+"_native.png"))
            Image.fromarray(static).resize((1536,1024),q.RESIZE).save(primary)
            path=JOB/(key+"_layers.npz")
            np.savez_compressed(path,static_visible=visible,static_alpha=alpha,rgb_linear=linear,
                                owner=owner,full_alpha=full["alpha"],native=original)
            row=dict(raw=raw,path=str(primary),sha256=sha(primary),primary=str(primary),
                     raw_sha256=digest(static.tobytes()),native_sha256=rec["files"]["native.png"],
                     layers_sha256=sha(path),exposure=rec["exposure"],receipt_sha256=sha(folder/"receipt.json"),
                     owner_n=int((owner!=0).sum()),a10_n=int((owner==11).sum()),
                     static_weight_error=float(np.max(abs(layers[:,:,0]-alpha))),cpu_mae=float(err.mean()))
            rows.append(row)
            print(key,row,flush=True)
    finally:
        worker.rt.b=worker.backend
        if hasattr(worker.rt,"temp"):
            worker.rt.temp.close()
    out=dict(verified=True,case=CASE,camera=CAM,checkpoint=MODEL,script_sha256=sha(__file__),
             input_size=[1536,1024],model_recipe=prior["model_recipe"],sampling=prior["sampling"],
             seed=42,num_inference_steps=40,history_disabled=True,reference_raw=70,
             reference=str(JOB/"reference.png"),reference_sha256=sha(JOB/"reference.png"),
             prompt=PROMPT,prompt_sha256=sha(JOB/"prompt.txt"),original_prompt=template["prompt"],
             original_reference_sha256=sha(oldref),original_manifest_sha256=q.FROZEN,
             reference_change="Full original left-camera raw070 colour and texture instead of road crop",
             raster_sha256=CPP,observer_sha256=sha(JOB/"observer.cpp"),rows=rows)
    (JOB/"complete.json").write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":
    prepare()
