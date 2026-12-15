"""Four-frame, same-exposure native visible-contribution Qwen composition.

Use compose(raw, prediction) before the separate vehicle compositor.
Calling this module alone tests zero residual and a signed perturbation.
No predictions, pairs or model artifacts are written.
"""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
STATIC = HERE/"quick_qwen01/static"
PIN = "b36c28263d1b46fde51a2f569c22617cb3c718c0eecd10344541dcdb139d5ac6"
sys.path.insert(0,str(HERE.parent/"gpu_eval"))
from qwen_surface import aligned_delta, visible_transfer, require, rgb8
from tri_observation import sha, digest, read, png, NATIVE
from tri_audit import processed
import lateral_assess as pole
import lateral_quality as motion

cv2.setNumThreads(1)


def rgb(value):
    if isinstance(value,(str,Path)):
        with Image.open(value) as im:
            return np.asarray(im.convert("RGB"))
    if isinstance(value,Image.Image):
        return np.asarray(value.convert("RGB"))
    return np.asarray(value)


def geometry(i,base,native,result,photo,visible):
    """Evaluate actual displacement against native edit, not against the reference."""
    before,target,after=map(processed,(base,native,result))
    measure=motion.evaluate(before,target,photo,after,"front_left",i)
    measure.pop("pole")
    def gradient(x):
        img=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
        g=np.hypot(cv2.Sobel(img,cv2.CV_32F,1,0),cv2.Sobel(img,cv2.CV_32F,0,1))/8
        return pole.rnd(g[visible].mean())
    data=dict(motion=measure,gradient_native=gradient(native),gradient_composite=gradient(result),
              photo_mae_same_pose=pole.rnd(abs(after.astype(float)-photo).mean()) if i==145 else None)
    if i==58:
        track=pole.tracks(after,155)
        ref=pole.tracks(photo,155)[0]
        expected=pole.tracks(target,155)[0]-pole.tracks(before,155)[0]
        use=np.isfinite(track[0]+ref+expected)&(abs(expected)>4)
        shift=track[0][use]-ref[use]
        data["shaft"]=dict(rows=int(use.sum()),dx_photo_px=pole.rnd(np.median(shift)) if len(shift) else None,
            retention=pole.rnd(np.median(shift/expected[use])) if len(shift) else None,**pole.morphology(track))
    return data


def compose(raw,prediction):
    require(type(raw) is int and raw in (39,58,77,145),"Expected one of the four test frames")
    manifest=read(STATIC/"complete.json",PIN)
    row,=[r for r in manifest["rows"] if r["raw"]==raw]
    key=f"raw{raw:03d}"
    folder=HERE/"gpu_runs/right025_full01/native/right025/front_left"/key
    receipt=read(folder/"receipt.json",row["receipt_sha256"])
    path=STATIC/(key+"_layers.npz")
    require(sha(path)==row["layers_sha256"] and sha(manifest["reference"])==manifest["reference_sha256"]
            and receipt["raw"]==raw and receipt["exposure"]==row["exposure"],"Static evidence")
    primary=png(row["primary"],row["sha256"],size=(1536,1024))
    pred=rgb(prediction)
    require(pred.dtype==np.uint8 and pred.shape==primary.shape,"Qwen must return 1536x1024 RGB")
    with np.load(path,allow_pickle=False) as z:
        layers={k:z[k] for k in z.files}
    native=layers["native"]
    require(np.array_equal(native,png(folder/"native.png",row["native_sha256"],size=NATIVE))
            and np.array_equal(layers["owner"],png(folder/"owner.png",receipt["files"]["owner.png"],True,NATIVE)),
            "Native drift")
    signed=aligned_delta(pred,primary)
    full,_=visible_transfer(layers,signed)
    # Rebase the quantised delta onto the exact recorded GPU pixels. This
    # preserves zero-edit identity even on CPU/GPU rounding differences.
    correction=rgb8(full).astype(np.int16)-rgb8(layers["rgb_linear"])
    protected=layers["owner"]!=0
    correction[protected]=0
    result=np.clip(native+correction,0,255).astype(np.uint8)
    changed=np.any(result!=native,axis=2)
    require(not (changed&protected).any() and not (changed&(layers["static_visible"]<=0)).any(),
            "Static edit crossed a foreground instance")
    base=png(folder/"base.png",receipt["files"]["base.png"],size=NATIVE)
    release=read(HERE/"lateral_warp02/right025/front_left/complete.json",
          "39cb598d8f8386f7dcb7596243b11e6b40207b252c6a58090b2975546e7b6d17")
    st=0 if raw<121 else 78
    pair=read(HERE/"lateral_surface02/right025/front_left"/str(st)/"pair.json",
              release["pairs_sha256"][str(st)])["rows"][raw-st]
    require(pair["raw"]==raw and pair["target_T"]==receipt["camera"],"Geometry control")
    photo=pole.pixels(pair["source"])
    metrics=dict(raw=raw,source_sha256=PIN,changed=int(changed.sum()),vehicle_pixels=int(protected.sum()),
                 protected_changed=0,a10_pixels=int((layers["owner"]==11).sum()),prediction_rgb=digest(pred.tobytes()),
                 composite_rgb=digest(result.tobytes()),quality=geometry(raw,base,native,result,photo,~protected))
    return result,metrics


if __name__=="__main__":
    for i in (39,58,77,145):
        primary=rgb(STATIC/f"raw{i:03d}.png")
        ident,zero=compose(i,primary)
        perturbed,check=compose(i,np.clip(primary.astype(np.int16)+[10,-5,3],0,255).astype(np.uint8))
        require(zero["changed"]==0 and check["changed"]>0 and check["protected_changed"]==0,"Closure")
        print(json.dumps(dict(raw=i,zero_delta=zero["changed"],protected=check["vehicle_pixels"],
                              changed=check["changed"],protected_changed=check["protected_changed"])))
