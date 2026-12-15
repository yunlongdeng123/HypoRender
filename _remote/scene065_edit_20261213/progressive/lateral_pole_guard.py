"""Read-only follow-up on frozen six-frame ReCam pole diagnostics.
Run with CUDA_VISIBLE_DEVICES= in metric/progressive. No image files are produced.
"""
import json
import numpy as np
from lateral_pole import HERE, MANIFEST, read, sha, require, frames, pixels, digest, soft, X


PINS = dict(control="249536c8324a499b5a310d3d188265b5b694d92fd632902f592e06b8d2139abf",
            actual="ce8a08aab160cdc937a0c624013d83c2a5faf1f752825c4f474e43e7b12c930b")


def foot_prior(image,support,owner,geom,shift):
    # Only use shifted 35K below the projected ground cutoff if the old
    # generated cylinder still extends visibly into this ground region.
    x,w,h,z = geom
    support_distance = abs(X-x[:,None]-shift)-.5*w[:,None]
    ground = (h[:,None]<-1.94)&(h[:,None]>-2.14)&(support_distance<8)&(owner==0)
    def count(rgb):
        white = (rgb[:,:,2]>170)&(rgb[:,:,0]>125)&(rgb[:,:,2].astype(float)-support[:,:,2]>30)
        return int((white&ground).sum())
    out = image.copy()
    n = count(image)
    if n>.75*w[-1]:
        weight = soft((-h[:,None]-1.89)/.045)*soft((h[:,None]+2.14)/.06)
        weight = weight*soft((10-support_distance)/5)*(owner==0)
        out = np.rint(image+weight[:,:,None]*(support.astype(float)-image)).clip(0,255).astype("uint8")
    changed = np.any(out!=image,axis=2)
    require(not changed[h>=-1.89].any() and not changed[owner!=0].any(), "Foot spill")
    return out,dict(white_ground_before=n,white_ground_after=count(out),modified=int(changed.sum()),
                    before_rgb_sha256=digest(image),candidate_rgb_sha256=digest(out))


def cross_check(image):
    # Diagnostic only. The broad ridge detector jumped to a second bright
    # stripe in raw056. Locate both flanks inside a narrow independent ROI.
    band = image[241:249,270:300,0].astype(int)
    edge = np.diff((band>130).astype(int),axis=1)
    left = np.argmax(edge[:,:14]>0,axis=1)+270.5
    right = np.argmax(edge[:,14:]<0,axis=1)+284.5
    require(np.all((edge[:,:14]>0).any(1)&(edge[:,14:]<0).any(1)), "No independent flank")
    return dict(y=[241,248],red_cutoff=130,centre_px=((left+right)/2).tolist(),width_px=(right-left).tolist(),
                core_red_min=int(band[:,7:22].min()),flanks_red_max=int(band[:,[4,25]].max()))


def check():
    result = dict(originals=PINS,surface_sha256=MANIFEST,foot_test={},published=False)
    for method,pin in PINS.items():
        manifest = read(HERE/"lateral_pole01"/method/"complete.json",pin)
        require(manifest["code_sha256"]["lateral_pole.py"]==sha(HERE/"lateral_pole.py"), "Frozen script changed")
        details = []
        for row,frame in zip(manifest["rows"],frames(method)):
            i,j,geom,rgb,surface,_,owner,*_ = frame
            image = pixels(row)
            require(row["raw"]==i,"Raw index")
            out,metrics = foot_prior(image,surface,owner,geom,row["coverage"]["source_shift_px"])
            details.append(dict(raw=i,**metrics))
            if i==56 and method=="actual":
                result["raw056_actual"]=cross_check(image)
        require(len(details)==6, "Missing frames")
        result["foot_test"][method] = details
    return result


if __name__=="__main__":
    print(json.dumps(check(),sort_keys=True,indent=2,allow_nan=False))
