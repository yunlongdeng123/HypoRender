"""Trace the observed right-camera line discrepancy upstream of C composition."""
import json, numpy as np
from pathlib import Path
import a3_reference as a
from line_audit import measure, WEIGHTS
from schedule import HERE, MODEL, sha, require

def run():
    out=HERE/"gpu_runs/delete_a3_probe01/q_right"
    doc=a.finish(out)
    require(doc["camera"]=="front_right" and doc["checkpoint"]==MODEL and doc["calls"]==1
            and doc["rows"][0]["raw"]==90 and (out/"replay.json").is_file(),"Wrong probe")
    root=out.parent/"native"/"delete_a3"/"front_right"/"raw090"
    x,y,z=[a.pixels(p,"RGB") for p in (root/"base.png",root/"native.png",out/"frames/raw090.png")]
    mask=measure(x,y,z,return_mask=True)
    require(mask.sum()>0,"Empty support")
    job,=a.read(out/"manifest.json")["jobs"]
    pre,post=[a.q.rgb(out/job[name]) for name in ("primary","output")]
    def luma(img):
        return (a.c.aligned_delta(img,np.zeros_like(img))[mask]*255) @ WEIGHTS
    first,last=luma(pre),luma(post)
    gain=(a.c.aligned_delta(post,pre)[mask]*255) @ WEIGHTS
    with np.load(root/"layers.npz",allow_pickle=False) as layers:
        ratio=layers["static_visible"][mask]/layers["static_alpha"][mask]
        rgb,delta=a.c.visible_transfer(layers,a.c.aligned_delta(post,pre))
        require(np.array_equal(a.c.rgb8(rgb),z),"Composition mismatch")
    def stat(arr):
        return dict(mean=round(float(arr.mean()),6),minimum=round(float(arr.min()),6),
                    p05=round(float(np.percentile(arr,5)),6),p95=round(float(np.percentile(arr,95)),6))
    require(np.allclose(last-first,gain,atol=1e-4) and np.allclose(
            delta[mask]*255 @ WEIGHTS,ratio*gain,atol=1e-4),"Transport changed")
    return dict(camera=doc["camera"],raw=90,checkpoint=MODEL,case=doc["case"],
                count=int(mask.sum()),input_luma=stat(first),prediction_luma=stat(last),
                prediction_gain=stat(gain),gain_above_25=int((gain>25).sum()),
                visible_fraction=stat(ratio),final_gain=stat((z[mask]*1.-y[mask]) @ WEIGHTS),
                native=sha(root/"native.png"),proof=sha(out/"complete.json"),
                source=sha(out/job["primary"]),prediction=sha(out/job["output"]),
                script=sha(__file__),mask_script=sha(HERE/"line_audit.py"),verified=True)

if __name__=="__main__":
    print(json.dumps(run(),indent=1,allow_nan=False))
