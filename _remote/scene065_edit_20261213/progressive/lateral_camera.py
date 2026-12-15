"""Calibrated, time-dependent ego perturbations for the ReCam pose input.

Experimental interface only. The frozen public model was trained on constant
lateral translations. Retain its positive-right *camera displacement* sign.
Only same-clock, unrotated scene-065 lateral perturbations are accepted.
"""
import hashlib
import warnings
import numpy as np


def displacement(source,target,delta):
    src=np.asarray(source,dtype=np.float64)
    dst=np.asarray(target,dtype=np.float64)
    shift=np.asarray(delta,dtype=np.float64)
    check=lambda a,b:np.allclose(a,b,atol=1e-7,rtol=0)
    if (src.shape!=(4,4) or dst.shape!=(4,4) or shift.shape!=(3,) or
        not check(src[3],[0,0,0,1]) or not check(dst[3],src[3]) or
        not check(src[:3,:3].T@src[:3,:3],np.eye(3)) or
        abs(np.linalg.det(src[:3,:3])-1)>1e-7 or not check(dst[:3,:3],src[:3,:3]) or
        not check(dst[:3,3]-src[:3,3],shift) or np.linalg.norm(shift)>.500001 or abs(shift[2])>1e-8):
        raise ValueError("Expected a calibrated 0–0.5 m ego translation only")
    return src[:3,:3].T@shift


def poses(rows):
    if len(rows)!=121 or rows[0]["raw"] not in (0,78):
        raise ValueError("Expected an official 121-frame window")
    target=np.tile(np.eye(4,dtype=np.float32)[:3],(62,1,1))
    for j,row in enumerate(rows):
        if row["raw"]!=rows[0]["raw"]+j or row["step"]!=j:
            raise ValueError("Time remapping not allowed")
        d=displacement(row["source_T"],row["target_T"],row["ego_delta_m"])
        if j%4==0:target[j//4,:,3]=d
    return target.reshape(62,12)


def run():
    import json
    from pathlib import Path
    import torch
    import lateral_sample as base
    from tri_observation import Scene
    from recamdriving.camera import build_lateral_camera_condition as scalar
    from recamdriving.constants import TRAINING_OFFSETS_METERS
    from tri_run import HERE,require,sha,read,MODEL,immutable
    out=HERE/"lateral_camera01"
    code=sha(__file__)
    results={}
    for case in base.CASES:
        scene=Scene(case)
        cases={}
        for cam in base.CAM:
            folder=HERE/"gpu_runs"/(case+"_full01")/"native"/case/cam
            index=read(folder/"complete.json")
            require(index["checkpoint"]==MODEL and len(index["rows"])==199,"Missing native render")
            rows=[]
            for i,r in enumerate(index["rows"]):
                scene.calibration(i,cam,r)
                src=np.array(scene.photos[i,cam]["T_source_world_from_camera"])
                src[:3,3]+=scene.origins[i]
                rows.append(dict(raw=i,source_T=src.tolist(),target_T=r["camera"],ego_delta_m=r["edit"]["ego_delta"]))
            windows=[]
            for st in [0,78]:
                selected=[dict(row,step=i) for i,row in enumerate(rows[st:st+121])]
                x=poses(selected)
                require(np.max(abs(x[31:]-np.eye(4)[:3].reshape(1,12)))==0,"Nonzero source")
                tensor=torch.tensor(x,dtype=torch.bfloat16)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",UserWarning)
                    zero=scalar(0.,dtype=torch.bfloat16)
                    for offset in (-.5,-.25,0.,.25,.5):
                        test=zero.clone()
                        test[:31,3]=offset
                        require(torch.equal(test,scalar(offset,dtype=torch.bfloat16)),"Sign changed")
                active=(tensor!=zero).any(1).nonzero().flatten().tolist()
                require(active==[j for j in range(31) if 20<st+j*4<96],"Latent timing")
                projected=tensor.float().numpy()[:31].reshape(31,3,4)[:,:,3]
                err=max(float(np.linalg.norm(np.array(selected[j*4]["source_T"])[:3,:3]@d-
                                             selected[j*4]["ego_delta_m"])) for j,d in enumerate(projected))
                require(err<.0016,"Camera projection error")
                windows.append(dict(start=st,active_indices=active,active_raw=[st+j*4 for j in active],
                    bf16_sha256=hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest(),
                    max_world_bf16_error_m=err))
                if case=="right025" and cam=="front_left":
                    old=read(HERE/"lateral_actual01"/case/cam/str(st)/"pair.json")
                    new=read(HERE/"lateral_surface02"/case/cam/str(st)/"pair.json")
                    require(np.array_equal(x,poses(old["rows"])) and
                            np.array_equal(x,poses(new["rows"])),"Mismatched pair projection")
            mid=rows[58]
            delta=displacement(mid["source_T"],mid["target_T"],mid["ego_delta_m"])
            cases[cam]=dict(raw058_m=delta.tolist(),windows=windows,native_manifest=sha(folder/"complete.json"))
        results[case]=cases
    report=dict(verified=True,code=code,checkpoint=MODEL,trained_offsets=list(TRAINING_OFFSETS_METERS),
                convention="optical frame camera displacement, +x right",sampler_used_this_tensor=False,
                gpu_executions=0,rows=results,raw_per_camera=199,shape=[62,12],target_rows=31,
                implementation_sha256=sha(__import__("recamdriving.camera",fromlist=["*"]).__file__))
    immutable(out/"diagnostic.json",report)
    print(json.dumps({cam:q["raw058_m"] for cam,q in results["right025"].items()}))


if __name__=="__main__":run()
