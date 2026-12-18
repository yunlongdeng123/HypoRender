"""Offline same-pose task diagnostic. Never changes an actor, a label or a baseline.

Use the CPU environment from StreetWorld and the real 199 x 3 KEEP manifests.
Four independent samples are the default. No model downloads and no GPU calls.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

WS = Path("/root/autodl-tmp/_wsjob")
ROOT = WS / "S1_front3_recam199_20261211/recam"
CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
BRANCHES = ("real", "native", "recam")
FOUR = [39, 51, 58, 77]
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
WEIGHTS = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
POLICY = "901a54fe21e1cfaae943c815bfcc9d70ce18e55595328600fda17dddb0af781d"
AFFINE = np.array([[832/480, 0, (832/480-1)/2], [0, 555/320, (555/320-1)/2-38], [0, 0, 1]])


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(raw, cam, v, merged):
    """Fail closed on a nonzero intervention, a new clock, a pose swap or a crop."""
    require(raw == v["raw"] == merged["raw"] == merged["donor_raw"] and
            cam == v["camera"] == merged["camera"], "camera, donor or frame mismatch")
    require(v["timestamp_s"] == v["condition_timestamp_s"] == v["source_timestamp_s"]
            and math.isfinite(v["timestamp_s"]), "different exposures")
    require(merged["stage"] == "recam" and v["lateral_offset_m"] == merged["offset_m"] ==
            v["source_target_pose_max_error"] == 0, "not a same-pose keep pair")
    pose = np.asarray(v["T_source_world_from_camera"])
    require(pose.shape == (4, 4) and np.isfinite(pose).all() and
            np.array_equal(pose, v["T_target_world_from_camera"]) and
            np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), rtol=0, atol=1e-6) and
            np.linalg.det(pose[:3, :3]) > .999 and np.array_equal(pose[3], [0, 0, 0, 1]),
            "invalid source or changed target")
    K = np.asarray(v["K_native"])
    require(K.shape == (3, 3) and np.isfinite(K).all() and
            np.allclose(AFFINE, v["pixel_resampling_affine"], rtol=0, atol=1e-8) and
            np.allclose(AFFINE @ K, v["K_processed_pixel_center"], rtol=0, atol=1e-7),
            "crop or calibration changed")
    if cam == CAMS[1]:
        require(abs(K[0, 0]-520.4241797641531) < .001 and abs(K[0, 2]-238.7396659686761) < .001,
                "unsupported front camera for Follow")
    return digest(pose.astype("<f8").tobytes()+K.astype("<f8").tobytes())


def book(root):
    src = root/"prepared/keep/manifest.json"
    source = read(src)
    require(source["identity"]["checkpoint_sha256"] == MODEL and len(source["rows"]) == 597,
            "wrong 35K source")
    by_key = {(v["raw"], v["camera"]):v for v in source["rows"]}
    pins = {"keep":sha(src)}
    pairs = {}
    for c in CAMS:
        path = root/"merged/keep"/c/"complete.json"
        result = read(path)
        require(result["route"] == "keep" and result["status"] == "RECAM_199_COMPLETE" and
                result["camera"] == c and result["source_manifest_sha256"] == pins["keep"] and
                result["checkpoint_sha256"] == MODEL and result["all_frames_true_native_model_output"]
                and result["physical_offset_m"] == 0 and result["source_is_actual_reference"] and
                len(result["rows"]) == 199, "stale or edited release")
        pins[c] = sha(path)
        for i, m in enumerate(result["rows"]):
            v = by_key[i,c]
            calibration = pin(i,c,v,m)
            pairs[i,c] = (v,m,calibration)
    return pins,pairs


def image(path, filehash, rgbhash):
    require(sha(path) == filehash, "changed image "+str(path))
    with Image.open(path) as im:
        require(im.mode == "RGB" and im.size == (832,480) and digest(im.tobytes()) == rgbhash,
                "wrong pixels")
        # Restore native camera coordinates, without stretching cropped rows.
        # PIL uses pixel-corner coordinates for this output-to-input transform.
        return np.array(im.transform((480,320), Image.Transform.AFFINE, (832/480,0,0,0,555/320,-38),
                        Image.Resampling.BILINEAR, fillcolor=(0,0,0)))


def inputs(row):
    v,m,calibration = row
    frames = [image(v[k]["path"],v[k]["sha256"],v[k]["rgb_sha256"]) for k in ("source","condition")]
    frames.append(image(m["frame_path"],m["frame_sha256"],m["frame_rgb_sha256"]))
    return frames, dict(camera=v["camera"], timestamp_s=v["timestamp_s"], calibration=calibration,
                        rgb_after_restore={key:digest(im.tobytes()) for key,im in zip(BRANCHES,frames)})


def policy(path):
    require(digest(path.read_bytes().replace(b"\r\n", b"\n")) == POLICY, "unknown Follow source")
    spec = importlib.util.spec_from_file_location("_fixed_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Follow


def network(weight_path):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only, set CUDA_VISIBLE_DEVICES empty")
    import torch
    import torchvision
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = weight_path or Path(torch.hub.get_dir())/"checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    require(sha(weights) == WEIGHTS, "SSDLite identity")
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=91)
    model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True), strict=True)
    model.eval()
    @torch.inference_mode()
    def infer(rgb):
        # Keep the same six crops used by full_vision_rgb.py. Pedestrian
        # predictions are audited separately, never added to the policy.
        boxes = [(0,0,480,320)]*3+[(144,108,336,236),(192,144,288,208),(208,152,272,200)]
        crops = [*rgb, *(rgb[1][t:b,l:r] for l,t,r,b in boxes[3:])]
        batch = [torch.from_numpy(c.copy()).permute(2,0,1).float()/255 for c in crops]
        out = []
        for k, pred in enumerate(model(batch)):
            l,t = boxes[k][:2]
            for label, confidence, xyxy in zip(pred["labels"].tolist(),pred["scores"].tolist(),pred["boxes"].tolist()):
                if confidence >= .30 and label in (1,3,6,8):
                    x,y,u,v = xyxy
                    out.append([k,label,confidence,x+l,y+t,u+l,v+t])
        return out
    return infer, dict(weights=WEIGHTS,torch=torch.__version__,torchvision=torchvision.__version__)


def iou(a,b):
    x,y,u,v = a[3:]
    X,Y,U,V = b[3:]
    overlap = max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
    return overlap/max(1e-9,(u-x)*(v-y)+(U-X)*(V-Y)-overlap)


def compare(ref, other):
    # Audit full-image detections only. Never count zoom crops as extra views.
    lhs = [x for x in ref["detections"] if x[0] < 3]
    rhs = [x for x in other["detections"] if x[0] < 3]
    edges = sorted(((iou(a,b),i,j) for i,a in enumerate(lhs) for j,b in enumerate(rhs)
                    if a[:2] == b[:2]), reverse=True)
    seen,used,set_iou = set(),set(),[]
    for overlap,i,j in edges:
        if overlap >= .5 and i not in seen and j not in used:
            seen.add(i)
            used.add(j)
            set_iou.append(overlap)
    loss = [a for i,a in enumerate(lhs) if i not in seen]
    a,b = ref["policy"],other["policy"]
    return dict(reference=len(lhs),candidate=len(rhs),matched=len(seen),missing=len(loss),
                added=len(rhs)-len(used),iou=mean(set_iou) if seen else None,
                unmatched_real=[[int(x[0]),int(x[1])] for x in loss],
                person_reference=sum(x[1]==1 for x in lhs),person_unmatched=sum(x[1]==1 for x in loss),
                speed_abs_mps=abs(a["target_mps"]-b["target_mps"]),reason_changed=a["reason"] != b["reason"],
                reference_degraded=a["reason"]=="degraded_stop")


def verdict(native, recam):
    # This is a veto / prioritisation aid for inspection. No automatic release.
    if recam["person_unmatched"]:
        return "inspect_person"
    if not recam["reference"] or recam["reference_degraded"]:
        return "insufficient_reference"
    if any(recam[k] > native[k] for k in ("missing","added","speed_abs_mps","reason_changed")):
        return "inspect_regression"
    return "review_geometry_and_world"


def evaluate(pairs, ticks, infer, follow):
    results = []
    prev = None
    for i in ticks:
        if prev is None or prev != i-1:
            agents = {k:follow() for k in BRANCHES}
        views = [inputs(pairs[i,c]) for c in CAMS]
        obs = {}
        for j,k in enumerate(BRANCHES):
            boxes = infer([v[0][j] for v in views])
            action = agents[k].act([b for b in boxes if b[1] in (3,6,8)])
            obs[k] = dict(detections=boxes,policy=action)
        checks = {k:compare(obs["real"],obs[k]) for k in ("native","recam")}
        results.append(dict(raw=i,reset=prev is None or prev != i-1,views=[v[1] for v in views],
                            observations=obs,checks=checks,decision=verdict(**checks)))
        prev = i
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--follow",type=Path,required=True)
    ap.add_argument("--weights",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--stage",choices=("validate","four","clip"),default="four")
    ap.add_argument("--review",type=Path,help="For clip only. Explicit four-frame visual and physical review")
    args = ap.parse_args()
    require(not args.out.exists(), "choose new receipt path")
    pins,pairs = book(args.root)
    runner = sha(__file__)
    summary = dict(stage=args.stage,pins=pins,script=runner,follow=POLICY,checkpoint=MODEL,
                   same_pose=True,scope="original camera keep only; real-conditioned ReCam; offline",
                   release=False,world_writes=0,planner="RGB Follow target speed, no UniAD forward")
    if args.stage=="clip":
        review = read(args.review)
        report = Path(review["four"])
        origin = read(report)
        require(sha(report)==review["sha256"] and origin["pins"]==pins and origin["stage"]=="four" and
                origin["script"]==runner and [x["raw"] for x in origin["rows"]]==FOUR and
                all(review[k] is True for k in ["appearance","geometry","actors","occlusion"]),
                "four-frame review required")
        summary["review_sha256"] = sha(args.review)
    follow = policy(args.follow)
    if args.stage=="validate":
        summary["views"] = [[inputs(pairs[i,c])[1] for c in CAMS] for i in FOUR]
    else:
        infer,summary["network"] = network(args.weights)
        ticks = FOUR if args.stage=="four" else list(range(48,65))
        summary["rows"] = evaluate(pairs,ticks,infer,follow)
        summary["detector_batches"] = len(ticks)*3
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as fp:
        json.dump(summary,fp,indent=1,allow_nan=False)
    print(json.dumps(dict(sha256=sha(args.out),stage=args.stage,
                          decisions=[x["decision"] for x in summary.get("rows",[])])))


if __name__ == "__main__":
    main()
