"""Evaluate same-exposure, visibility-checked reprojection followed by ReCam.

Run from metric/progressive with drivingeditor Python -B and no visible GPU.
The first window scores its final donor range [0,98], validating all 121 frames.
Full uses the same split at raw099 as lateral_eval and produces a review MP4.
"""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import lateral_eval as ref
from lateral_eval import HERE, MODEL, NATIVE, read, sha, png, processed, require, rgb, mae, median


CASE, CAM = "right025", "front_left"
TOP = HERE/"lateral_warp02"
BASE = TOP/CASE/CAM
ROOT = HERE/"gpu_runs"/(CASE+"_full01")
OUTPUT = BASE/"evaluation"
ROUTE = "scene065_lateral_warp_v1"
METHOD = "warp_to_surface_35k"


def verify_window(start, index, gate, stream):
    import lateral_warp_queue as runner
    folder = BASE/str(start)
    path = folder/"formal/complete.json"
    d = read(path)
    ident = d["identity"]
    pair = read(folder/"pair.json", ident["pair_sha256"])
    # The controller wraps warp_pair and replaces only its code signature.
    require(pair == runner.pair(start, files=True) and pair["code"] == gate["code"] == ident["code"]
            and pair["warp_sha256"] == sha(BASE/"complete.json") and not pair["source_is_condition"]
            and ident["route"] == pair["route"] == ROUTE and ident["method"] == pair["method"] == METHOD
            and ident["camera"] == pair["camera"] == CAM and ident["case"] == pair["case"] == CASE
            and ident["checkpoint_sha256"] == pair["checkpoint_sha256"] == MODEL
            and ident["raw_start"] == pair["raw_start"] == start and Path(d["pair_path"]) == folder/"pair.json"
            and ident["seed"] == ident["offset_m"] == pair["lateral_offset_m"] == 0, "Warp identity")
    require(d["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and d["phase"] == "formal"
            and d["finite_model_outputs"] == ident["steps"] == len(d["calls"]) == 50
            and d["real_cuda_sampling_seconds"] == sum(r["cuda_seconds"] for r in d["calls"]) > 0
            and d["performance"]["vae_hits"] == 0 and d["performance"]["vae_calls"] == 2
            and len(d["frames"]) == len(pair["rows"]) == 121, "Incomplete formal window")
    source, original, original_sha = ref.baseline(CAM, start)
    legacy, = [r for r in index["windows"] if r["start"] == start]
    physical = read(legacy["pair"], legacy["pair_sha256"])
    require(original_sha == pair["keep_complete_sha256"] and pair["edited_pair_sha256"] == legacy["pair_sha256"]
            and sha(legacy["receipt"]) == legacy["receipt_sha256"] and physical["method"] == "native",
            "Changed reference or physical control")
    changes = dict(keep=original_sha, parent=legacy["receipt_sha256"], trial=sha(path),
                   cuda_s=d["real_cuda_sampling_seconds"], pair_sha256=ident["pair_sha256"])
    if stream:
        w, = [r for r in stream["windows"] if r["start"] == start]
        require(w["steps"] == 50 and w["job"] == "formal" and w["pair_sha256"] == ident["pair_sha256"]
                and w["receipt_sha256"] == changes["trial"] and w["cuda_s"] == changes["cuda_s"],
                "Unbound stream")
    return source, original, physical, pair, d, changes


def measure(raw, n0, n1, before, after):
    score = ref.motion.evaluate(n0, n1, before, after, CAM, raw)
    if not 52 <= raw <= 66:
        score.pop("pole", None)
    return score


def displacement(rows, field):
    observed = [r[field] for r in rows if field in r]
    supported = [s for s in observed if s["reliable"]]
    return dict(sampled=len(observed), supported=len(supported),
                displacement_ratio=median(s["retention"] for s in supported),
                median_epe=median(s["epe_px"] for s in supported))


def compare(mode):
    require(mode in ("first", "full") and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    starts = [0] if mode == "first" else [0,78]
    # Fail closed before importing the controller or touching evaluation/.
    for start in starts:
        require((BASE/str(start)/"formal/complete.json").is_file(), f"No formal warp receipt at {start}")
    gate_path = TOP/"gate.json"
    gate = read(gate_path)
    require(gate["verified"] and gate["matched_rgb"] == 121 and gate["latent_pairs_exact"]
            and gate["real_cuda_s"] >= 600 and gate["code"]["metrics"] == sha(__file__)
            and gate["training"] == 0, "Warp smoke gate")
    stream = None
    if mode == "full":
        stream = read(BASE/"stream.json")
        require(stream["verified"] and stream["case"] == CASE and stream["camera"] == CAM
                and stream["source"] == "visibility_checked_warp" and stream["condition"] == "surface_35k"
                and stream["checkpoint"] == MODEL and stream["driver"] == gate["code"]["runner"]
                and stream["gate"] == sha(gate_path) and stream["training"] == 0
                and stream["first_of_second"] == 99 and stream["frames"] == 199
                and [r["start"] for r in stream["windows"]] == starts, "Stream provenance")
    index = read(ROOT/"tri"/CAM/"stream.json")
    require(index["verified"] and index["camera"] == CAM and index["case"] == CASE
            and index["checkpoint"] == MODEL, "Wrong lateral control")
    board = ref.Scene(CASE)
    rows, files, windows, seen = [], [], {}, {}
    conditions, outputs, previous = [], [], None
    for start in starts:
        source, original, physical, pair, trial, change = verify_window(start, index, gate, stream)
        windows[start] = change
        for j,r in enumerate(trial["frames"]):
            i = start+j
            q, un, raw = pair["rows"][j], source["rows"][j], physical["rows"][j]
            require(q["raw"] == un["raw"] == raw["raw"] == i and q["camera"] == CAM
                    and r["key"] == q["key"] == f"raw{i:03d}" and r["step"] == r["index"] == j
                    and q["timestamp_s"] == r["timestamp_s"] == i/10, "Retimed output")
            identity = tuple(q[k]["rgb_sha256"] for k in ("source","condition"))
            require(seen.setdefault(i,identity) == identity, "Changed overlap")
            y = rgb(r)
            if start != (0 if i < 99 else 78):
                continue
            files.append((Path(r["path"]), r["sha256"]))
            # Ground the expected displacement in unmodified physical 35K
            # captures. Neither a warped photograph nor a repaired RGB is
            # evidence for what the target camera should have observed.
            n0, n1, photo, cond, y0 = map(rgb, (un["condition"],raw["condition"],un["source"],
                                              q["condition"],original["frames"][j]))
            shifted = not np.array_equal(n0,n1)
            require(shifted == (20 < i < 96) == (not q["same_pose"]) and
                    (shifted or q["source"] == un["source"]), "Unexpected physical support")
            row = dict(raw=i, shifted=shifted, mae_keep=mae(y0,y), mae_condition=mae(y,cond))
            if previous is not None:
                row["temporal_mae"] = mae(previous,y)
            previous = y
            if shifted and (i%3 == 0 or 53 <= i <= 64):
                row["motion"] = measure(i,n0,n1,y0,y)
                row["source_motion"] = measure(i,n0,n1,photo,rgb(q["source"]))
            if not shifted:
                row.update(mae_actual=mae(y,photo), keep_mae_actual=mae(y0,photo))
                if 128 <= i <= 160:
                    folder = ROOT/f"native/{CASE}/{CAM}/raw{i:03d}"
                    item = read(folder/"receipt.json")
                    board.calibration(i,CAM,item)
                    owner = processed(png(folder/"owner.png",item["files"]["owner.png"],True,NATIVE),True)
                    row["actors"] = {}
                    for name in ("a10","a1"):
                        mask = owner == board.owner_ids[name]
                        if mask.sum() >= 80:
                            row["actors"][name] = {k:ref.actor(x,photo,mask) for k,x in
                                (("actual",photo),("native",cond),("keep",y0),("edited",y))}
            conditions.append(ref.half(ref.half(cond)))
            outputs.append(ref.half(ref.half(y)))
            rows.append(row)
    end = 99 if mode == "first" else 199
    require([r["raw"] for r in rows] == list(range(end)) and len(seen) == starts[-1]+121,
            "Invalid donor coverage")
    for j,row in enumerate(rows):
        lag = ref.lag_score(conditions,outputs[j],j)
        if lag and lag["mismatch"]:
            row["lag"] = lag
    returned = [r for r in rows if r["raw"] >= 96]
    stats = displacement(rows,"motion")
    stats.update(returned_mae_original=median(r["mae_keep"] for r in returned),
                 returned_mae_actual=median(r["mae_actual"] for r in returned),
                 reference_mae_actual=median(r["keep_mae_actual"] for r in returned),
                 suspect=[r["raw"] for r in rows if "lag" in r],
                 temporal=median(r.get("temporal_mae") for r in rows))
    ratio = stats["displacement_ratio"]
    advance = stats["supported"] >= 6 and ratio is not None and .55 <= ratio <= 1.45
    report = dict(case=CASE,camera=CAM,route="warp",checkpoint=MODEL,windows=windows,
                  raw=[0,end-1],count=end,stats=stats,rows=rows,source_stats=displacement(rows,"source_motion"),
                  gate_sha256=sha(gate_path),warp_sha256=sha(BASE/"complete.json"),code=sha(__file__),
                  eval_code=sha(ref.__file__),motion_code=sha(ref.motion.__file__),cross_view_checked=False,
                  motion_gate=dict(advance=advance,min_supported=6,displacement_band=[.55,1.45],
                                   visual_acceptance=False))
    return report, files


def run(mode):
    report,files = compare(mode)
    dest = OUTPUT/f"warp_{mode}.json"
    if mode == "full":
        from gpu_review import CLIPS
        codec = CLIPS["recam"]
        name = f"{CASE}_{CAM}_warp"
        media = OUTPUT/"media"
        media.mkdir(parents=True, exist_ok=True)
        stream_sha = sha(BASE/"stream.json")
        if dest.exists():
            video = read(dest)["video"]
            require(video["file"] == name+".mp4" and video["stream_sha256"] == stream_sha
                    and video["sha256"] == sha(media/video["file"]), "Changed prior movie")
        else:
            video = codec.encode(codec.ffmpeg_path(),media,name,[name],{name:files})
            video.update(case=CASE,camera=CAM,method="recam",source="visibility_checked_warp",
                         stream_sha256=stream_sha)
        report["video"] = video
    ref.save(dest,report)
    print(CASE,CAM,"warp",mode,report["stats"],report["motion_gate"],flush=True)
    print("source",report["source_stats"],"pole",report["rows"][58]["motion"]["pole"],flush=True)
    if mode == "full":
        print("cars",report["rows"][145]["actors"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("first","full"))
    run(p.parse_args().mode)
