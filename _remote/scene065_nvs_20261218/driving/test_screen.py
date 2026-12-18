"""Run with python -B test_screen.py, optionally --archive-root <workspace>."""
from pathlib import Path
from copy import deepcopy
from statistics import mean
import argparse
import json

import numpy as np

import keep_probe as k
import uniad_four as u

HERE = Path(__file__).resolve().parent


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("bad sample passed")


def replay(root):
    a,b,report = (k.read(HERE/n) for n in ("validate.json","four.json","uniad_preflight.json"))
    assert a["pins"]==b["pins"]==report["pins"] and [r["raw"] for r in b["rows"]]==k.FOUR
    assert [r["views"] for r in b["rows"]]==a["views"]
    assert b["network"]["weights"]==k.WEIGHTS and report["actual_forwards"]==0
    assert report["checkpoint_sha256"]==u.WEIGHT and not report["release"] and not b["release"]
    assert [r["raw"] for r in report["rows"]]==k.FOUR and all(r["reset"] for r in b["rows"])
    assert max(g["pose_error"] for r in report["rows"] for g in r["geometry"])<1e-8
    for r in report["rows"]:
        for c in (*k.CAMS,*u.REAR):
            assert len({r["rgb"][branch][c] for branch in k.BRANCHES})==(1 if c in u.REAR else 3)
    for r in b["rows"]:
        o = r["observations"]
        checks = {q:k.compare(o["real"],o[q]) for q in ("native","recam")}
        assert r["checks"]==checks and k.verdict(**checks)==r["decision"]
    ratios = {}
    for stage in ("native","recam"):
        rows = [r["checks"][stage] for r in b["rows"]]
        ratios[stage] = dict(matches=sum(x["matched"] for x in rows),
                             reference=sum(x["reference"] for x in rows),
                             speed_mae_mps=mean(x["speed_abs_mps"] for x in rows))
    K = np.eye(3)
    T = np.eye(4).tolist()
    v = dict(camera=k.CAMS[0],raw=51,timestamp_s=1.,condition_timestamp_s=1.,source_timestamp_s=1.,
             K_native=K,pixel_resampling_affine=k.AFFINE,K_processed_pixel_center=k.AFFINE@K,
             T_source_world_from_camera=T, T_target_world_from_camera=deepcopy(T),
             lateral_offset_m=0,source_target_pose_max_error=0)
    m = dict(camera=k.CAMS[0],raw=51,donor_raw=51,offset_m=0,stage="recam")
    k.pin(51,k.CAMS[0],v,m)
    shifted = deepcopy(T)
    shifted[0][3] = 1.
    bad = (dict(lateral_offset_m=1.),dict(T_target_world_from_camera=shifted),
           dict(camera=k.CAMS[1]),dict(source_timestamp_s=1.01),dict(pixel_resampling_affine=K))
    for patch in bad:
        reject(k.pin,51,k.CAMS[0],dict(v,**patch),m)
    reject(k.pin,51,k.CAMS[0],v,dict(m,donor_raw=52))
    reject(k.pin,51,k.CAMS[0],v,dict(m,stage="delete_recam"))
    answer = dict(recomputed_detections_and_speed=ratios,negative_cases=7,
                  four_sha256=k.sha(HERE/"four.json"),uniad_forward_count=0)
    if root:
        import guard_world
        screen = guard_world.summarize(root)
        assert screen == k.read(HERE/"task_screen.json")
        assert [r["regression"] for r in screen["rows"]]==[["added"]]+[["speed_abs_mps"]]*3
        for r,obs in zip(screen["rows"],b["rows"]):
            ped = next(g for g in r["protected"] if g["name"]=="pedestrian_31")
            assert not any(ped["matched"].values()) and not ped["allow_pseudo_label"]
            assert not ped["centre_blocked_by_label"] and ped["review"]=="reference_blind_spot"
            x = obs["checks"]["native"]
            assert guard_world.decide(x,x,[ped],[])[0]=="unknown_review_visibility"
        assert guard_world.decide(x,x,[],[])[0]=="candidate_for_review"
        answer["protected_pedestrian_31"] = len(screen["rows"])
        follow = k.policy(root/"_remote/scene065_edit_20261213/progressive/full_vision_rgb.py")
        for r in b["rows"]:
            for obs in r["observations"].values():
                assert follow().act([x for x in obs["detections"] if x[1] in (3,6,8)])==obs["policy"]
        src = root/"_remote/hugsim_control_alignment_20261207"
        trace = src/"gpu_extracted/gpu_job"/u.TRACE
        g = u.read_geometry(root/"_remote/hugsim_alignment_20261206/restore_assets/data",src/"gpu_job",trace)
        errors = []
        for i,row in zip(k.FOUR,report["rows"]):
            p,checks = u.packet(g,i)
            assert p["command"]==2 and len(p["cam_params"])==6
            errors.extend(x["pose_error"] for x in checks)
            for j,c in enumerate(k.CAMS):
                v = g[1][i,c]
                K = np.asarray(v["K"],dtype="<f8")
                T = np.asarray(v["T_source_world_from_camera"],dtype="<f8")
                assert k.digest(T.tobytes()+K.tobytes())==a["views"][k.FOUR.index(i)][j]["calibration"]
        # Check the parser on archived real policy outputs. A self-comparison
        # tests only the measurement, never the current network or its quality.
        old = [k.read(f) for f in sorted((trace.parents[1]/"policy").glob("*.json"))]
        assert len(old)>1 and all(u.score(row,row)["ade_m"]==0 for row in old)
        reject(u.score,old[0],old[1])
        reject(u.score,old[0],dict(old[0],fabricated=True))
        answer.update(negative_cases=9,follow_actions_replayed=12,max_pose_error=max(errors),
                      archived_plan_self_checks=len(old))
    return answer


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run test_screen.py without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root",type=Path)
    print(json.dumps(replay(parser.parse_args().archive_root),indent=2))
