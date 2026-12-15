"""Recompute CPU controls and audit existing scene-065 evidence.

python -B full_actors.py --live  # read-only SSH, reads owner images in place
python -B full_actors.py         # offline replay from embedded owner summaries
No rendering or inference, no large data transfer. Writes one lightweight JSON.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import full_state as f
from full_state_cases import footprints
from full_actors_merge import Merge
from schedule import CHECKS,require,sha,MODEL,CAM

HERE=Path(__file__).resolve().parent
PROG=CHECKS.parent
OUT=PROG/"gpu/checks"
SINGLE=PROG.parent/"gpu/single/checks"
RECEIPT=OUT/"tri_full_actors.json"
OPS=PROG.parents[1]/"scene065_closed_loop_matrix_20261214/operations.csv"
REMOTE="/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive"
PINS={}


def load(path):
    key=path.relative_to(PROG.parents[1]).as_posix()
    PINS[key]=sha(path)
    return json.loads(path.read_bytes())


def remote(live):
    p=HERE/"full_actors_read.py"
    if live:
        cmd=f"cd {REMOTE} && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 15 /root/autodl-tmp/envs/drivingeditor/bin/python -B -"
        proc=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","wm-vgpu-1011",cmd],
                            input=p.read_bytes(),stdout=subprocess.PIPE,check=True,timeout=120)
        data=json.loads(proc.stdout)
        data["script_sha256"]=sha(p)
    else:
        data=json.loads(RECEIPT.read_bytes())["remote"]
    require(data["script_sha256"]==sha(p) and data["checkpoint"]==MODEL,"Owner review mismatch")
    return data


def deletions(s):
    evidence={a:dict(hashes=[],other_states=0,pedestrians=0,a13=0,a2=0) for a in ("a3","a7")}
    for i in range(199):
        prior=s.compile(s.request(i)).read()
        boxes=footprints(prior)
        for a,result in evidence.items():
            request=s.request(i)
            request["actors"][a]=f.removed()
            trial=s.compile(request)
            state=trial.read()
            keep={name:b for name,b in prior["actors"].items() if name!=a}
            require(state["deleted"]==[a] and state["views"]==prior["views"]
                    and state["actors"]==keep and footprints(state)=={name:b for name,b in boxes.items() if name!=a},
                    "Physical state changed outside the request")
            result["other_states"]+=len(keep)
            result["pedestrians"]+=sum(n.startswith("pedestrian_") for n in keep)
            for n in ("a13","a2"):
                result[n]+=int(n in keep)
            result["hashes"].append(trial.sha256)
    for item in evidence.values():
        item.update(states=199,removed_from_collision=199,pose_changes_other=0,
                    replay_sha256=f.digest(item.pop("hashes")))
    return evidence


def a3(s,proof):
    a=load(OUT/"a3_sequence.json")
    b=load(OUT/"tri_a3_paired.json")
    u=load(OUT/"tri_a3_summary.json")
    h=load(OUT/"tri_a3_handoff.json")
    require(all(d["verified"] and d["checkpoint"]==MODEL and d["case"]=="delete_a3" for d in (a,b,u,h)),
            "Wrong a3 sequence")
    require(u["paired_sha256"]==sha(OUT/"tri_a3_paired.json") and u["handoff_sha256"]==sha(OUT/"tri_a3_handoff.json")
            and a["review_sha256"]==sha(OUT/"delete_a3_full01.json") and a["physical_delete"]
            and a["native_sha256"]==b["native_sha256"]==h["native_sha256"] and len(a["pairs"])==len(b["pairs"])==199,
            "Unbound a3 pairing")
    common=[]
    for i,(raw,fix) in enumerate(zip(a["pairs"],b["pairs"])):
        require(raw["raw"]==fix["raw"]==i and not raw["a3_active"] and not fix["a3_active"]
                and raw["timestamp_us"]==fix["timestamp_us"]==s.stamps[i] and raw["front_left"]["changed"]==0
                and all(raw[c]["after"]==0 for c in CAM)
                and all(raw[c]["offset_ms"]==fix[c]["offset_ms"] for c in CAM[1:]),"Mismatch at raw"+str(i))
        if all(raw[c]["before"]>0 for c in CAM[1:]):
            common.append(i)
    require(common==list(range(66,102)),"Unexpected shared view")
    for cam in CAM[1:]:
        st=u["streams"][cam]
        require(st["complete_sha256"]==proof[cam]["qwen_sha256"] and st["predictions"]+st["native_only"]==199,
                "Stale Qwen path")
        for r in proof[cam]["probes"]:
            require(not any(r[k] for k in ("a7_changed","peer_changed","added_bright_pixels","proxy_changed")),
                    "a7 shadow region changed")
    band=proof["front_right"]["probes"][-1]
    require(band["raw"]==90 and band["original_white_band"]>0 and not band["retained_white_band"],
            "White-band regression")
    windows={}
    for cam in CAM:
        p=OUT/f"tri_stream_delete_a3_{cam}.json"
        if not p.is_file():
            continue
        d=load(p)
        require(d["verified"] and d["case"]=="delete_a3" and d["camera"]==cam and d["checkpoint"]==MODEL
                and d["frames"]==199 and d["formal_steps"]==100 and d["capture_sha256"]==a["native_sha256"],
                "Unexpected ReCam scope")
        if cam!="front_left" and d["source_sha256"]!=proof[cam]["qwen_sha256"]:
            continue
        windows[cam]=dict(frames=199,joined_sha256=d["joined_sha256"],method=d["method"])
    return dict(raws=199,front_right_shared=[66,101],physical_delete=True,remaining_owner=0,
        left_native_changed=0,predictions=u["streams"],alerts_after=load(OUT/"tri_a3_review.json")["post_alerts"],
        streams=windows,visual_acceptance=None,
        shadow_proxy="Static in all owner maps and mean RGB increase >= 8 on independent a7 deletion, before ReCam")


def a7(s,proof):
    exp=load(SINGLE/"experiment.json")
    recam=load(SINGLE/"metrics/a7_delete.json")
    right=load(SINGLE/"metrics/right_local.json")
    edge=load(SINGLE/"metrics/a7_edge_audit.json")
    protected=load(SINGLE/"metrics/a7_delete_protected.json")
    require(all(x["checkpoint"]==MODEL for x in (exp,right,edge,protected)) and all(
        x["frames"]==199 and [r["raw"] for r in x["rows"]]==list(range(199)) for x in (recam,right,edge,protected)),
        "Unverified a7 frames")
    require(recam["camera"]=="front" and [w["start"] for w in recam["windows"]]==[0,78]
            and right["camera"]=="front_right" and right["new_recam_calls"]==0 and
            not any(proof[c]["remaining_a7"] for c in CAM) and
            all(proof[c]["frames"]==199 for c in CAM),"a7 source mismatch")
    onset=[dict(row,physical_observed="a13" in s.base[row["raw"]]) for row in proof["front"]["a13_onset"]]
    require([r["raw"] for r in onset if r["from_a7"] and not r["physical_observed"]]==[7]
            and onset[1]["alpha_gt_015"]==onset[1]["from_a7"]==141,"Check a13 exposure boundary")
    return dict(a13_observation_boundary=onset,road_pair=exp["a7_removal"]["matched_road"],front=protected["totals"],
        front_pedestrian_patch=protected["pedestrian"],edge_stage=edge["summary"],right_local=right["summary"],
        right_local_raws=[min(r["raw"] for r in right["rows"] if r["edited"]),
                          max(r["raw"] for r in right["rows"] if r["edited"])],
        front_recam=dict(frames=199,windows=recam["windows"],sha256=recam["output_sha"]),
        right_recam_new=0,visual_acceptance=None)


def run(live=False):
    require(f.na.LOCAL and {k:f.NAMES[k] for k in ("a2","a3","a7","a13")}==
            {"a2":3,"a3":4,"a7":8,"a13":14},"Wrong owner mapping")
    with OPS.open(encoding="utf-8-sig",newline="") as fh:
        ids={r["需求编号"] for r in csv.DictReader(fh)}
    require({"R13","R15","R16"}<=ids,"Missing operations")
    data=remote(live)
    s=f.Scene()
    r13=a3(s,data["a3"])
    r16=a7(s,data["a7"])
    physical=deletions(s)
    r15=Merge(s).compare()
    y=r15["branches"]["yield"]
    gap=y["minimum_gaps"]
    matrix=dict(
        R13=dict(done="199 对同帧删除，三路 a3 归属为零，左前原生未改。正前、右前分别修复 116、135 帧，raw090 右前误生白线已拦截。",
                 gap="修复后右前仍有时序告警。需以最终三目 ReCam 同帧复核车道线、阴影和交接帧。"),
        R15=dict(done=f"同一并线请求下，让行组 raw023 跨线、raw043 起回正，前后最小净距 {gap['front']['m']:.2f}、{gap['rear']['m']:.2f} 米。受阻组 raw020 放弃。",
                 gap="离线停车位置预约对照。两组自车均早停 1.30 米、a20 均前移 2.20 米，只有让行组 a9 再前移 3.65 米。待接在线交通策略、三目渲染和 ReCam。"),
        R16=dict(done="三目原生各 199 帧，删后 a7 归属为零。a13、a2 与行人已观测位姿保持。正前 ReCam 199 帧，右前局部修复 106 帧。",
                 gap="正前 raw007 已显露 a13，物理记录始于 raw008。右前 raw093–198 均触边。待补两侧 ReCam 和三目边界、标线与行人验收。"))
    return dict(matrix=matrix,checkpoint=MODEL,operations_sha256=sha(OPS),remote=data,
        deletion_controls=physical,R13=r13,R15=r15,R16=r16,source_sha256=PINS,
        script_sha256={p.name:sha(p) for p in (HERE/"full_actors.py",HERE/"full_actors_read.py",
            HERE/"full_actors_merge.py",HERE/"full_state.py",HERE/"full_state_cases.py",
            HERE/"lane_change.py",HERE.parent/"ego/geometry.py")},new_gpu_calls=0,training_updates=0)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--live",action="store_true")
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    obj=run(args.live)
    payload=(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    if args.check:
        require(RECEIPT.read_bytes()==payload,"Actor receipt drift")
    else:
        RECEIPT.write_bytes(payload)
    print(RECEIPT.name,len(payload),sha(RECEIPT))
