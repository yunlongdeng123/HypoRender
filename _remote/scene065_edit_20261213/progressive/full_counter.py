"""Publish a compact R21/R22 receipt on the local machine.

Run full_counter_r21.py and full_counter_r22.py with the CPU environment from
full_state_cpu.py, in a fresh sibling of full_state02. Pipe the two RESULT
lines into this script via stdin (progress lines are ignored), or run with
--check to verify the previously published evidence. No raw media transfer.
"""
from pathlib import Path
import json
import sys
import full_state as f
from full_state import require,digest,read,sha,pack,CAM
import schedule

CHECKS=schedule.CHECKS.parent/"gpu/checks"
OUTPUT=CHECKS/"tri_full_counter.json"


def report(a,b):
    require(a["verified"] and b["verified"] and a["scene"]==b["scene"]==f.Scene().pin,
            "Wrong scene, model or timestamp binding")
    require(a["code"]==sha(f.HERE/"full_counter_r21.py") and
            b["code"]==sha(f.HERE/"full_counter_r22.py") and
            a["adapter"]==sha(f.HERE/"full_state_observation.py") and
            b["control_sha"]==sha(CHECKS/"tri_full_controls.json"),"Changed source or evidence")
    require(a["intervention_raw"]==70 and a["restored_mask_exact"] and not a["gpu_queries"]
            and not b["gpu_queries"] and set(a["results"])=={"a3","a9"},"Missing paired branches")
    for actor,branches in a["results"].items():
        require(set(branches)=={"base","world","mask","single_camera","all_cameras","visual_only"},
                "Incomplete target controls")
        base=branches["base"]["at_trigger"]
        require(len(base["delivered"])==3 and actor in base["tracked"],"Invisible control")
        for key,r in branches.items():
            z=r["at_trigger"]
            q=z["physics"]
            present=key!="world"
            require(z["raw"]==70 and q["on_scene"]==q["occupied"]==q["collision_candidate"]==
                    (q["footprint_m2"]>0)==present and r["min_sat_m"]>0 and not r["contacts"],
                    "Physical isolation or contact")
            if present:
                require(z["world"]==base["world"] and q==base["physics"]
                        and z["rendered"]==base["rendered"],"World changed under fault")
            if key=="mask":
                require(z["delivered"]==base["delivered"] and not z["target_views"] and
                        actor not in z["tracked"] and r["first_guard"]==r["first_control_delta"]==71
                        and r["first_ego_delta"]==72 and r["first_stop"]==82,"Mask isolation")
            if key=="all_cameras":
                require(not z["delivered"] and r["first_guard"]==r["first_control_delta"]==70
                        and r["first_ego_delta"]==71 and r["first_stop"]==80,"Outage isolation")
            if key=="single_camera":
                require(len(z["delivered"])==2 and
                        ((actor=="a3" and z["target_views"]==["front"] and r["first_guard"] is None)
                         or (actor=="a9" and not z["target_views"] and r["first_stop"]==82)),
                        "Single-camera fallback")
            if key=="visual_only":
                require(r["observations"]==1 and not r["action_sha"] and not z["target_views"]
                        and z["delivered"]==branches["world"]["at_trigger"]["delivered"]
                        and z["delivered"]!=base["delivered"],"Fixed negative affected trajectory")
    require(b["recam_input_frames"]==0 and not b["offline_policy_eligible"] and
            b["offline_first"]=={"recam_raw":99,"recam_aligned":99},"Offline leakage")
    for sample in b["archive"].values():
        require(sample["steps"]==199 and sample["restored"]==99 and
                sample["first_restore_difference"] is None and set(sample["source"])==set(CAM),
                "Snapshot or input coverage")
    require(b["archive"]["creep05"]["snapshots"]==b["archive"]["creep10"]["snapshots"],
            "Unequal pre-intervention snapshots")
    for key in ("native","causal"):
        for rows,closed in ((b["paired"][key],False),(b["feedback"]["modes"][key],True)):
            diff=rows["first_difference"]
            require(rows["identical_steps"]==(11 if closed else 131)
                    and diff["native"]==diff["inputs"]==diff["world"]==131 and
                    diff["command_mps2"]>=131 and rows["max_command_delta"]>0 and
                    all(v is None or v>130 for v in diff.values()),"Future action leak")
            if closed:
                require(diff["ego"]>diff["command_mps2"] and
                        all(v["min_sat_m"]>0 for v in rows["branches"].values()),"Unverified feedback")
    d=b["feedback"]["modes"]["causal"]["first_difference"]
    matrix=dict(
        R21=dict(done="同一快照分出 a9、a3 各六组。仅世界删除移除占用和碰撞候选。漏检在 raw082 停稳，三摄全断在 raw080 停稳。断右前时正前仍能跟踪 a3。",
                 gap="检测框取自原生实例归属，保护停车用规则控制。视觉删车只测固定时刻跟踪。"),
        R22=dict(done=f"两档缓起各 199 时刻，原生与单向滤波的输入、历史和控制均到 raw130 相同，raw131 首次图像分叉。短闭环滤波组指令在 raw{d['command_mps2']:03d}、自车在 raw{d['ego']:03d} 分叉。",
                 gap="199 时刻为固定自车回放。RGB 反馈仅测 raw120–150。正前离线 ReCam 在 raw099 已分叉，排除因果评分。"))
    return dict(schema="scene065.full_counter.v1",verified=True,checkpoint=f.MODEL,
                matrix=matrix,R21=a,R22=b,evidence_sha256=dict(R21=digest(a),R22=digest(b)),
                code=sha(__file__),learned_policy=False,visual_quality_accepted=None,gpu_queries=0)


if __name__=="__main__":
    if "--check" in sys.argv:
        data=read(OUTPUT)
        require(data==report(data["R21"],data["R22"]),"Summary drift")
    else:
        found={}
        for line in sys.stdin:
            for k in ("R21","R22"):
                if line.startswith(k+"_RESULT "):
                    require(k not in found,"Duplicate input")
                    found[k]=json.loads(line.split(" ",1)[1])
        data=report(found["R21"],found["R22"])
        OUTPUT.write_bytes(pack(data))
    print(OUTPUT.name,OUTPUT.stat().st_size,sha(OUTPUT),flush=True)
