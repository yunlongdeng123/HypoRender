"""CPU readiness record for one-case, manual GPU entry. Does not start the GPU."""
import argparse, gzip, json, shutil, sys
import numpy as np
from schedule import MODEL, CAM, GROUPS, HERE, CHECKS, load, edit, require, sha, name, schedule
import native_adapter as adapter
from native_adapter import gpu, g
from scene import read, save
import gpu_queue as q

LEASE=HERE.parents[2]/"S1_front3_recam199_20261211/queue/gpu.lock"
LIMIT=10<<30
FILES=("ready.py","capture.py","native_adapter.py","schedule.py","cpu_preview.py","anchor_check.py",
       "longitudinal_cases.py","lateral_cases.py","a3_reference.py","recam_stage.py",
       "../gpu_queue.py","../scene.py","../gpu_backend.py","../cpu_backend.py",
       "../registry.json","../candidates.json","../single/native.py","../single/road_c.py",
       "../single/speed.py","../single/window.py","../recam_bridge.py","../gpu_eval/qwen_probe.py",
       "../gpu_eval/qwen_surface.py","../ego/geometry.py","../ego/longitudinal.py",
       "../ego/rig.py","../ego/cpu_replay.py","../ego/gpu_experiment.py","../ego/gpu_inputs.py",
       "../ego/checks/poses.json","../ego/checks/rig.json","../ego/checks/geometry.json",
       "../ego/checks/profiles.json","../ego/checks/causal.json")
PLAN=("longitudinal","lateral")
EVIDENCE=PLAN+("anchor","preview","qwen","preprocessing")

def motion(plans,frames,alias):
    """Independent frame and motion reconstruction. Never warp the clock."""
    t=np.array([r["timestamp_us"] for r in frames])
    seconds=(t-t[0])*1e-6
    a9=np.array([next(b["yaw"] for b in r["boxes"] if b["track_id"]==alias) for r in frames])
    body=np.array([r["ego"] for r in frames])
    ego=np.arctan2(body[:,1,0],body[:,0,0])
    def ramp(a,b):
        u=np.clip((seconds-seconds[a])/(seconds[b]-seconds[a]),0,1)
        return 10*u**3-15*u**4+6*u**5
    forward=np.c_[np.cos(ego),np.sin(ego),np.zeros(199)]
    right=np.c_[np.sin(ego),-np.cos(ego),np.zeros(199)]
    ahead=np.c_[np.cos(a9),np.sin(a9),np.zeros(199)]
    shifts={"right025":.25,"right05":.5,"left05":-.5}
    counts={}
    for case,rows in plans.items():
        require(np.array_equal([r["timestamp_us"] for r in rows],t) and
                np.allclose([r["time_s"] for r in rows],seconds,rtol=0,atol=1e-8),"Exposure clock")
        amount=.5 if case.endswith("05") else 1.
        actor=np.zeros_like(ahead)
        rig=np.zeros_like(ahead)
        if case in shifts:
            rig=right*shifts[case]*(ramp(20,58)-ramp(58,96))[:,None]
        elif case.startswith("stop_"):
            rig=forward*amount*ramp(10,80)[:,None]*(-1 if "back" in case else 1)
        elif case.startswith("creep"):
            actor=ahead*amount*ramp(130,160)[:,None]
        else:
            require(case=="delete_a3","Case")
        for i,row in enumerate(rows):
            op=edit(plans,case,i)
            require(np.allclose(op["ego_delta"],rig[i],rtol=0,atol=1e-8)
                    and np.allclose(op["a9_delta"],actor[i],rtol=0,atol=1e-8)
                    and (op["delete"]=="a3")== (case=="delete_a3")
                    and row.get("a3_active",True)==(case!="delete_a3"),"Physical state mismatch")
        counts[case]=sum(1 for r in rows if any(r["ego_delta_map_m"]+r["a9_delta_map_m"])
                         or case=="delete_a3")
    return counts

def audit():
    require(__debug__ and CHECKS==HERE/"checks" and q.S1.is_file() and q.RECAM.is_file()
            and LEASE.is_file() and shutil.disk_usage(HERE).free>LIMIT,"Runtime or disk space")
    identity=adapter.check()
    path=gpu.metadata()[0]
    require(gpu._sha(path)==MODEL,"Checkpoint digest")
    for n in PLAN:
        p=read(CHECKS/(n+".json"))
        require(p["cameras"]["fingerprint"]==identity["camera_fingerprint"]
                and p["views_sha256"]==g.VIEWS_SHA and p["tracks_sha256"]==g.TRACK_SHA,"Camera plan")
    poses=read(HERE.parent/"ego/checks/poses.json")
    require(poses["verified"] and poses["checkpoint"]==MODEL and poses["exposures"]==597
            and poses["cameras"]==identity["camera_fingerprint"],"Pose cache")
    plans=load()
    track=json.loads(gzip.decompress((adapter.DATA/"physics/map_tracks.json.gz").read_bytes()))
    counts=motion(plans,track["frames"],read(HERE.parent/"candidates.json")["aliases"]["a9"])
    files={f:sha(HERE/f) for f in FILES}
    checks={n:sha(CHECKS/(n+".json")) for n in EVIDENCE}
    prev=read(CHECKS/"preview.json")
    expected=[name(key,i,k) for k in range(3) for i,keys in schedule().items() for key in keys]
    require(prev["verified"] and not prev["gpu"] and prev["checkpoint"]==MODEL
            and prev["pins"]["cpu"]==files["cpu_preview.py"] and prev["pins"]["schedule"]==files["schedule.py"]
            and prev["pins"]["renderer"]==files["../ego/cpu_replay.py"]
            and all(prev["pins"][k]==checks[k] for k in PLAN)
            and [r["file"] for r in prev["rows"]]==expected
            and all(sha(HERE/"media"/r["file"])==r["sha256"] for r in prev["rows"]),"CPU evidence")
    anchor=read(CHECKS/"anchor.json")
    require(anchor["code"]==files["anchor_check.py"] and anchor["checkpoint"]==MODEL
            and set(anchor["cameras"])==set(CAM),"Archive comparison")
    prep=read(CHECKS/"preprocessing.json")
    require(prep["verified"] and prep["checkpoint"]==MODEL and prep["max_tensor_error"]==0
            and prep["inputs"]==sum(r["case"]!="delete_a3" for r in prev["rows"])
            and set(prep["cases"])==set(plans)-{"delete_a3"}
            and prep["code"]["progressive"]==files["recam_stage.py"]
            and prep["dependencies"]["model_sha256"]=="873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6"
            and prep["evidence"]=={k:checks[k] for k in (*PLAN,"preview")}
            and prep["diffusion_calls"]==0 and prep["source_is_condition"],"Preprocessing")
    fixed=read(CHECKS/"qwen.json")
    require(fixed["model"]["contents_rehashed"] and fixed["fixed_reference"]==
            "b9a249f51d285eb418f61879798a5cb40ed7b57ec929ab19ac72e0ba83a51f5e" and
            fixed["seed"]==42 and fixed["num_inference_steps"]==40 and fixed["case"]=="delete_a3"
            and fixed["binding"]==identity and not fixed["gpu_calls"],"Static C")
    return dict(verified=True,checkpoint=MODEL,cases=counts,
                groups={k:dict(cases=list(v[0]),raw=list(v[1])) for k,v in GROUPS.items()},
                binding=identity,preprocessing=checks["preprocessing"],files=files,checks=checks,
                preview_images=len(expected),native_queries_planned=199*3*len(plans),
                minimum_free_bytes=LIMIT,physical_raws=199,requires_manual_probe=True,default_case="creep05",
                recam=dict(eligible=prep["cases"],cameras=["front"],source_equals_condition=True,
                           offset_m=0,windows=[[0,120],[78,198]],first_of_second=99,
                           minimum_cuda_smoke_seconds=600,smoke_steps=12,reload_replay_steps=12,
                           second_window_entry_steps=1,formal_steps_per_window=50,seed=0),
                a3=dict(route="separate fixed road reference probes",cameras=["front","front_right"],
                        anchors=fixed["raws"],steps=40,seed=42,recam_enabled=False),
                queued=False,training=False,gpu_started=False,visual_verdict=None)

def verify():
    require(audit()==read(CHECKS/"ready.json"),"CPU readiness record changed")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("audit","verify"))
    a=p.parse_args()
    with LEASE.open("rb") as lease:
        q.lock(lease)
        f=CHECKS/"ready.json"
        if a.phase=="audit" and not f.exists():
            save(f,audit())
        else:
            verify()
        print("CPU_VERIFIED",sha(f),"queued=false")
