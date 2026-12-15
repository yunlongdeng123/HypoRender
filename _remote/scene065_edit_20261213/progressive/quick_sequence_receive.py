"""Fetch only 17 left-camera review crops for each measured comparison, never raw artifacts."""
import argparse,hashlib,sys,re,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from tri_receive import MEDIA,META,REMOTE,SSH,write,require,MODEL,get_json,sha
from quick_sequence_page import build
IDS=list(range(48,65))
ROLES=("reference","actual","native","warp","qwen")
def receive(name):
    require(name=="quick_seq01","Requires the matched 17-frame run with repeated endpoints")
    base=(MEDIA/"quick/seq").resolve()
    require(base.drive.upper()=="D:","D: preview media only")
    plan,plan_bytes,binding=get_json("quick_qwen_clip01/composite/complete.json")
    meta,meta_bytes,digest=get_json(name+"/complete.json")
    score,score_bytes,metrics=get_json(name+"/score.json")
    require(plan["verified"] and plan["checkpoint"]==MODEL and plan["new_calls"]==16
        and plan["reused"]==[58] and plan["frames"]==17 and plan["seed"]==42 and plan["steps"]==40
        and [r["raw"] for r in plan["rows"]]==IDS and binding==meta["composition"],"Source identity")
    require(meta["verified"] and meta["checkpoint"]==MODEL and meta["indices"]==IDS
        and meta["region"]==[0,112,512,160] and meta["seed"]==0 and meta["steps"]==12
        and meta["case"]=="right025" and meta["camera"]=="front_left" and not meta["training"]
        and not meta["official_full_run"] and meta["endpoint_padding"]==[52,52] and meta["temporal_grid"]==121
        and [r["role"] for r in meta["calls"]]==["reference","native","actual","warp","qwen"]
        and meta["calls"][0]["control_valid"] and all(c["finite_steps"]==12 for c in meta["calls"]),"Run settings")
    require(score["verified"] and score["count"]==17 and score["complete_sha256"]==digest
        and score["control_valid"] and not score["formal"] and not score["cross_view_checked"]
        and score["code"] in {sha(Path(__file__).with_name(n)) for n in ("quick_seq_score_hold.py","quick_seq_score.py")},"Wrong evaluation")
    require([row["raw"] for row in score["rows"]]==IDS and all(k in score["stats"] for k in ROLES[1:]),"Score records")
    records={r["file"]:r for r in meta["files"]}
    require(len(records)==len(meta["files"])==170,"Repeated or missing crops")
    wanted={}
    for i,row in zip(IDS,plan["rows"]):
        for stage in ("inputs","outputs"):
            for role in ROLES:
                key=f"{stage}/{role}/raw{i:03d}.png"
                r=records[key]
                require((r["role"],r["stage"],r["raw"])==(role,stage,i) and 0<r["bytes"]<260000,"Unexpected media")
                if stage=="inputs" and role!="reference":
                    require(r["condition"]==row["condition"]["rgb_sha256"],"Changed condition")
                    if role=="qwen":require(r["source"]==row["source"]["rgb_sha256"],"Not a Qwen input")
                    if role=="native":require(r["source"]==r["condition"],"Native mismatch")
                if stage=="inputs" and role=="reference":
                    require(r["source"]==records[f"inputs/actual/raw{i:03d}.png"]["source"],"Photo mismatch")
                    continue
                wanted[key]=r
    todo=[k for k,r in wanted.items() if not (base/k).is_file() or sha(base/k)!=r["sha256"]]
    for off in range(0,len(todo),38):
        group=todo[off:off+38]
        names=" ".join(group)
        command=f'cd {REMOTE}/{name} && for f in {names}; do test ! -L "$f" && test $(stat -c %s "$f") -lt 260000 || exit 1;done && cat '+names
        content=subprocess.check_output(SSH+[command],timeout=120)
        for k in group:
            r=wanted[k]
            data,content=content[:r["bytes"]],content[r["bytes"]:]
            require(hashlib.sha256(data).hexdigest()==r["sha256"],"Image hash")
            (base/k).parent.mkdir(exist_ok=True,parents=True)
            write(base/k,data)
        require(not content,"Trailing data")
    for k,r in wanted.items():
        with Image.open(base/k) as im:
            require(im.mode=="RGB" and im.size==(512,160) and sha(base/k)==r["sha256"] and
                    hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==r["rgb_sha256"],"Decode error")
    for key,data in [("manifest",meta_bytes),("composite",plan_bytes),("metrics",score_bytes)]:
        write(META/f"tri_{name}_{key}.json",data)
    status="raw048–064 · 左前视 · 右移 0.25 m · 每路 17 帧"
    tests=json.loads((META/"tri_quick_controls.json").read_bytes())
    require(tests["verified"] and tests["results"]["edge"]["sha256"]==digest and tests["results"]["edge"]["stats"]["recam"]["visible"]==0,"Wrong negative control")
    verdict="未编辑对照丢失灯杆 · 暂停全量"
    record=dict(score,run=name,verified=True,manifest_sha256=digest,source_sha256=binding,score_sha256=metrics,
        status=status,verdict=verdict,appearance_ranking_valid=False,critical_feature_control=False,note="此段没有可见的 a10。raw145 的单帧结果单独查看。",full_run=False,
        sample_images=len(wanted),remote=name,method="S1-35K / Qwen C / ReCam 12 steps")
    write(META/"tri_quick_sequence.json",json.dumps(record,ensure_ascii=False,indent=1,allow_nan=False).encode())
    build()
    print("crops",len(wanted),verdict)
if __name__=="__main__":receive(sys.argv[1])
