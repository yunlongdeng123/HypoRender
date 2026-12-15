"""Update the local scene-065 workbench from reviewed clips and small receipts only."""
import argparse
import json
import subprocess
from tri_receive import (CAM, CASES, TARGET, META, MEDIA, SSH, REMOTE, BASE, get_json, receive,
                         require, sha, write, fetch_clip, folder)
from tri_report import make
from gpu_page import build, browser_check
from check_download import verify


def transfer(remote,name):
    doc,body,digest=get_json(remote)
    target=META/(name+".json")
    if target.exists():
        require(sha(target)==digest,"Conflicting receipt "+name)
    else:
        write(target,body)
    return doc


def refresh():
    require(MEDIA.resolve().drive.upper()=="D:", "Review files belong on D:")
    paths={}
    for case in CASES:
        root=folder(case)+"/tri/"
        for c in CAM:
            paths[case,c]=folder(case,c)+"/tri/"+c+"/video.json"
        paths[case,"audit"]=root+"audit.json"
        paths[case,"read"]="logs/tri_observation_"+case+".json"
        paths[case,"post"]=root+"align04/readout.json"
    qwen=folder("delete_a3","front")+"/tri_a3_01/"
    paths["qwen","gate"]=qwen+"gate.json"
    for name in ("summary","paired","handoff","review"):
        paths["qwen",name]=folder("delete_a3")+"/tri_a3_02/"+name+".json"
    cmd="cd "+REMOTE+" && for f in "+" ".join(paths.values())+'; do if test -s "$f"; then echo "$f"; fi; done'
    ready=set(subprocess.check_output(SSH+[cmd],timeout=60).decode().splitlines())
    require(ready<=set(paths.values()),"Unexpected file list")
    release=json.loads(TARGET.read_bytes())
    for case in CASES:
        current=release["cases"].get(case,{})
        known=current.get("streams",{})
        new=[c for c in CAM if paths[case,c] in ready and c not in known]
        audit=not current.get("audit") and paths[case,"audit"] in ready
        if audit or new:
            receive(case,new,audit)
        if paths[case,"read"] in ready:
            name="tri_observation_"+case
            if not (META/(name+".json")).exists():
                doc=transfer(paths[case,"read"],name)
                require(doc["case"]==case and doc["count"]==199 and doc["offline_only"]
                        and doc["audit_sha256"]==sha(META/("tri_audit_"+case+".json")),"Wrong readback")
        aligned=META/("tri_aligned_"+case+".json")
        if paths[case,"post"] in ready and not aligned.exists():
            root=folder(case)+"/tri/align04"
            a,body,h=get_json(root+"/audit.json")
            doc,data,_=get_json(paths[case,"post"])
            require(doc["case"]==case and doc["count"]==199 and doc["audit_pass"]
                and doc["audit_sha256"]==h and a["verified"] and a["accepted"]
                and a["case"]==case and a["checkpoint"]==release["checkpoint"]
                and a["raw_audit_sha256"]==sha(META/("tri_audit_"+case+".json"))
                and a["sync_pass"] and a["cross_view_pass"],"Unverified correction")
            for cam in CAM:
                v=a["videos"][cam]
                require(v["case"]==case and v["camera"]==cam and v["frames"]==199 and v["fps"]==10
                        and v["file"]==case+"_"+cam+"_aligned.mp4" and v["method"]=="aligned",
                        "Unknown aligned video")
                fetch_clip(root,v)
            write(META/("tri_readout_"+case+".json"),data)
            write(aligned,body)
            print(case,"aligned",h,flush=True)
    require(all(paths["qwen",x] in ready for x in ("gate","paired","handoff","review","summary")),
            "Missing a3 source evidence")
    transfer(paths["qwen","gate"],"tri_a3_gate")
    revised={k:get_json(paths["qwen",k]) for k in ("paired","summary","handoff","review")}
    summary=revised["summary"][0]
    review=revised["review"][0]
    require(summary["verified"] and summary["paired_sha256"]==revised["paired"][2] and
            summary["handoff_sha256"]==revised["handoff"][2] and summary["refinement_sha256"]==revised["review"][2]
            and summary["original_front_paired_sha256"]==revised["paired"][0]["parent_sha256"]
            and review["reused_predictions"]==135 and review["after_rms"]<review["before_rms"],"Wrong a3 revision")
    for k in ("summary","paired","handoff"):
        original=transfer(qwen+k+".json","tri_a3_first_"+k)
        target=META/("tri_a3_"+k+".json")
        require(not target.exists() or json.loads(target.read_bytes()) in (original,revised[k][0]),"Conflicting a3 source")
    require(sha(META/"tri_a3_first_summary.json")==review["parent"],"Changed prior summary")
    for k,(_,body,_) in revised.items():
        write(META/("tri_a3_"+k+".json"),body)
    subprocess.run(SSH+["cd "+REMOTE+" && CUDA_VISIBLE_DEVICES='' "
                   "/root/autodl-tmp/envs/drivingeditor/bin/python -B tri_speed_receipt.py >/dev/null"],
                   check=True,timeout=180)
    speed,body,_=get_json("logs/tri_speed_receipt.json")
    require(speed["native_checkpoint"]==release["checkpoint"] and not speed["shared_partial_windows"],"Timing identity")
    write(META/"tri_speed_receipt.json",body)
    verify(BASE)
    build(BASE)
    make()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser",action="store_true")
    p.add_argument("--all-tri-frames",action="store_true")
    args=p.parse_args()
    refresh()
    if args.browser or args.all_tri_frames:
        browser_check(BASE,args.all_tri_frames)
