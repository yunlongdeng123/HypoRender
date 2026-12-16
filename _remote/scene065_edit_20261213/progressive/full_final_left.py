"""Repeat the 35K pole measurement and the raw145 owner-masked color check after compositing."""
import os
import sys

from full_appearance import (CAM, HERE, MODEL, NATIVE, Scene, ev, immutable, np, png, pole, processed,
                             read, require, sha)


def compare(case,version):
    root=HERE/("full_"+case+"_01")
    guard=HERE/("full_guard01" if case=="right10" else "full_guard025_01")
    folder=guard/"tri"/version
    release=read(folder/"readback.json")
    report=read(folder/"audit.json")
    base=read(root/"display/appearance_release.json")
    require(sha(folder/"audit.json")==release["audit_sha256"] and release["verified"]
            and report["checkpoint"]==MODEL==base["checkpoint"] and base["case"]==report["case"]==case
            and report["streams"][CAM]==sha(root/"tri"/CAM/"stream.json")
            and base["native"]==sha(root/"native"/case/CAM/"complete.json"),"Release binding")
    seq=read(folder/CAM/"frames.json")
    require(sha(folder/CAM/"frames.json")==report["aligned"][CAM] and
            [x["raw"] for x in seq["rows"]]==list(range(199)),"Frame list")
    def frame(i):
        r=seq["rows"][i]
        return png(r["path"],r["sha256"])
    anchors={}
    for i in range(54,59):
        expected=pole.ROI[i]+(-61 if case=="right10" else -10)
        z=pole.morphology(pole.tracks(frame(i),max(65,expected)))
        a={k:z[k] for k in ("x_px","width_px","reliable","step_px","p95_px","gap_px","coverage")}
        target=base["anchors"][str(i)]["target"]
        if a["reliable"] and target["reliable"]:
            a["target_error_px"]=pole.rnd(abs(a["x_px"]-target["x_px"]))
        anchors[str(i)]=a
    origin=ev.baseline(CAM,78)[0]["rows"][145-78]
    photo=ev.rgb(origin["source"])
    native=root/"native"/case/CAM
    row=read(native/"complete.json")["rows"][145]
    owner=processed(png(native/"raw145/owner.png",row["files"]["owner.png"],True,NATIVE),True)
    scene=Scene("right025")
    colors={k:ev.actor(frame(145),photo,owner==scene.owner_ids[k]) for k in ("a10","a1")}
    require(all(v["n"]==base["raw145"][k]["raw"]["n"] for k,v in colors.items()),"Changed support")
    out=guard/"inspection"/(version+"_left.json")
    immutable(out,dict(verified=True,case=case,checkpoint=MODEL,anchors=anchors,raw145=colors,
        audit_sha256=release["audit_sha256"],baseline=sha(root/"display/appearance_release.json"),
        final_readback=sha(folder/"readback.json"),visual_acceptance=None,
        code={p:sha(p) for p in (os.path.basename(__file__),"lateral_assess.py","lateral_eval.py")}))
    print(sha(out),anchors["58"],colors["a10"])


if __name__=="__main__":
    case,version=sys.argv[1:]
    require(case in ("right10","right025") and version in ("joint01","join01")
            and os.environ.get("CUDA_VISIBLE_DEVICES")=="","Arguments")
    compare(case,version)
