"""Read-only RGB handoff diagnosis. Writes separate metrics and optional contact sheets.

python -Bu single/seam_check.py single/r2 [a9_speed a7_delete ego_right_1] [--png]
No model, flow estimation or video decoding. The stored seam remains unchanged.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from preserve import CH, KEEP, blend, check, load, read, sha

CASES = ("a9_speed","a7_delete","ego_right_1")
WIDTHS = {"hard":0,"soft4":4,"soft8":8}


def weight(i,cut,n):
    # n mixed frames centred about the hard cut between cut-1 and cut.
    x = min(1.,max(0.,(i-cut+n//2+1)/(n+1.)))
    return x*x*(3.-2.*x)


def average(x,mask=None):
    return float(x.mean()) if mask is None else (float(x[mask].mean()) if mask.any() else None)


def diff(a,b):
    return cv2.absdiff(a,b).mean(axis=2,dtype=np.float32)


def gradient(a):
    g = cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    return cv2.magnitude(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))


def docs(root,case,keep):
    result = root/"outputs"/case/"recam/front/complete.json"
    merged = read(result)
    method = merged["input_method"]
    native = root/"native"/case/"front"
    capture = read(native/"complete.json")
    cut = merged["join"]["first_of_second"]
    check(merged["frames"] == len(merged["rows"]) == len(capture["rows"]) == 199
          and merged["checkpoint"] == capture["checkpoint"] == CH and merged["method"] == "recam"
          and merged["case"] == capture["case"] == case and merged["camera"] == capture["camera"] == "front"
          and merged["gate_sha256"] == sha(root/"gate.json") and 89 <= cut <= 110
          and merged["join"]["overlap"] == 43 and len(merged["windows"]) == 2, "Unverified merge")
    pins = dict(merge=sha(result),native=sha(native/"complete.json"),windows=[],
                code=sha(__file__),preserve_code=sha(Path(__file__).with_name("preserve.py")))
    windows = []
    for index,start in enumerate((0,78)):
        path = root/"recam"/case/"front"/method/str(start)/"formal/complete.json"
        doc = read(path)
        ident = doc["identity"]
        ticket = read(doc["pair_path"])
        check(sha(path) == merged["windows"][index]["complete"] and doc["phase"] == "formal"
              and ident["steps"] == len(doc["calls"]) == doc["finite_model_outputs"] == 50
              and ident["seed"] == 0 and ident["checkpoint_sha256"] == CH
              and ident["case"] == case and ident["camera"] == "front" and ident["method"] == method
              and ident["raw_start"] == ticket["raw_start"] == start
              and sha(doc["pair_path"]) == ident["pair_sha256"] and ticket["raw_capture_sha"] == pins["native"]
              and len(doc["frames"]) == len(ticket["rows"]) == 121, "Wrong window")
        pins["windows"].append(sha(path))
        rows = {}
        for j,(img,item) in enumerate(zip(doc["frames"],ticket["rows"])):
            i = j+start
            check(item["raw"] == i and item["key"] == img["key"] == f"raw{i:03d}", "Frame order")
            if (i < cut) == (index == 0):
                r = merged["rows"][i]
                check(r["raw"] == i and all(r[k] == img[k] for k in ("path","sha256")), "Wrong seam donor")
            rows[i] = (img,item)
        windows.append(rows)
    protected = root/"preserve"/case/"199/complete.json"
    local = None
    if case != "ego_right_1" and protected.is_file():
        p = read(protected)
        original = read(keep/"complete.json")
        check(p["case"] == case and p["method"] == "protected" and p["checkpoint"] == CH
              and p["source"]["recam"] == pins["merge"] and p["source"]["native"] == pins["native"]
              and p["source"]["keep"] == sha(keep/"complete.json")
              and p["audit_sha256"] == sha(protected.parent/"audit.json")
              and len(p["rows"]) == len(original["rows"]) == 199, "Stale local composite")
        local = (p["rows"],original["rows"])
        pins.update(protected=sha(protected),keep=p["source"]["keep"])
    return merged,native,capture["rows"],windows,local,pins


def frame(i,cut,native,rows,windows,local,case):
    (a,pa),(b,pb) = [w[i] for w in windows]
    check(pa["input_sha256"] == pb["input_sha256"] and
          all(pa[k]["rgb_sha256"] == pb[k]["rgb_sha256"] for k in ("condition","source")),
          "Different same-time ReCam conditions")
    def get(item):
        return load(item["path"],item["sha256"])
    left,right = get(a),get(b)
    condition = get(pa["condition"])
    check(np.array_equal(condition,get(pb["condition"])), "Condition mismatch")
    roi = None
    if case != "ego_right_1":
        row = rows[i]
        check(row["raw"] == i, "Native exposure mismatch")
        before,after = [load(native/f"raw{i:03d}"/name,row["files"][name],mask=True,small=True)
                        for name in ("base_owner.png","owner.png")]
        roi = ((before == 8) & (after == 0)) if case == "a7_delete" else ((before == 10) | (after == 10))
    streams = {"recam":dict(a=left,b=right)}
    if local:
        p,old = local[0][i],local[1][i]
        check(p["raw"] == old["raw"] == i, "Local composite time")
        keep = load(old["frame_path"],old["frame_sha256"])
        alpha = load(p["mask_path"],p["mask_sha256"],mask=True)
        streams["protected"] = dict(keep=keep,a=blend(keep,left,alpha),b=blend(keep,right,alpha))
    for name,width in WIDTHS.items():
        w = weight(i,cut,width)
        rgb = (left if w == 0 else right if w == 1 else cv2.addWeighted(left,1-w,right,w,0))
        streams["recam"][name] = rgb
        if local:
            streams["protected"][name] = blend(keep,rgb,alpha)
    if local:
        check(np.array_equal(streams["protected"]["hard"],get(p)),f"Local RGB mismatch {i}")
    return condition,roi,streams


def measure(i,cut,prev,curr,quiet,roi):
    left,right = diff(prev["a"],curr["a"]),diff(prev["b"],curr["b"])
    motion = .5*(left+right)
    # For D=B-A the exact additive RGB term from changing the blend weight
    # is (w_t-w_prev)*(D_t+D_prev)/2, before rounding. Other terms are the
    # adjacent donor derivatives at their midpoint weight, including motion.
    change = np.abs((prev["b"].astype("int16")-prev["a"])+
                    (curr["b"].astype("int16")-curr["a"])).mean(2,dtype=np.float32)*.5
    row = dict(raw=i,within_a=average(left),within_b=average(right),within_mean=average(motion),
               quiet_pixels=int(quiet.sum()),edit_pixels=int(roi.sum()) if roi is not None else 0)
    if "keep" in curr:
        row["keep_mae"] = average(diff(prev["keep"],curr["keep"]))
    for name,width in WIDTHS.items():
        w,w0 = weight(i,cut,width),weight(i-1,cut,width)
        jump = diff(prev[name],curr[name])
        matched = jump-motion
        data = dict(mae=average(jump),excess=average(matched),
                    quiet_excess=average(matched,quiet),edit_excess=average(matched,roi) if roi is not None else None,
                    switch_term=(w-w0)*average(change))
        if roi is not None:
            data.update(edit_mae=average(jump,roi),
                        edit_switch=(w-w0)*average(change,roi) if roi.any() else None)
        if 0 < w < 1:
            ref = (1-w)*gradient(curr["a"])+w*gradient(curr["b"])
            mixed = gradient(curr[name])
            parent = diff(curr[name],curr["a" if w < .5 else "b"])
            def loss(mask):
                denom = average(ref,mask)
                return 1.-average(mixed,mask)/denom if denom else None
            data.update(weight=w,edge_loss_fraction=loss(None),nearest_parent_mae=average(parent))
            if roi is not None:
                data.update(edit_edge_loss_fraction=loss(roi),edit_nearest_parent_mae=average(parent,roi))
        row[name] = data
    return row


def summarize(rows,cut):
    # Same nine adjacent pairs for all choices, even the one-step hard cut.
    window = [r for r in rows if abs(r["raw"]-cut) <= 4]
    result = {}
    for name in WIDTHS:
        selected = [r[name] for r in window]
        def values(field):
            return [r[field] for r in selected if r.get(field) is not None]
        item = dict(peak_raw=max(window,key=lambda r:r[name]["mae"])["raw"],
                    total_switch=sum(values("switch_term")),net_excess=sum(values("excess")))
        for field in ("mae","excess","switch_term","quiet_excess","edit_mae","edit_switch",
                      "edge_loss_fraction","nearest_parent_mae","edit_edge_loss_fraction",
                      "edit_nearest_parent_mae"):
            v = values(field)
            item["peak_"+field] = max(v) if v else None
        result[name] = item
    return result


def audit(root,case,dest,png=False,keep=KEEP):
    merged,native,rows,windows,local,pins = docs(root,case,keep)
    cut = merged["join"]["first_of_second"]
    checks,panels = {},{}
    for i in range(78,121):
        condition,roi,streams = frame(i,cut,native,rows,windows,local,case)
        if i > 78:
            movement = diff(condition,old_condition)
            quiet = cv2.erode((movement<=3.).astype("uint8"),np.ones((3,3),"uint8")).astype(bool)
            edit = (roi|old_roi) if roi is not None else None
        for k,stream in streams.items():
            out = checks.setdefault(k,dict(same_raw=[],adjacent=[]))
            gap = diff(stream["a"],stream["b"])
            out["same_raw"].append(dict(raw=i,mae=average(gap),p95=float(np.percentile(gap,95)),
                        fraction_over_24=average(gap>24.),edit_mae=average(gap,roi) if roi is not None else None))
            if k=="recam":
                check(abs(average(gap)-merged["join"]["overlap_mae"][i-78]) < .0001,"Wrong overlap")
            if i > 78:
                row = measure(i,cut,prev[k],stream,quiet,edit)
                row["condition_mae"] = average(movement)
                out["adjacent"].append(row)
            if png and i in (cut-1,cut):
                images = [stream[v] for v in ("a","b","hard","soft4")]
                panels.setdefault(k,[]).append(np.hstack(images))
        prev,old_condition,old_roi = streams,condition,roi
    dest.mkdir(parents=True,exist_ok=True)
    for k,out in checks.items():
        out["summary"] = summarize(out["adjacent"],cut)
        out["cut_pair"] = out["adjacent"][cut-79]
        if k == "recam":
            check(abs(out["cut_pair"]["hard"]["mae"]-merged["join"]["cut_mae"]) < .0001,"Wrong cut")
        out["local_context"] = [r["hard"]["mae"] for r in out["adjacent"] if abs(r["raw"]-cut)<=2]
        if png:
            p = dest/f"seam_{case}_{k}.png"
            Image.fromarray(np.vstack(panels[k])).save(p)
            out["panel"] = dict(path=str(p),sha256=sha(p),rows=[cut-1,cut],columns=["A","B","hard","soft4"])
    result = dict(case=case,camera="front",cut=cut,method=merged["input_method"],pins=pins,
        streams=checks,diagnostic_only=True,overlap=[78,120],comparison_raw=[cut-4,cut+4],
        definitions=dict(units="Mean absolute RGB8 differences. Adjacent raw i compares i-1 to i.",
            excess="Output MAE minus mean of both donors' MAE on the identical adjacent pair.",
            switch_term="Mean magnitude of added RGB derivative from window-weight change, before rounding.",
            quiet="3x3 neighbourhood with condition RGB MAE <=3, not a motion estimate.",
            edit="A9 old/new mask union, or A7 old footprint now static. Adjacent pairs use both masks.",
            soft="Smoothstep over 4 or 8 same-frame mixtures, original cut centre. Before preserve masking.",
            edge_loss_fraction="1 - mean gradient magnitude / weighted donor gradient magnitude. Blur proxy only."))
    path = dest/f"seam_{case}.json"
    path.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8")
    for k,out in checks.items():
        print(case,k,"cut",cut,"within",out["cut_pair"]["within_mean"],"summary",out["summary"],flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("cases",nargs="*")
    p.add_argument("--dest",type=Path)
    p.add_argument("--png",action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    root = a.root.resolve(strict=True)
    selected = a.cases or [case for case in CASES if (root/"outputs"/case/"recam/front/complete.json").is_file()
                           and read(root/"outputs"/case/"recam/front/complete.json")["frames"]==199]
    check(selected and set(selected) <= set(CASES),"No completed or unknown cases")
    for case in selected:
        audit(root,case,(a.dest or root/"metrics").resolve(),a.png)
