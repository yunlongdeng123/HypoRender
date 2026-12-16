"""Independent right025/front_right geometry04 trial. Never writes the original run.

S1, CUDA_VISIBLE_DEVICES=''   upstream         # 4 / 17 / 75 edited exposures
ReCam                         prepare          # 2x121 input binding
S1, CUDA_VISIBLE_DEVICES=''   preflight        # 597 source-only reads
ReCam                         run SHA256       # SHA of reviewed 1m inspection/result.json
S1, CUDA_VISIBLE_DEVICES=''   audit            # idempotent CPU readback

Uses private instances of the existing geometric, sampler and audit modules.
No changes to the active 1m worker, native captures or earlier smoke gates.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import full_recam as rc
from tri_run import HERE, MODEL, CAM, immutable, require, q
from tri_observation import read, sha

CASE, RIGHT = "right025", CAM[2]
PARENT, ROOT = rc.directory(CASE), HERE/"full_guard025_01"
STREAM = ROOT/"tri"/RIGHT
SOURCE = ROOT/"geometry04"/RIGHT/"full.json"
FREEZE = ROOT/"geometry.json"
CLIP, FULL = list(range(48,65)), list(range(21,96))
ROUTE = "scene065_right025_geometry04_independent_199"
ENTRY = Path(__file__).resolve()
CLIP_SHA = "01847d9a897f30f77a109f785e3eb340fd84c46046cd7aaeccf51c1109c8ca80"
SCRIPTS = """full_quarter_guard full_guard_stream full_guard_audit full_guard_summary
full_geom_study full_geom_soft full_geom_donor full_geom_color full_geometry_probe
full_geom_check full_clip_audit full_recam full_turbo full_audit tri_qwen_kernel tri_qwen_resident
lateral_eval lateral_quality lateral_assess lateral_sample native_adapter schedule recam_stage
tri_run tri_audit tri_audit_vision tri_observation tri_align tri_cut tri_post tri_register
tri_cache_probe tri_gpu_cache tri_cost gpu_review ../ego/clips ../ego/geometry ../ego/rig
../ego/gpu_experiment ../ego/gpu_inputs ../single/native ../single/window ../gpu_queue
../gpu_backend ../recam_bridge ../scene""".split()


def private(name):
    spec = importlib.util.spec_from_file_location("_025_"+name,HERE/(name+".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stages(short, rejected):
    require(short == [i for i in CLIP if i in rejected] and len(short)>=4 and
            rejected == [i for i in FULL if i in rejected], "Inconsistent detector decisions")
    return dict(pilot=[short[round(j*(len(short)-1)/3)] for j in range(4)],clip=CLIP,full=FULL)


def detector():
    """Bind both detector passes to the 8-step replay, exact sources, timeline and current code."""
    hashes, decisions, short = {}, {}, {}
    for stage in ("four","replay","clip","full"):
        proof = PARENT/"turbo"/(stage+".json")
        d = read(proof)
        hashes[stage] = sha(proof)
        require(d["verified"] and d["case"]==CASE and d["stage"]==stage and d["checkpoint"]==MODEL
                and d["steps"]==8 and d["seed"]==42 and d["driver"]==sha(HERE/"full_turbo.py")
                and d["training"]==0 and set(d["cameras"])==set(CAM), "Turbo binding")
        if stage=="replay":
            require(d["matched_rgb"]==3 and d["real_cuda_s"]>=600, "Missing upstream smoke")
        if stage not in ("clip","full"):
            continue
        folder = PARENT/"geometry02"/stage
        summary = folder/"summary.json"
        info = read(summary,CLIP_SHA if stage=="clip" else None)
        hashes[stage+"_geometry02"] = sha(summary)
        head = info["cameras"][RIGHT]
        mp = folder/RIGHT/"metrics.json"
        m = read(mp,head["metrics_sha256"])
        source = PARENT/"source"/CASE/RIGHT/("clip.json" if stage=="clip" else "complete.json")
        r = read(source,d["cameras"][RIGHT]["sha256"])
        require(info["verified"] and info["checkpoint"]==MODEL and info["stage"]==stage
                and info["driver"]==sha(HERE/"full_geom_study.py") and info["source_sha256"]==hashes[stage]
                and r["verified"] and m["verified"] and m["checkpoint"]==r["checkpoint"]==MODEL
                and m["case"]==r["case"]==info["case"]==CASE and m["camera"]==r["camera"]==RIGHT
                and m["stage"]==r["stage"]==stage and m["source"]==sha(source)
                and m["inputs"]==sha(PARENT/"tri"/RIGHT/"conditions.json")
                and m["code"]==sha(HERE/"full_geom_soft.py") and m["motion_code"]==sha(HERE/"full_clip_audit.py")
                and [x["raw"] for x in r["rows"]]==(CLIP if stage=="clip" else list(range(199))),
                "Geometry02 binding")
        ids = CLIP if stage=="clip" else FULL
        require(set(m["rows"])==set(map(str,ids)) and m["rejected"]==head["rejected"]==
                [i for i in ids if m["rows"][str(i)]["reject"]], "Geometry02 timeline")
        decisions[stage] = m["rejected"]
        shared = {x["raw"]:x["source"]["rgb_sha256"] for x in r["rows"] if x["raw"] in CLIP}
        require(not short or short==shared,"Clip sources changed")
        short = shared
    return dict(case=CASE,camera=RIGHT,checkpoint=MODEL,inputs=hashes,rejected=decisions["full"],
                stages=stages(decisions["clip"],decisions["full"]),scripts={k:sha(HERE/(k+".py")) for k in SCRIPTS})


class Directories:
    """The old CPU drivers use a single root. Route only 03 and 04 to this run."""
    def __truediv__(self,key):
        if key==PARENT.name:
            return self
        if key in ("geometry03","geometry04"):
            return ROOT/key
        if key in ("geometry02/full","geometry02/full/summary.json","source","native","tri"):
            return PARENT/key
        require(key in ("full_geom_soft.py","full_geometry_probe.py"), "Unknown driver dependency "+key)
        return HERE/key


def geometry(build=False):
    doc = detector()
    receipt = ROOT/"detector.json"
    if build:
        immutable(receipt,doc)
    require(read(receipt)==doc, "Changed detector or scripts")
    doc["receipts"] = {}
    prior = PARENT/"geometry02/full"/RIGHT/"metrics.json"
    for layer,name in (("geometry03","full_geom_donor"),("geometry04","full_geom_color")):
        if build:
            m = private(name)
            m.HERE, m.PILOT = Directories(), doc["stages"]["pilot"]
            # The two 1m drivers use 029..045 for their clip only. Private
            # module lookup changes this single schedule, never builtins.
            m.range = lambda *a: range(48,65) if a==(29,46) else range(*a)
        previous = None
        for stage,ids in doc["stages"].items():
            file = ROOT/layer/RIGHT/(stage+".json")
            if build and not file.exists():
                (m.test if layer=="geometry03" else m.run)(CASE,stage)
            t = read(file)
            chosen = [i for i in ids if i in doc["rejected"]]
            rows = t["rows"]
            require(t["verified"] and t["case"]==CASE and t["stage"]==stage and t["camera"]==RIGHT
                    and t["checkpoint"]==MODEL and t["geometry"]==sha(prior) and t["code"]==doc["scripts"][name]
                    and not t["remaining"] and t["protected_changed"]==0 and set(rows)==set(map(str,ids))
                    and [i for i in ids if rows[str(i)]["decision"]]==chosen
                    and all(x["path"]==str(file.parent/f"raw{int(i):03d}.png") and not x["edge"]["reject"]
                            for i,x in rows.items()), f"Failed {layer}/{stage}")
            if layer=="geometry03":
                require(t["transport"]==doc["scripts"]["full_geom_soft"] and t["prior"]==previous,
                        "Transfer gate mismatch")
            else:
                require(t["source"]==sha(PARENT/"source"/CASE/RIGHT/"complete.json")
                        and t["review"]==doc["scripts"]["full_geometry_probe"] and t["repaired"]==chosen
                        and t["matched"]==len(ids) and t["min_scale"]>.99 and t["max_scale"]<1.01
                        and all(x["registration"]["reliable"] and .99<x["registration"]["scale"]<1.01
                                for x in rows.values()), "Invalid scale or unbound geometry04")
            if build:
                for x in rows.values():
                    rc.check_rgb(x)
            previous = doc["receipts"][layer+"/"+stage] = sha(file)
        prior = file
    if build:
        immutable(FREEZE,doc)
    require(read(FREEZE)==doc, "Frozen geometry changed")
    return doc


def stream(doc):
    """Keep sampler, smoke, replay, lease checks and packaging in the production runner."""
    s = private("full_guard_stream")
    s.CASE,s.PARENT,s.ROOT,s.STREAM,s.SOURCE,s.ROUTE = CASE,PARENT,ROOT,STREAM,SOURCE,ROUTE
    s.__file__ = str(ENTRY)  # invoke() must start the right025 child.
    base = s.code
    s.code = lambda: dict(base(),scripts=doc["scripts"],freeze=sha(FREEZE))
    def material(st,check=False):
        pair = rc.material(CASE,RIGHT,st,check)
        stamp = doc["receipts"]["geometry04/full"]
        guard = read(SOURCE,stamp)
        require(guard["source"]==pair["source_sha256"] and guard["repaired"]==doc["rejected"],"Input drift")
        pair.update(route=ROUTE,method=s.METHOD,code=s.code(),root=str(ROOT),geometry_sha256=stamp,
                    prior_root=str(PARENT),prior_method=rc.METHOD)
        for r in pair["rows"]:
            i = r["raw"]
            if i not in FULL:
                continue
            donor = guard["rows"][str(i)]
            changed = donor["rgb_sha256"]!=r["source"]["rgb_sha256"]
            require(changed==donor["decision"]==(i in doc["rejected"]), "Unexpected source change")
            if changed:
                require(donor["rgb_sha256"]!=r["condition"]["rgb_sha256"], "Degenerate blend")
                r.update(source={k:donor[k] for k in ("width","height","path","sha256","rgb_sha256")},
                         appearance=s.METHOD,photo_weight=donor["photo_weight"])
                if check:
                    rc.check_rgb(r["source"])
        return pair
    s.material = material
    return s


def audit_api(s,doc):
    a = private("full_guard_audit")
    a.guard,a.ROOT,a.PARENT,a.TRI,a.CASE,a.REPAIRED = s,ROOT,PARENT,ROOT/"tri",CASE,doc["rejected"]
    def checks(root):
        require(root==HERE/"full_guard025_01"==ROOT.resolve(strict=True) and a.TRI.resolve(strict=True)==a.TRI
                and s.STREAM==a.TRI/RIGHT and s.CASE==CASE and s.METHOD=="geometry04"
                and PARENT==rc.directory(CASE), "Wrong roots")
        done,scene = a.original.checks(PARENT)
        require(scene.case==done["case"]==CASE and done["training"]==0,"Wrong native")
        return done,scene
    a.checks = checks
    class Observations(a.Observations):
        def __init__(self,case=CASE,version="raw",review_only=False):
            super().__init__(case,version,review_only)
    a.Observations = Observations
    return a


def observations(version="raw",review_only=False):
    doc = geometry()
    return audit_api(stream(doc),doc).Observations(version=version,review_only=review_only)


def prepare(s,doc):
    unique = {}
    for st in rc.STARTS:
        pair = s.material(st,True)
        for r in pair["rows"]:
            row = dict(r,step=0)
            require(unique.setdefault(r["raw"],row)==row,"Unequal overlap")
        path = STREAM/str(st)/"pair.json"
        immutable(path,pair)
        s.engine().validate_protocol(read(path))
    require(list(unique)==list(range(199)) and
            [i for i,r in unique.items() if r["appearance"]==s.METHOD]==doc["rejected"],"Missing coverage")
    immutable(ROOT/"recam_plan.json",s.pin())
    s.status("prepared",frames=199,repaired=doc["rejected"])


def launch(s,review=None):
    # An explicit 1m inspection digest records the choice to test the same
    # method. It never promotes an advisory 1m readback to a visual pass.
    file = ROOT/"launch.json"
    if review is None:
        review = read(file)["review"]
    base = HERE/"full_guard01"
    prior = read(base/"inspection/result.json",review)
    release = read(base/"tri/readback.json",prior["readback"])
    ver = release["version"]
    require(ver in ("raw","align04"),"Unknown 1m release")
    audit = read(base/"tri"/("audit.json" if ver=="raw" else "align04/audit.json"),release["audit_sha256"])
    require(prior["verified"] and prior["camera"]==RIGHT and prior["raws"]==CLIP
            and prior["case"]==release["case"]==audit["case"]=="right10" and audit["verified"]
            and audit["images"]==597 and prior["checkpoint"]==audit["checkpoint"]==MODEL
            and release["frames"]==199 and prior["audits"][ver]==release["audit_sha256"],"Unbound 1m review")
    pre = read(ROOT/"preflight.json")
    plan = ROOT/"recam_plan.json"
    require(pre["plan"]==sha(plan) and pre["case"]==CASE and pre["images"]==597
            and pre["geometry_sha256"]==sha(SOURCE) and pre["scope"]=="source_only"
            and read(plan)["code"]==s.code(),"Missing CPU preflight")
    reused = {}
    for cam in CAM[:2]:
        path = PARENT/"tri"/cam/"stream.json"
        original = read(path)
        require(sha(ROOT/"tri"/cam/"stream.json")==sha(path) and original["camera"]==cam
                and original["case"]==CASE and original["verified"] and original["frames"]==199
                and original["checkpoint"]==MODEL and original["method"]==rc.METHOD,"Wrong parent")
        reused[cam] = sha(path)
    binding = dict(review=review,events=prior["results"]["guard" if ver=="raw" else "guardAligned"]["events"],
                   parent_streams=reused,preflight=sha(ROOT/"preflight.json"),plan=sha(plan),geometry=sha(FREEZE))
    if not file.exists():
        immutable(file,binding)
    require(read(file)==binding,"Changed launch binding")


def run(s,review):
    params = s.pin()
    require(read(ROOT/"recam_plan.json")==params and shutil.disk_usage(ROOT).free>6*2**30,
            "Changed plan, hardware or insufficient space")
    with s.LEASE.open("rb") as lease:
        q.lock(lease)
        require(s.runtime()==params["device"],"GPU not available")
        s.link_reused()
        launch(s,review)
        try:
            windows = s.sample(lease.fileno(),params["device"])
        except Exception:
            s.status("incomplete")
            raise
    try:
        s.status("review")
        s.package(params["device"],windows)
        subprocess.run([q.S1,"-Bu",ENTRY,"audit"],env=dict(q.env(q.S1),CUDA_VISIBLE_DEVICES=""),
                       cwd=HERE,check=True)
        record = ROOT/"tri/readback.json"
        outcome = read(record)
        require(outcome["case"]==CASE and outcome["frames"]==199 and outcome["version"] in ("raw","align04"),
                "Missing readback")
        receipts = dict(launch=sha(ROOT/"launch.json"),gate=sha(ROOT/"recam_gate.json"),
                        stream=sha(STREAM/"stream.json"),video=sha(STREAM/"video.json"),
                        raw=sha(ROOT/"tri/audit.json"),readback=sha(record),audit=outcome["audit_sha256"])
        aligned = ROOT/"tri/align04/audit.json"
        receipts["aligned"] = sha(aligned) if aligned.exists() else None
        immutable(ROOT/"receipts.json",receipts)
        s.status("review_only" if outcome["review_only"] else "finished",**receipts)
    except Exception:
        s.status("incomplete")
        raise


def main(action,*args):
    require(__debug__ and ROOT.resolve()==ROOT and PARENT.resolve()==PARENT and
            all(p.resolve()==p for p in (ROOT/"geometry03",ROOT/"geometry04",ROOT/"tri",STREAM,ROOT/"outputs")),
            "Unexpected output directory")
    if action in ("upstream","preflight","audit"):
        require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    doc = geometry(action=="upstream")
    s = stream(doc)
    if action=="upstream":
        print(sha(FREEZE),doc["rejected"])
    elif action=="prepare":
        prepare(s,doc)
    elif action=="preflight":
        data = audit_api(s,doc).preflight()
        immutable(ROOT/"preflight.json",dict(data,plan=sha(ROOT/"recam_plan.json")))
        print(json.dumps(data))
    elif action=="run" and len(args)==1:
        run(s,args[0])
    elif action=="child":
        launch(s)
        s.child(int(args[0]),args[1],int(args[2]))
    elif action=="audit":
        launch(s)
        print(json.dumps(audit_api(s,doc).audit()))
    else:
        raise ValueError(__doc__)


if __name__=="__main__":
    main(*sys.argv[1:])
