"""Bind two reviewed frames, verified native diagnostics and paired sampler output for offline viewing."""
from pathlib import Path
import hashlib
import json
import argparse

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]/"deliverables/research/scene065_edit_20261213/progressive/gpu"
OUT="lateral_data.js"


def data(base):
    checks=base/"checks"
    media=base/"media"/"lateral"
    def record(name):
        return json.loads((checks/f"tri_lateral_{name}.json").read_bytes())
    a=record("identity")
    assert a["verified"] and a["checkpoint"].startswith("1430ef8b")
    assert sum(i["restored_rgb_and_owner"] for c in a["cases"].values() for i in c["cameras"].values())==927
    assert all(c["active"]==[21,95] and c["return_raw"]==96 for c in a["cases"].values())
    roles={58:{},145:{}}
    for stage in ("control","actual","surface","dynamic","warp"):
        if stage!="control" and not (checks/f"tri_lateral_stills_{stage}.json").exists():continue
        d=record("stills_"+stage)
        assert d["verified"] and d["checkpoint"]==a["checkpoint"] and d["camera"]=="front_left" and d["case"]=="right025"
        for r in d["items"]:
            n,k=r["raw"],r["role"]
            assert r["file"]==f"{k}_{n:03d}.png" and k not in roles[n]
            path=media/r["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
            roles[n][k]=r
    for n,g in roles.items():
        assert set(g)>={"source","render0","render","keep","original","aligned"}
        assert (g["render"]["sha256"]==g["render0"]["sha256"])==(n==145)
    surface=record("surface")
    assert surface["verified"] and surface["checkpoint"]==a["checkpoint"]
    for name,h in surface["preview_sha256"].items():
        assert hashlib.sha256((media/name).read_bytes()).hexdigest()==h
    if (checks/"tri_lateral_prepared.json").exists():
        meta=record("prepared")
        assert meta["verified"] and meta["source_unchanged"] and meta["frames"]==199
        for row in meta["items"]:
            raw=row["raw"]
            fn=f"repaired_{raw:03d}.png"
            digest=hashlib.sha256((media/fn).read_bytes()).hexdigest()
            assert row["sha256"]==digest and row["file"]==fn
            assert row["source_sha256"]==roles[raw]["source"]["sha256"]
            roles[raw]["repaired"]=dict(file=fn,sha256=digest)
    poles={}
    for variant in ("control","actual","surface","dynamic","warp"):
        key="assess_"+variant
        if not (checks/f"tri_lateral_{key}.json").exists():continue
        test=record(key)
        assert [row["raw"] for row in test["rows"]]==list(range(54,60))
        for label in (("target","control") if variant=="control" else (variant,)):
            r=test["rows"][4]["scores"][label]
            image={"control":"original","target":"render"}.get(label,label)
            assert r["sha256"]==roles[58][image]["sha256"]
            s=test["summary"][label]
            poles[label]=dict(position=r["x_px"],error=r["comparison"]["shift_target_px"],
                reliable=r["comparison"]["reliable"],max_bend=s["kink_px"]["px"],
                motion=s["centre_residual_change"]["mean_px"],evidence=f"checks/tri_lateral_{key}.json")
    for variant in ("control","actual","surface"):
        key="pole_"+variant
        if not (checks/f"tri_lateral_{key}.json").exists():continue
        test=record(key)
        r,=[i for i in test["rows"] if i["raw"]==58]
        original="original" if variant=="control" else variant
        if original not in roles[58]:continue
        assert test["verified"] and r["input_sha256"]==roles[58][original]["sha256"]
        name=key+"_058.png"
        assert hashlib.sha256((media/name).read_bytes()).hexdigest()==r["sha256"]
        roles[58][key]=dict(file=name,sha256=r["sha256"],pole=dict(x_px=r["scores"]["corrected"]["x_px"]))
        if (checks/f"tri_lateral_refit_{variant}.json").exists():
            red=record("refit_"+variant)
            m=red["rows"][4]["scores"][key]
            s=red["summary"][key]
            assert m["sha256"]==r["sha256"]
            poles[key]=dict(position=m["x_px"],error=m["comparison"]["shift_target_px"],
                reliable=m["comparison"]["reliable"],max_bend=s["kink_px"]["px"],
                motion=s["centre_residual_change"]["mean_px"],evidence=f"checks/tri_lateral_refit_{variant}.json")
    warp=record("warp_source")
    assert warp["verified"] and warp["frames"]==199 and warp["moved"]==75 and not warp["recam"]
    row=warp["rows"][58]
    assert row["raw"]==58 and row["condition_sha256"]==roles[58]["repaired"]["sha256"]
    fn="reprojected_058.png"
    assert hashlib.sha256((media/fn).read_bytes()).hexdigest()==row["source"]["sha256"]
    roles[58]["reprojected"]=dict(file=fn,sha256=row["source"]["sha256"])
    tri=record("warp_tri")
    assert tri["verified"] and not tri["recam"] and len(tri["rows"])==12
    views=[]
    for r in tri["rows"]:
        if r["raw"]==96:
            assert all(x["zero"] for x in r["cameras"].values())
            continue
        stats=[]
        for key in ("front_left","front","front_right"):
            x=r["cameras"][key]
            m=x["native_motion"]
            stats.append(dict(retention=m["retention"] if m["reliable"] else None,photo=x["photo_fraction"]))
        views.append(dict(case=r["case"],raw=r["raw"],views=stats,
                cross=sum(x["all"]["cross_fill_rays"] for x in r["cross"].values())))
    assert len(views)==9 and sum(r["cross"] for r in views)==24975
    exposure=record("warp_colour")
    assert exposure["verified"] and not exposure["recam"]
    colour=[]
    for cam,region in (("front_left","static"),("front_right","static"),("front_right","a3")):
        group=[r[region] for r in exposure["rows"] if cam in (r["donor"],r["target"])
               and (region=="static" or r["raw"]==77)]
        n=sum(r["scored"] for r in group)
        mean=lambda key:sum((r[key] or 0)*r["scored"] for r in group)/n
        colour.append(dict(cam=cam,region=region,n=n,before=mean("mae"),after=mean("corrected_mae")))
    trials={}
    first={}
    for key in ("original","actual","surface","dynamic","warp"):
        f=key+"_right025_front_left_first"
        if (checks/f"tri_lateral_{f}.json").exists():
            probe=record(f)
            assert probe["count"]==99 and probe["case"]=="right025" and probe["camera"]=="front_left"
            assert probe["route"]==key and probe["checkpoint"]==a["checkpoint"]
            first[key]=dict(stats=probe["stats"],file=f"checks/tri_lateral_{f}.json")
        name=key+"_right025_front_left"
        if not (checks/f"tri_lateral_{name}.json").exists():continue
        r=record(name)
        assert r["raw"]==[0,198] and r["count"]==199 and r["camera"]=="front_left" and r["case"]=="right025"
        assert r["checkpoint"]==a["checkpoint"] and r["route"]==key and [q["raw"] for q in r["rows"]]==list(range(199))
        if key!="original":
            clip=base/"media"/r["video"]["file"]
            assert hashlib.sha256(clip.read_bytes()).hexdigest()==r["video"]["sha256"]
        trials[key]=dict(stats=r["stats"],car=r["rows"][145]["actors"],file=f"checks/tri_lateral_{name}.json",
                         video=r.get("video",{}).get("file"))
    if "actual" in first and "dynamic" in first:
        import statistics
        pair=[record(k+"_right025_front_left_first")["rows"] for k in ("actual","dynamic")]
        common=[(x["motion"]["retention"],y["motion"]["retention"]) for x,y in zip(*pair)
                if x.get("motion",{}).get("reliable") and y.get("motion",{}).get("reliable")]
        assert len(common)==20 and all(y>x for x,y in common)
        assert abs(statistics.median(y for x,y in common)-.192)<.001
        assert record("dynamic_decision")["first"]["control_latents_identical"]
    streams={"keep":json.loads((checks/"tri_reference.json").read_bytes())["streams"]["front_left"],
             "original":json.loads((checks/"tri_delivery.json").read_bytes())["cases"]["right025"]["streams"]["front_left"]}
    for name,v in streams.items():
        assert v["camera"]=="front_left" and v["frames"]==199 and v["fps"]==10
        assert hashlib.sha256((base/"media"/v["file"]).read_bytes()).hexdigest()==v["sha256"]
    clips={k:r["file"] for k,r in streams.items()}
    clips.update({k:r["video"] for k,r in trials.items() if r.get("video")})
    return dict(shots=roles,trials=trials,poles=poles,clips=clips,views=views,first=first,colour=colour)


def build(base=BASE,check=False):
    out=base/OUT
    js=("window.LATERAL="+json.dumps(data(base),separators=(",",":"),allow_nan=False)+";\n").encode()
    if check:
        assert out.read_bytes()==js,"Outdated lateral report"
    else:
        part=out.with_suffix(".part")
        part.write_bytes(js)
        part.replace(out)
    print(out,len(js))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    build(check=p.parse_args().check)
