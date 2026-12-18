"""Audit 35K scene-065 identity coverage. Run locally with python -B audit.py.

Use --workspace PATH when the source workspace is not three directories up.
All joins use original track IDs. A track-frame counts once across all cameras.
The projection screen uses annotated centres, not rendered appearance.
"""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
DATA = "_remote/hugsim_alignment_20261206/restore_assets/data/"
BASE = "deliverables/research/scene065_edit_20261213/"
REVIEW = BASE + "progressive/gpu/checks/"
PINS = {
    "tracks": (DATA+"physics/map_tracks.json.gz", "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"),
    "views": (DATA+"geometry/views.json", "bbebabefee31bd2de35cc56b8a76bfdca64e5725324d95ef2a12aa1e9d84a8fe"),
    "owners": (DATA+"actor_mapping.json", "5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1"),
    "aliases": ("context/reference_actor_candidates/actor_aliases.csv", "664f964fa36d5b8b2f97cf8c53d3da4244297551efaaeb8761b271095e896f6d"),
    "config": (BASE+"checks/gpu_check.json", "6f1450d684575251b5508b79c9c23219b5cddceec6db82d76e9e398faaf0a6f9"),
    "shift": (REVIEW+"tri_full_view_right10.json", "d3e6aa43c4ea717a249e8e36578136b90b284d4b65309392bbbd04429118d1de"),
    "rig": (REVIEW+"full_rig_right10.json", "070aa51a12e097f0b5ba4bfd993636ba5a2c1c800922cea363f61553eff453b4")
}
CAMS = ("front_left", "front", "front_right")
TICKS = range(199)
BANDS = ("0-30", "30-50", "50-70", "70+")
SCALE = np.array([[832/480, 0, -.5], [0, 555/320, -38.5], [0, 0, 1]])


def require(check, what):
    if not check:
        raise ValueError(what)


def inputs(workspace):
    src = {}
    for name, (rel, digest) in PINS.items():
        raw = (workspace / rel).read_bytes()
        require(sha256(raw).hexdigest() == digest, "Input changed " + rel)
        if name == "aliases":
            src[name] = {r["track_id"]: r["actor_alias"]
                         for r in csv.DictReader(raw.decode("utf-8-sig").splitlines())
                         if r["scene_key"] == "waymo-val-065"}
        else:
            src[name] = json.loads(gzip.decompress(raw) if name == "tracks" else raw)
    src["pixels"] = json.loads((HERE / "owner_counts.json").read_bytes())
    src["static"] = json.loads((HERE / "lidar_counts.json").read_bytes())
    src["bank"] = json.loads((HERE.parent / "recondreamer/counts.json").read_bytes())
    require(src["static"]["depth_maps_verified"]==597 and src["static"]["exclusion_margin_m"]==.2,
            "Expected original-view static depths")
    require(src["config"]["checkpoint_sidecar_sha256"] == src["shift"]["checkpoint"] ==
            src["pixels"]["model"] == src["rig"]["checkpoint"] == MODEL, "35K mismatch")
    require(src["shift"]["native"] == src["pixels"]["rig_sha256"] == PINS["rig"][1]
            and src["rig"]["case"] == "right10" and src["rig"]["verified"], "Invalid render")
    require([m["raw"] for m in src["tracks"]["frames"]] == list(TICKS)
            and [m["raw"] for m in src["shift"]["rows"]] == list(TICKS), "Non-contiguous frames")
    require(set(src["config"]["actor_ids"]) == set(src["owners"]["track_to_owner"].values())
            and len(src["config"]["actor_ids"]) == len(src["owners"]["track_to_owner"]),
            "Unbound identity")
    require(all(src["owners"]["owner_to_track"][str(v)] == k for k,v in
                src["owners"]["track_to_owner"].items()), "Owner inverse")
    require(all(int(k) in src["config"]["actor_ids"] for series in src["pixels"]["rows"].values()
                for variants in series for counts in variants for k in counts), "Unknown raster owner")
    require(len(src["views"]) == 597 and {(v["raw"],v["camera"][4:].lower()) for v in src["views"]}
            == set(product(TICKS,CAMS)), "Missing exposures")
    return src


def blocked_by(points, yaw, half_dims, origin):
    """Intersect segments from one camera to all centres with all other yaw boxes."""
    n = len(points)
    # Rotate world vectors into each blocker's local frame.
    mats = np.tile(np.eye(3), (n,1,1))
    mats[:,0,0] = mats[:,1,1] = np.cos(yaw)
    mats[:,1,0] = np.sin(yaw)
    mats[:,0,1] = -np.sin(yaw)
    p = np.einsum("bi,bij->bj",origin-points,mats)
    d = np.einsum("ai,bij->abj",points-origin,mats)
    parallel = np.abs(d) < 1e-10
    safe = np.where(parallel, 1, d)
    a, b = (-half_dims-p)/safe, (half_dims-p)/safe
    entry = np.where(parallel,-np.inf,np.minimum(a,b)).max(axis=2)
    exit_ = np.where(parallel,np.inf,np.maximum(a,b)).min(axis=2)
    ok = (entry <= exit_) & (entry < 1) & (exit_ > 0)
    ok &= ~(parallel & (np.abs(p)>half_dims)).any(axis=2)
    np.fill_diagonal(ok, False)
    return ok


def uv(points, view, delta):
    T = np.array(view["T_source_world_from_camera"])
    origin = T[:3,3] + delta
    # The original box and camera coordinates both omit the same frame map offset.
    local = (points-origin) @ T[:3,:3]
    rays = local @ (SCALE @ np.array(view["K"])).T
    coord = rays[:,:2] / np.maximum(rays[:,2:],.01)
    inside = (local[:,2] > .2) & ((coord >= -.5) & (coord < [831.5,479.5])).all(axis=1)
    return origin, coord, inside


def observations(src):
    aliases = src["aliases"]
    tracks = src["tracks"]
    by_id = {b["track_id"]:b["type"] for f in tracks["frames"] for b in f["boxes"]}
    require(set(aliases) == {k for k,v in by_id.items() if v==1}, "Candidate roster incomplete")
    require(set(src["owners"]["track_to_owner"]) <= set(aliases), "Non-vehicle owner")
    bank=src["bank"]
    require(bank["checkpoint"]==MODEL and set(bank["actor_banks"])==
            {aliases[k] for k in src["owners"]["track_to_owner"]}, "Unrelated actor bank")
    require(sum(a["gaussians"] for a in bank["actor_banks"].values())==bank["dynamic_rows"],
            "Unassigned Gaussian rows")
    labels = {tid:aliases.get(tid, ("pedestrian_" if k==2 else "sign_")
                            + str(tracks["track_indices"][tid]+1)) for tid,k in by_id.items()}
    ids = {name:dict(track_id=tid, type=("vehicle" if by_id[tid]==1 else "pedestrian"),
                     owner=src["owners"]["track_to_owner"].get(tid))
           for tid,name in labels.items() if by_id[tid] in (1,2)}
    views = {(v["raw"],v["camera"][4:].lower()):v for v in src["views"]}
    records = {"log":[], "right10":[]}
    for i,f in enumerate(tracks["frames"]):
        boxes = f["boxes"]
        xyz = np.array([b["xyz"] for b in boxes])
        yaw = np.array([b["yaw"] for b in boxes])
        half = np.array([b["dimensions"] for b in boxes])/2
        names = [labels[b["track_id"]] for b in boxes]
        ego = np.array(f["ego"])
        original = ego[:3,3]+ego[:3,:3]@[1.458,0,.9]
        shift = src["shift"]["rows"][i]
        require(shift["stamp"] == f["timestamp_us"] and abs(np.linalg.norm(shift["d"])-shift["right"])<1e-8,
                "Different trajectory")
        for ix,scene in enumerate(("log","right10")):
            delta = np.array(shift["d"])*ix
            dist = np.linalg.norm((xyz-original-delta)[:,:2],axis=1)
            obs = {}
            for j,b in enumerate(boxes):
                require(b["track_index"] == tracks["track_indices"][b["track_id"]], "Track conflict")
                if b["type"] not in (1,2):
                    continue
                meta = ids[names[j]]
                obs[j] = dict(raw=i,name=names[j], distance_m=round(float(dist[j]),2),
                              band=BANDS[np.searchsorted([30,50,70],dist[j],side="right")],
                              configured=meta["owner"] is not None, type=meta["type"],
                              centres={}, blocked_by={}, owned_px={}, clear=[])
            for c in CAMS:
                v = views[i,c]
                require(v["frame_timestamp_us"]==f["timestamp_us"], "Wrong camera frame")
                origin, coord, inside = uv(xyz,v,delta)
                hit = blocked_by(xyz,yaw,half,origin)
                counts = src["pixels"]["rows"][c][i][ix]
                for j,r in obs.items():
                    k = str(ids[names[j]]["owner"])
                    if k in counts:
                        r["owned_px"][c]=counts[k]
                    if inside[j]:
                        r["centres"][c]=np.round(coord[j],2).tolist()
                        if hit[j].any():
                            r["blocked_by"][c]=[names[idx] for idx in np.flatnonzero(hit[j])]
                        else:
                            r["clear"].append(c)
            records[scene].extend(obs.values())
    for name, meta in ids.items():
        item=bank["actor_banks"].get(name)
        meta["gaussians"]=item["gaussians"] if item else 0
        if item:
            require(item["available_raw"]==[r["raw"] for r in records["log"] if r["name"]==name],
                    "Bank availability differs from track timing for "+name)
    return ids, records


def coverage(rows):
    candidate=[r for r in rows if r["centres"]]
    clear=[r for r in rows if r["clear"]]
    missing=[r for r in clear if not r["configured"]]
    return dict(centre_in_frame=len(candidate), centre_unblocked=len(clear),
                configured=sum(r["configured"] for r in clear),
                missing=len(missing), missing_ids=sorted({r["name"] for r in missing}),
                positive_owner_in_unblocked_view=sum(any(c in r["owned_px"] for c in r["clear"]) for r in clear))


def summary(rows,ids):
    car = [r for r in rows if r["type"]=="vehicle"]
    ped = [r for r in rows if r["type"]=="pedestrian"]
    out = {"vehicles":coverage(car), "pedestrians":coverage(ped),
           "vehicles_ge50":coverage([r for r in car if r["band"] in BANDS[2:]]),
           "vehicle_range_m":{b:coverage([r for r in car if r["band"]==b]) for b in BANDS},
           "per_actor":{}, "examples":{}}
    for name in ids:
        group = [r for r in rows if r["name"]==name]
        supported=[r for r in group if r["clear"]]
        per=coverage(group)
        per.pop("missing_ids")
        out["per_actor"][name]=dict(per, labelled=len(group), first=group[0]["raw"],last=group[-1]["raw"],
              owner_frames_anywhere=sum(bool(r["owned_px"]) for r in group),
              positive_frames_by_camera={c:sum(c in r["owned_px"] for r in group) for c in CAMS},
              clear_ge50=sum(r["band"] in BANDS[2:] for r in supported),
              candidate_range_m=[min(r["distance_m"] for r in supported),max(r["distance_m"] for r in supported)] if supported else None)
    for i in [51,58,184]:
        out["examples"][f"raw{i:03d}"]=[r for r in rows if r["raw"]==i and (r["centres"] or r["owned_px"])]
    return out


def foreground_screen(rows,static):
    """Separate sparse static blockers from the label-only centre test."""
    out={}
    for name,samples in static["samples"].items():
        obs={(r["raw"],c) for r in rows if r["name"]==name for c in r["clear"]}
        keep=[r for r in samples if (r[0],r[1]) in obs]
        require(len(keep)==len(obs), "Different original-camera coverage "+name)
        if not keep:
            continue
        ok=[r for r in keep if r[2]>=3]
        front=[r for r in ok if r[3]*2>r[2]]
        entry=dict(camera_frames=len(keep),static_rays=sum(r[2] for r in keep),
                   nearer_static_rays=sum(r[3] for r in keep),
                   frames_with_3plus_rays=len(ok),frames_with_majority_nearer=len(front))
        if name in ("a8","a14","a21","a27"):
            entry["inspect_raws"]=sorted({r[0] for r in ok if r[3]*2<=r[2]})
        out[name]=entry
    return dict(scope="Original camera exposures, centre unblocked by other annotated boxes. One camera-frame per track and camera. Static depth excludes laser labels with 0.2 m margin. Nearer means at least 0.35 m closer than box entry. Three rays and a strict majority are screening heuristics only. No novel-view or detection verdict.",
                inputs=static["pins"],by_track=out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, default=HERE.parents[2])
    p.add_argument("--out", type=Path, default=HERE/"coverage.json")
    args=p.parse_args()
    src=inputs(args.workspace)
    ids,records=observations(src)
    names=sorted(ids,key=lambda x:(x.startswith("pedestrian"),int(x.rsplit("_",1)[-1] if "_" in x else x[1:])))
    ids={k:ids[k] for k in names}
    config=[k for k,v in ids.items() if v["owner"] is not None]
    actual={case:[n for n in config if any(str(ids[n]["owner"]) in pair[ix]
                 for camera in src["pixels"]["rows"].values() for pair in camera)]
            for ix,case in enumerate(records)}
    body=dict(scene="waymo-val-065",checkpoint=MODEL,frames=199,
              sources=PINS, counts_sha256=sha256((HERE/"owner_counts.json").read_bytes()).hexdigest(),
              measurements={k:sha256(json.dumps({f:v for f,v in src[k].items()
                                if not f.startswith("peak_rss")},sort_keys=True,separators=(",",":")).encode()).hexdigest()
                            for k in ("bank","static")},
              bank_summary=dict(dynamic_rows=src["bank"]["dynamic_rows"],match_all_available_raws=True),
              static_foreground_log=foreground_screen(records["log"],src["static"]),
              definitions=dict(unit="One annotated track at one raw, deduplicated across cameras",
                  distance="XY distance between the box centre and the edited ego centre at [1.458,0,0.9] in ego frame. Bins include the lower bound.",
                  projection="Annotated boxes at raw timestamp, camera at actual exposure. Pixel centres in 832x480 ReCam crop. Static scene occlusion and sub-frame actor motion not modelled.",
                  centre_unblocked="Projected centre within one or more cameras and segment to centre clears all other annotated oriented boxes in at least one of them",
                  configured="35K dynamic actor ID mapped through original track ID",
                  positive_owner_in_unblocked_view="At least one native owner pixel in the matching camera crop. No mask overlap or visibility verdict from ReCam.",
                  caveat="A blocked centre may belong to a partly visible object. Positive identity counts cannot establish object fidelity. Missing tags may leave appearance on other layers."),
              catalog=ids,configured=config,unconfigured_vehicles=[n for n in names if n.startswith("a") and n not in config],
              raster_owner_ids=actual,
              results={key:summary(rows,ids) for key,rows in records.items()})
    for left,right in zip(records["log"],records["right10"]):
        if not 21 <= left["raw"] <= 95:
            require(left==right, "Unshifted mismatch")
    args.out.write_text(json.dumps(body,indent=1,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    for k,v in body["results"].items():
        print(k, "all",v["vehicles"],"far",v["vehicles_ge50"],"pedestrians",v["pedestrians"])


if __name__=="__main__":
    main()
