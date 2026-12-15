"""Build the scene-065 BEV index from the local physical log and verified controls.

python -B tri_bev.py [--check]

Coordinates are metres in one fixed, level frame. Its origin and forward
axis come from the unedited vehicle centre and heading at raw160. Nothing
is centred on the moving car. Absent tracks are null, never interpolated.
"""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import box
from shapely import wkb

from tri_observation import Scene, proof, adapter
from schedule import CHECKS, MODEL, GROUPS, load, edit, require, sha

TARGET = CHECKS.parent / "gpu" / "bev_data.js"
ROAD_SHA = "70300e15da49acab939045c3a5f65636e157cd6a42342301eaafa34344f96136"
N = 199


def map_layers(features, road, origin, axes):
    # Keep the same area at all times. Clipping applies only to the diagram.
    bounds = box(origin[0]-90, origin[1]-44, origin[0]+38, origin[1]+44)

    def project(xy):
        return np.round((np.asarray(xy)[:, :2] - origin) @ axes, 3).tolist()

    def rings(poly):
        if poly.is_empty or poly.area < .02:
            return
        if poly.geom_type == "Polygon":
            yield project(poly.exterior.coords)
            for interior in poly.interiors:
                yield project(interior.coords)
        else:
            for part in poly.geoms:
                yield from rings(part)

    surface = wkb.loads(road).intersection(bounds).simplify(.025)
    lines = []
    for feature in features:
        for kind in ("road_line", "road_edge", "crosswalk"):
            if kind not in feature:
                continue
            record = feature[kind]
            pts = record["polygon" if kind == "crosswalk" else "polyline"]
            xy = np.array([[p["x"], p["y"]] for p in pts])
            if len(xy) < 2 or not bounds.intersects(box(*xy.min(0), *xy.max(0))):
                continue
            lines.append([kind, record.get("type",""), project(xy)])
    return dict(road=list(rings(surface)), lines=lines)


def build():
    physics = adapter.DATA / "physics"
    road = physics / "known_road.wkb"
    require(sha(road) == ROAD_SHA, "Changed road support")
    tracks = json.loads(gzip.decompress((physics / "map_tracks.json.gz").read_bytes()))
    log = adapter.g.source()  # checks camera, track, box and ground-plane bindings
    plans = load()
    ready = json.loads((CHECKS / "ready.json").read_bytes())
    plan_sha = {axis: sha(CHECKS / (axis + ".json")) for axis in ("longitudinal", "lateral")}
    require(all(ready["checks"][axis] == h for axis, h in plan_sha.items()), "Different controls")
    center = log["ego"][160]
    origin, yaw = center[:2], float(center[2])
    axes = np.array([[math.sin(yaw), math.cos(yaw)], [-math.cos(yaw), math.sin(yaw)]])
    names = list(log["names"])
    boxes = {name: log["boxes"][:, j] for j, name in enumerate(names)}
    boxes["ego"] = log["ego"]
    require(sum(k.startswith("a") for k in boxes) == 29, "Candidate roster")
    actors = {}
    for name, series in boxes.items():
        valid = np.isfinite(series).all(1)
        shape = series[valid][0, 3:5]
        require(np.allclose(series[valid, 3:5], shape, atol=1e-8, rtol=0), "Nonrigid box")
        xy = (series[:, :2] - origin) @ axes
        poses = np.round(np.c_[xy, yaw - series[:, 2]], 5)
        kind = "pedestrian" if name.startswith("pedestrian_") else "sign" if name.startswith("sign_") else "car"
        actors[name] = dict(size=shape.round(5).tolist(), kind=kind,
                            poses=[r.tolist() if ok else None for r, ok in zip(poses, valid)])
    gap = adapter.g.axis_test(boxes["ego"], boxes["a9"])[0]
    cases, audited = {}, []
    for case in (c for group, _ in GROUPS.values() for c in group):
        scene = Scene(case)
        state_sha = proof(scene.state_sha)
        for label in ("audit", "aligned"):
            path = TARGET.parent / "checks" / f"tri_{label}_{case}.json"
            if path.is_file():
                audit = json.loads(path.read_bytes())
                require(audit["case"] == case and audit["checkpoint"] == MODEL
                        and audit["timestamp_us"] == scene.timestamps and audit["states_sha256"] == state_sha,
                        "Different world state " + path.name)
                audited.append(path.name)
        target = "a3" if case == "delete_a3" else "a9" if case.startswith("creep") else "ego"
        kind = "delete" if target == "a3" else "lateral" if case.startswith(("left", "right")) else "longitudinal"
        rows = []
        for i, row in enumerate(plans[case]):
            op = edit(plans, case, i)
            state = scene.state(i)
            active = {k for k in names if actors[k]["poses"][i] is not None}
            if op["delete"]:
                active.remove(op["delete"])
            require(set(state["actors"]) == active and row["timestamp_us"] == log["stamps"][i],
                    f"Roster or clock drift {case}/{i}")
            for k, obj in state["actors"].items():
                shift = op["a9_delta"][:2] if k == "a9" else [0., 0.]
                require(np.max(np.abs(boxes[k][i, :2] + shift - obj["xyz_map_m"][:2])) < 1e-8,
                        "Actor centre mismatch " + k)
            ego = boxes["ego"][i].copy()
            ego[:2] += op["ego_delta"][:2]
            T = np.array(state["T_map_ego"])
            require(np.max(np.abs(ego[:2] - (T @ [1.458, 0., .9, 1.])[:2])) < 1e-8, "Ego centre")
            front = boxes["a9"][i].copy()
            front[:2] += op["a9_delta"][:2]
            require(abs(adapter.g.axis_test(ego, front)[0] - row["gap_m"]) < 1e-7, "Gap mismatch")
            d = np.asarray(op["a9_delta"] if target == "a9" else op["ego_delta"])[:2]
            signed = row.get("ego_right_m", row.get(target + "_longitudinal_delta_m", 0.))
            require(abs(np.linalg.norm(d) - abs(signed)) < 1e-8, "Displacement mismatch")
            rows.append(np.round([*(d @ axes), signed, row["gap_m"]], 5).tolist())
        cases[case] = dict(target=target, kind=kind, states_sha256=state_sha, rows=rows)
    data = dict(scene="waymo-val-065", checkpoint=MODEL, origin=origin.tolist(), yaw=yaw,
                sources=dict(tracks=adapter.g.TRACK_SHA, road=ROAD_SHA, catalog=adapter.CSV_SHA, **plan_sha),
                timestamp_us=log["stamps"], actors=actors, cases=cases, gap=gap.round(5).tolist(),
                map=map_layers(tracks["features"], road.read_bytes(), origin, axes))
    print("Bound", len(cases)*N, "world states,", len(audited), "existing audits,", len(actors)-1, "tracks")
    return ("window.SCENE_BEV=" + json.dumps(data, separators=(",",":"), allow_nan=False) + ";\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = build()
    require(len(payload) < 1_900_000, "Unexpected BEV data size")
    if not args.check:
        TARGET.write_bytes(payload)
    require(TARGET.read_bytes() == payload, "BEV data out of date")
    print(len(payload), "bytes", sha(TARGET))
