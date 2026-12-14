"""Read-only, **offline** camera triplets for scene-065.

    from tri_observation import Observations
    data = Observations("gpu_runs/creep05_full01", "logs/creep05_tri_audit.json")
    rgb = data[80]["views"]["front_right"]["rgb"]  # HWC uint8, 480 x 832

The physical clock and actor roster come from the scene, never from RGB.
ReCam has access to future frames. Do not feed these observations to an
experiment that assumes a causal sensor. No GPU or model load is required.
"""
import argparse
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

import native_adapter as adapter
import schedule as s
from schedule import CAM, CHECKS, MODEL, require, sha

COUNT = 199
CANVAS = (832, 480)
NATIVE = (480, 320)
SCHEMA = "scene065.recam.triplet.v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def proof(data):
    return digest(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def read(path, expected=None):
    raw = Path(path).read_bytes()
    require(expected is None or digest(raw) == expected, "Receipt mismatch " + str(path))
    return json.loads(raw)


def png(path, expected, owner=False, size=CANVAS):
    data = Path(path).read_bytes()
    require(digest(data) == expected, "PNG bytes changed " + str(path))
    with Image.open(BytesIO(data)) as im:
        require(im.size == size and im.format == "PNG" and getattr(im, "n_frames", 1) == 1 and
                (im.mode in ("I", "L", "I;16") if owner else im.mode == "RGB"), "Canvas " + str(path))
        image = np.asarray(im)
    image.setflags(write=False)
    return image


def recam_K(native):
    """Pixel centres at integers. Official resize is 480x320 -> 832x555,
    then crop at (0,38), since Python round(37.5)==38.
    """
    sx, sy = 832/480, 555/320
    transform = np.array([[sx, 0., .5*sx-.5], [0., sy, .5*sy-.5-38], [0., 0., 1.]])
    return transform @ native


class Scene:
    def __init__(self, case):
        self.case = case
        self.scene = adapter.check()
        ready = read(CHECKS/"ready.json")
        require(ready["verified"] and ready["checkpoint"] == MODEL and self.scene == ready["binding"]
                and all(ready["checks"][k] == sha(CHECKS/(k+".json")) for k in ("longitudinal","lateral")),
                "Changed plans or calibration")
        self.plans = s.load()
        self.plan = self.plans[case]
        self.photos = {(v["raw"], v["camera"][4:].lower()): v for v in adapter.source_views()}
        _, self.origins, fingerprint = adapter.rig._bind(adapter.rig._read(adapter.CHECKS))
        require(fingerprint == self.scene["camera_fingerprint"], "Calibration fingerprint")
        self.frames = json.loads(gzip.decompress((adapter.DATA/"physics/map_tracks.json.gz").read_bytes()))["frames"]
        self.aliases = {v:k for k,v in read(adapter.ROOT/"candidates.json")["aliases"].items()}
        self.owner_ids = dict(adapter.gpu.NAMES)
        self.timestamps = [r["timestamp_us"] for r in self.frames]
        require(len(self.frames) == COUNT and np.allclose(np.diff(self.timestamps), 100000, atol=1000, rtol=0)
                and self.timestamps == [r["timestamp_us"] for r in self.plan], "Shared scene clock")
        self.state_sha = [proof(self.state(i)) for i in range(COUNT)]

    def state(self, i):
        frame = self.frames[i]
        edit = s.edit(self.plans, self.case, i)
        plan = self.plan[i]
        require(plan.get("a3_active", True) == (edit["delete"] is None), "Presence mismatch")
        ego = np.array(frame["ego"], float)
        ego[:3, 3] += self.origins[i] + edit["ego_delta"]
        actors = {}
        for box in frame["boxes"]:
            track = box["track_id"]
            alias = self.aliases.get(track, ("pedestrian_" if box["type"] == 2 else "sign_") + track)
            require(alias not in actors and (box["type"] != 1 or track in self.aliases), "Ambiguous track")
            if alias == edit["delete"]:
                continue
            xyz = self.origins[i] + box["xyz"]
            if alias == "a9":
                xyz += edit["a9_delta"]
            actors[alias] = dict(track_id=track, type=box["type"], xyz_map_m=xyz.tolist(),
                                 yaw_rad=box["yaw"], dimensions_m=list(box["dimensions"]))
        require("a9" in actors and ("a3" in actors) == (edit["delete"] is None), "World actors")
        return dict(scene=self.scene["scene"], case=self.case, raw=i, timestamp_us=frame["timestamp_us"],
                    time_s=plan["time_s"], T_map_ego=ego.tolist(), actors=actors, edit=edit)

    def calibration(self, i, cam, row):
        v = self.photos[i,cam]
        shift = self.plan[i]["ego_delta_map_m"]
        T = np.array(v["T_source_world_from_camera"], float)
        T[:3, 3] += self.origins[i] + shift
        K = np.array(v["K"], float)
        K[:2, 2] -= .5
        delta = (v["timestamp_s"] - self.timestamps[i]/1e6)*1e3
        require(v["frame_timestamp_us"] == self.timestamps[i] and row["raw"] == i and
                abs(delta-v["exposure_offset_ms"]) < .001 and abs(v["model_timestamp"]-row["exposure"]) < 1e-7
                and np.allclose(T,row["camera"],rtol=0,atol=1e-8)
                and np.allclose(K,row["K"],rtol=0,atol=1e-8), f"{cam}/{i} exposure, pose or calibration")
        op = s.edit(self.plans, self.case, i)
        require(row["edit"] == (dict(actor="a3",remove=True) if op["delete"] else op)
                and row["gold_error"] == 0, f"{cam}/{i} physical intervention")
        return dict(T_map_camera=T, K_native=K, K=recam_K(K), exposure_timestamp_s=v["timestamp_s"],
                    exposure_offset_ms=v["exposure_offset_ms"], model_timestamp=row["exposure"])


class Observations:
    """Require a passing audit by default. review_only makes flagged data explicit."""
    def __init__(self, root, audit_path, *, review_only=False):
        self.root = Path(root).resolve(strict=True)
        self.audit = audit = read(audit_path)
        require(audit["schema"] == SCHEMA and audit["verified"] is True and audit["offline_only"] is True
                and audit["frames"] == COUNT and audit["checkpoint"] == MODEL and audit["cameras"] == list(CAM)
                and audit["run"] == self.root.name, "Missing or incompatible audit")
        self.accepted = audit["sync_pass"] is True and audit["cross_view_pass"] is True
        require(self.accepted or review_only is True, "Failed triplet audit, use review_only=True to inspect")
        self.case = case = audit["case"]
        self.scene = Scene(case)
        require(audit["scene_binding"] == self.scene.scene and audit["states_sha256"] == proof(self.scene.state_sha),
                "Physical source differs from release")
        self.native, self.output = {}, {}
        for cam in CAM:
            stream = read(self.root/"tri"/cam/"stream.json", audit["streams"][cam])
            require(stream["case"] == case and stream["camera"] == cam and stream["checkpoint"] == MODEL
                    and stream["verified"], "Wrong stream")
            self.native[cam] = read(self.root/"native"/case/cam/"complete.json", stream["native_sha256"])["rows"]
            self.output[cam] = read(self.root/"outputs"/case/(cam+".json"), stream["joined_sha256"])["rows"]

    def __len__(self):
        return COUNT

    def __getitem__(self, raw):
        if type(raw) is not int or not 0 <= raw < COUNT:
            raise IndexError("Use an integer raw index from 0 to 198")
        state = self.scene.state(raw)
        require(proof(state) == self.scene.state_sha[raw], "World state changed")
        views = {}
        for cam in CAM:
            frame, row = self.output[cam][raw], self.native[cam][raw]
            require(frame["raw"] == raw, "Timeline changed")
            calib = self.scene.calibration(raw, cam, row)
            owner = self.root/"native"/self.case/cam/f"raw{raw:03d}"/"owner.png"
            views[cam] = dict(rgb=png(frame["path"], frame["sha256"]), **calib,
                              owner_native=png(owner,row["files"]["owner.png"],True,NATIVE))
        return dict(raw=raw, frame_timestamp_us=state["timestamp_us"], time_s=state["time_s"],
                    world_state=state, views=views, owner_ids=dict(self.scene.owner_ids),
                    offline_only=True, causal=False, audit_pass=self.accepted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("--raw", type=int)
    p.add_argument("--review-only", action="store_true")
    args = p.parse_args()
    data = Observations(args.root, args.audit, review_only=args.review_only)
    sample = [args.raw] if args.raw is not None else range(len(data))
    checks = []
    for i in sample:
        f = data[i]
        checks.append([i, f["frame_timestamp_us"], proof(f["world_state"]),
                       *[digest(f["views"][k]["rgb"].tobytes()) for k in CAM]])
    print(json.dumps(dict(offline_only=True, case=data.case, count=len(checks), audit_pass=data.accepted,
                          frames_sha256=proof(checks), audit_sha256=sha(args.audit))))
