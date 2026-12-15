"""CPU audit for the independent right10 right-camera geometry04 candidate.

python -Bu full_guard_audit.py --preflight   # read-only source replay, no acceptance
python -Bu full_guard_audit.py               # audit, optional align04 and readback

Use Observations(version="raw" or "align04") for offline playback. A flagged
version is accessible only with review_only=True. All 35K layers remain in
full_right10_01. No individual frame can be exchanged between output streams.
"""
from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import full_guard_stream as guard
import full_audit as original
import tri_audit as tri
import tri_observation as obs
import tri_post
import tri_register
from tri_audit import CAM, COUNT, MODEL, NATIVE, digest, png, processed, proof, read, require, sha, visual
from tri_run import immutable

ROOT, PARENT = guard.ROOT, guard.PARENT
TRI = ROOT / "tri"
CASE, RIGHT = "right10", "front_right"
STARTS = (0, 78)
REPAIRED = list(range(21, 56))


def copied(cam):
    """Validate the lightweight mirrors. Original PNG and MP4 stay in PARENT."""
    require(cam in CAM[:2], "Only left and front streams are reused")
    for rel in (Path("tri")/cam/"stream.json", Path("tri")/cam/"video.json",
                Path("outputs")/CASE/(cam+".json")):
        path = ROOT/rel
        require(path.resolve(strict=True) == path and sha(path) == sha(PARENT/rel), "Mirror changed " + str(rel))


def checks(root):
    require(root == ROOT == guard.HERE/"full_guard01" and ROOT.resolve(strict=True) == ROOT
            and TRI.resolve(strict=True) == TRI and guard.STREAM == TRI/RIGHT and guard.CASE == CASE
            and PARENT == original.rec.directory(CASE) and guard.METHOD == "geometry04", "Wrong guard roots")
    done, scene = original.checks(PARENT)
    require(scene.case == CASE and done["case"] == CASE and done["training"] == 0, "Wrong 35K control")
    return done, scene


def inputs():
    """Check the two actual prepared files and independently bound the intervention."""
    plan = read(ROOT/"recam_plan.json")
    require(plan["code"] == guard.code() and plan["case"] == CASE and plan["camera"] == RIGHT
            and plan["checkpoint"] == MODEL and plan["geometry"] == sha(guard.SOURCE)
            and plan["steps"] == 50 and plan["offset"] == plan["seed"] == plan["training"] == 0,
            "Candidate binding changed")
    pairs, unique, changed = {}, {}, set()
    for st in STARTS:
        path = guard.STREAM/str(st)/"pair.json"
        p = read(path, plan["pairs"][str(st)])
        parent = original.rec.material(CASE, RIGHT, st)
        require(p == guard.material(st) and p["frame_count"] == len(p["rows"]) == 121
                and p["geometry_sha256"] == plan["geometry"] and p["checkpoint_sha256"] == MODEL
                and p["raw_start"] == st and p["route"] == guard.ROUTE and p["method"] == guard.METHOD
                and p["root"] == str(ROOT) and p["prior_root"] == str(PARENT), "Unbound geometry04 pair")
        for j, (r, old) in enumerate(zip(p["rows"], parent["rows"])):
            i = st+j
            key = dict(r,step=0)
            require(unique.setdefault(i,key) == key and r["raw"] == i and r["step"] == j
                    and r["condition"] == old["condition"]
                    and all(r[z] == old[z] for z in old if z not in ("source","appearance")),
                    f"Native condition, clock or overlap drift at {i}")
            if r["source"]["rgb_sha256"] != old["source"]["rgb_sha256"]:
                changed.add(i)
                require(r["appearance"] == guard.METHOD, f"Unmarked change at {i}")
            else:
                require(r == old, f"Different original source at {i}")
        pairs[st] = p
    require(sorted(unique) == list(range(COUNT)) and sorted(changed) == REPAIRED, "Unexpected intervention")
    return plan, pairs


class Camera(original.Camera):
    def __init__(self, root, scene, cam, done):
        require(root == ROOT and cam in CAM, "Unknown scene or camera")
        if cam != RIGHT:
            copied(cam)
            # The original reader decodes the original video and checks every
            # input and raw output. tri.audit separately checks the mirror.
            super().__init__(PARENT, scene, cam, done)
            return
        self.root, self.scene, self.cam = ROOT, scene, RIGHT
        self.folder = original.rec.native(CASE, RIGHT)
        self.native = original.original(PARENT, scene, RIGHT, done)
        plan, pairs = inputs()
        gate = guard.gate(plan["device"])
        path = guard.STREAM/"stream.json"
        self.digest = sha(path)
        self.stream = s = read(path,self.digest)
        require(gate == ROOT/"recam_gate.json" and s["gate_sha256"] == sha(gate)
                and s["verified"] and s["offline_only"] and s["case"] == CASE and s["camera"] == RIGHT
                and s["method"] == guard.METHOD and s["checkpoint"] == MODEL and s["training"] == 0
                and s["frames"] == COUNT and s["formal_steps"] == 100 and s["first_of_second"] == 99
                and s["native_sha256"] == done["receipts"][RIGHT]
                and [w["start"] for w in s["windows"]] == list(STARTS), "Wrong guard stream")
        self.join = joined = read(ROOT/"outputs"/CASE/(RIGHT+".json"),s["joined_sha256"])
        require(joined["gate"] == s["gate_sha256"] and joined["fps"] == 10 and joined["first_of_second"] == 99
                and joined["case"] == CASE and joined["camera"] == RIGHT and joined["checkpoint"] == MODEL
                and [f["raw"] for f in joined["rows"]] == list(range(COUNT)), "Invalid guard splice")
        self.windows = {}
        for w in s["windows"]:
            st = w["start"]
            d = guard.STREAM/str(st)
            record = d/"formal/complete.json"
            r = read(record,w["receipt_sha256"])
            x = r["identity"]
            require(w["job"] == r["phase"] == "formal" and r["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE"
                    and w["path"] == str(record) and w["pair"] == r["pair_path"] == str(d/"pair.json")
                    and w["pair_sha256"] == x["pair_sha256"] == plan["pairs"][str(st)]
                    and x["case"] == CASE and w["camera"] == x["camera"] == RIGHT and x["raw_start"] == st
                    and x["method"] == guard.METHOD and x["route"] == guard.ROUTE and x["code"] == plan["code"]
                    and x["checkpoint_sha256"] == MODEL and x["offset_m"] == x["seed"] == r["optimizer_updates"] == 0
                    and x["steps"] == w["steps"] == len(r["calls"]) == r["finite_model_outputs"] == 50
                    and w["cuda_s"] == r["real_cuda_sampling_seconds"] > 0
                    and r["hardware"] == plan["device"]["hardware"] and not r["changed_neural_layers"]
                    and len(r["frames"]) == 121 and Path(r["attempt"]).parent == record.parent/"attempts",
                    f"Unbound formal inference {st}")
            for j,f in enumerate(r["frames"]):
                require(Path(f["path"]) == Path(r["attempt"])/"frames"/f"raw{st+j:03d}.png", "Wrong output origin")
            self.windows[st] = pairs[st]["rows"], r["frames"]
        self.samples, self.seam, self.overlap, self.outputs = [], [], [], []
        self.rgb = hashlib.sha256()


@contextmanager
def bound():
    """tri_post builds its own subclass of tri.Camera during alignment."""
    saved = tri.checks, tri.Camera
    tri.checks, tri.Camera = checks, Camera
    try:
        yield
    finally:
        tri.checks, tri.Camera = saved


class Observations(obs.Observations):
    def __init__(self, case=CASE, version="raw", review_only=False):
        require(case == CASE and version in ("raw","align04"), "Unknown guard release")
        done, self.scene = checks(ROOT)
        # The inherited reader uses root only to access immutable native owner maps.
        self.case, self.root, self.release = case, PARENT, ROOT
        raw = read(TRI/"audit.json")
        self.audit = a = raw if version == "raw" else read(TRI/version/"audit.json")
        if version != "raw":
            require(a["version"] == version and a["raw_audit_sha256"] == sha(TRI/"audit.json")
                    and a["streams"] == raw["streams"] and a["binding_sha256"] == sha(TRI/version/"binding.json")
                    and (not a["accepted"] or tri_post.tri_cut.valid(raw,a)), "Unbound alignment")
        self.accepted = a["sync_pass"] is True and a["cross_view_pass"] is True
        require(a["verified"] and a["accepted"] == self.accepted and a["offline_only"] and not a["causal"]
                and a["run"] == ROOT.name and a["case"] == CASE and a["checkpoint"] == MODEL
                and a["frames"] == COUNT and a["images"] == 597 and a["cameras"] == list(CAM)
                and a["timestamp_us"] == self.scene.timestamps and a["states_sha256"] == proof(self.scene.state_sha)
                and a["limits"] == visual.LIMITS and raw["geometry_sha256"] == sha(guard.SOURCE)
                and (self.accepted or review_only is True), "Unverified release or missing review_only=True")
        self.native, self.output = {}, {}
        for cam in CAM:
            if cam != RIGHT:
                copied(cam)
            stream = read(TRI/cam/"stream.json",a["streams"][cam])
            method = guard.METHOD if cam == RIGHT else original.rec.METHOD
            require(stream["verified"] and stream["case"] == CASE and stream["method"] == method
                    and stream["checkpoint"] == MODEL and stream["camera"] == cam
                    and stream["native_sha256"] == done["receipts"][cam], "Unbound stream " + cam)
            self.native[cam] = read(original.rec.native(CASE,cam)/"complete.json",stream["native_sha256"])["rows"]
            if version == "raw":
                d = read(ROOT/"outputs"/case/(cam+".json"),stream["joined_sha256"])
            else:
                d = read(TRI/version/cam/"frames.json",a["aligned"][cam])
            require(d["case"] == CASE and d["camera"] == cam
                    and [r["raw"] for r in d["rows"]] == list(range(COUNT)), "Invalid playback frame index")
            self.output[cam] = d["rows"]


def replay(data):
    rows = []
    for i in range(COUNT):
        x = data[i]
        require(x["raw"] == i and x["offline_only"] and not x["causal"]
                and all(not v["rgb"].flags.writeable for v in x["views"].values()), "Unsafe readback")
        rows.append([i,x["frame_timestamp_us"],proof(x["world_state"]),
                     *[digest(x["views"][k]["rgb"].tobytes()) for k in CAM]])
    return proof(rows)


def preflight():
    """Read all prepared inputs without constructing, publishing or selecting any ReCam output."""
    done, scene = checks(ROOT)
    _, right = inputs()
    data = obs.Observations.__new__(obs.Observations)
    data.root, data.case, data.scene, data.accepted = PARENT, CASE, scene, False
    data.native, data.output = {}, {}
    for cam in CAM:
        native = data.native[cam] = original.original(PARENT,scene,cam,done)
        unique = {}
        for st in STARTS:
            p = right[st] if cam == RIGHT else original.rec.material(CASE,cam,st)
            for j,r in enumerate(p["rows"]):
                i = st+j
                entry = dict(r,step=0)
                require(r["raw"] == i and r["step"] == j and r["camera"] == cam and r["key"] == f"raw{i:03d}"
                        and r["timestamp_s"] == i/10 and r["timestamp_us"] == scene.timestamps[i]
                        and r["exposure_s"] == native[i]["camera_timestamp_s"]
                        and unique.setdefault(i,entry) == entry, "Input correspondence " + cam)
        require(sorted(unique)==list(range(COUNT)), "Incomplete input coverage")
        data.output[cam] = []
        for i,x in unique.items():
            prior = native[i]
            path = original.rec.native(CASE,cam)/x["key"]/"native.png"
            raw = png(path,prior["files"]["native.png"],size=NATIVE)
            condition = x["condition"]
            rgb = png(condition["path"],condition["sha256"])
            require(digest(raw.tobytes()) == prior["rgb"] and np.array_equal(rgb,processed(raw))
                    and digest(rgb.tobytes()) == condition["rgb_sha256"], "Different 35K condition")
            data.output[cam].append(dict(raw=i,**x["source"]))
        print("Checked 35K, exposure and prepared conditions",cam,COUNT,flush=True)
    # Exercise the same read-only RGB/owner/calibration path as the release.
    rows = []
    for i in range(COUNT):
        packet = data[i]
        keys = [digest(packet["views"][cam]["rgb"].tobytes()) for cam in CAM]
        require(keys == [data.output[cam][i]["rgb_sha256"] for cam in CAM]
                and not packet["audit_pass"] and packet["offline_only"], "Input readback")
        rows.append([i,packet["frame_timestamp_us"],proof(packet["world_state"]),*keys])
    return dict(case=CASE,scope="source_only",verified=False,accepted=False,frames=COUNT,images=597,
                reused_inputs=list(CAM[:2]),right_source_changed=len(REPAIRED),condition_changes=0,
                source_replay_sha256=proof(rows),states_sha256=proof(scene.state_sha),geometry_sha256=sha(guard.SOURCE))


def audit():
    version = "raw"
    with bound():
        raw = tri.audit(ROOT,Camera)
        raw["code"].update({Path(p).name:sha(p) for p in (original.__file__,guard.__file__,__file__)})
        raw.update(geometry_sha256=sha(guard.SOURCE),parent_run=PARENT.name,reused_cameras=list(CAM[:2]),
                   right_source_changed=REPAIRED,guard_plan_sha256=sha(ROOT/"recam_plan.json"))
        immutable(TRI/"audit.json",raw)
        if not raw["accepted"] and (raw["sync_pass"] or tri_register.profile(raw)):
            try:
                tri_post.aligned(ROOT,"align04")
            except SystemExit as exc:
                if exc.code != 2:
                    raise
            aligned = read(TRI/"align04/audit.json")
            if aligned["accepted"]:
                version = "align04"
    dataset = Observations(version=version,review_only=True)
    record = TRI/("audit.json" if version=="raw" else "align04/audit.json")
    summary = dict(case=CASE,version=version,frames=COUNT,frames_sha256=replay(dataset),audit_sha256=sha(record),
                   offline_only=True,review_only=not dataset.accepted,sync_pass=dataset.audit["sync_pass"],
                   cross_view_pass=dataset.audit["cross_view_pass"],visual_acceptance=None)
    immutable(TRI/"readback.json",summary)
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",action="store_true")
    print(json.dumps(preflight() if parser.parse_args().preflight else audit(),allow_nan=False),flush=True)
