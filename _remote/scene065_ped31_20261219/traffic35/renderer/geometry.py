"""Reconstruct calibrated camera rays and actor poses from physics, without a GPU."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


CAMS = dict(left="CAM_FRONT_LEFT", front="CAM_FRONT", right="CAM_FRONT_RIGHT")
BRANCHES = ("plain", "yield")
STEPS = dict(four=(0, 42, 60, 68), clip=tuple(range(60, 77)), full=tuple(range(81)))
TRACK = dict(a9="NTjq-OhZ_97OMJ4xwJAxXg", a20="bzFbWRrSGOgEaXxnuGV0tw", ped31="hwjbzpqVKF5st6Cw21qCyg")
TAGS = dict(a9=10, a20=21, ped31=1031)
EGO_BOX = np.array([1.458, 0, .9])
CORNERS = np.array(list(itertools.product([-.5, .5], repeat=3)))


def check(value, msg):
    if not value:
        raise ValueError(msg)


def sha(path):
    d = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rigid(mat):
    a = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    r = a[:3, :3]
    check(np.isfinite(a).all() and np.max(abs(r.T @ r - np.eye(3))) < 2e-5
          and np.linalg.det(r) > 0 and np.max(abs(a[3] - [0, 0, 0, 1])) < 1e-7, "Bad pose")
    return a


def yaw(T):
    return math.atan2(T[1, 0], T[0, 0])


def wrap(v):
    return math.atan2(math.sin(v), math.cos(v))


def xyz(obj):
    c = np.array([obj["x"], obj["y"], obj["z"]], dtype=float)
    check(np.isfinite(c).all() and math.isfinite(obj["yaw"]), "Invalid world box")
    return c


def pose_at(ref, center, heading):
    # Retain the sensor's measured roll/pitch. The simulation controls x,y,z,yaw.
    r = Rotation.from_euler("z", wrap(heading - yaw(ref))).as_matrix()
    target = ref.copy()
    target[:3, :3] = r @ ref[:3, :3]
    target[:3, 3] = center
    return rigid(target)


def project(T_camera, K, dims, T_actor, width, height):
    """Return a clipped 2-D box in edge coordinates. Pixel centres are u+.5,v+.5."""
    m = np.linalg.inv(T_camera) @ T_actor
    c = m[:3, 3]
    pts = (CORNERS * dims) @ m[:3, :3].T + c
    uvz = pts @ K.T
    center = ((K @ c)[:2] / c[2] - .5).tolist() if c[2] > .1 else None
    box = None
    if uvz[:, 2].min() > .1:
        uv = uvz[:, :2] / uvz[:, 2:3]
        a = np.floor(uv.min(0)).astype(int).clip([0, 0], [width, height])
        b = np.ceil(uv.max(0)).astype(int).clip([0, 0], [width, height])
        if (b > a).all():
            box = [*a.tolist(), *b.tolist()]
    return dict(box=box, center_uv=center, depth_m=float(c[2]),
                world_box=T_actor.tolist(), dimensions_m=np.asarray(dims).tolist())


def choose_poses(valid, pose, offset):
    """Continue the last six missing frames from an earlier matching walk phase."""
    check(set(range(70, 145)) <= valid, "Unexpected rig coverage")
    result = {t: t for t in range(70, 151) if t in valid}
    missing = sorted(set(range(70, 151)) - set(result))
    if not missing:
        return result
    check(missing == list(range(145, 151)), "Unexpected rig gap")
    # Match three frames of local bone rotations plus root offset, never the
    # pedestrian's recorded position. Both policies use the same continuation.
    def cost(j):
        return (np.mean((pose[j-2:j+1] - pose[142:145])**2)
                + np.mean((offset[j-2:j+1] - offset[142:145])**2))
    anchor = min((t for t in range(101, 139) if set(range(t-2, t+7)) <= valid), key=cost)
    result.update({t: anchor + t - 144 for t in missing})
    return result


class Geometry:
    def __init__(self, job, states, scale=1):
        self.job = Path(job)
        data = read(states)
        check(data["schema"] == "scene065.traffic-pair.v1" and data["track_ids"] == TRACK
              and data["ego_center_in_vehicle"] == EGO_BOX.tolist(), "Scene or identity mismatch")
        self.physics_dims = {k: np.asarray(data["dims"][k]) for k in TAGS}
        self.frames = {b: data["branches"][b]["frames"] for b in BRANCHES}
        check((data["fps"], data["raw_start"]) == (10, 70), "Unexpected trajectory clock")
        check(scale in (1, 2), "Only calibrated 480x320 or 2x sampling supported")
        self.scale = scale
        self.width, self.height = 480 * scale, 320 * scale
        runtime = self.job / "runtime"
        cfg = read(runtime / "config_C.json")
        self.norm = np.loadtxt(runtime / "inputs/transform_matrix.txt")
        self.unit = float(np.linalg.norm(self.norm[:3, 0]))
        self.model_pose(np.eye(4))
        roster = read(Path(cfg["editable_root"]) / "actor_roster.json")
        self.ids = {label: roster[str(label)] for label in cfg["dynamic_actor_ids"]}
        check(len(set(self.ids.values())) == len(self.ids) and
              all(self.ids[TAGS[a]] == TRACK[a] for a in ("a9", "a20")), "Roster mismatch")
        self.rev = {track: label for label, track in self.ids.items()}
        check(sha(cfg["front3_views"]) == cfg["front3_views_sha256"], "Altered camera registry")
        self.views = {(r["raw"], r["camera"]): r for r in read(cfg["front3_views"])}
        with np.load(self.job / "observations/poses.npz", allow_pickle=False) as z:
            self.ped = z["T_source_actor"]
            self.ped_dims = z["size"]
            present = z["present"]
        with np.load(self.job / "observations/rig.npz", allow_pickle=False) as z:
            self.poses = choose_poses(set(np.where(z["valid"] & present)[0]), z["pose"], z["offset"])
            self.measured = set(np.where(z["measured"])[0])
        self.bindings = dict(states=sha(states), cameras=cfg["front3_views_sha256"],
                             norm=sha(runtime / "inputs/transform_matrix.txt"),
                             roster=sha(Path(cfg["editable_root"]) / "actor_roster.json"),
                             poses=sha(self.job / "observations/poses.npz"),
                             rig=sha(self.job / "observations/rig.npz"))
        self.refs = {}
        self.dims = {}
        self.error = dict(xyz_m=0., yaw_rad=0., map_offset_m=0., camera_se3=0.)
        self.mounts = {}
        for (t, camera), row in sorted(self.views.items()):
            mount = np.linalg.inv(rigid(row["T_world_from_ego_exposure"])) @ rigid(row["T_source_world_from_camera"])
            ref = self.mounts.setdefault(camera, mount)
            drift = float(abs(mount - ref).max())
            self.error["mount_drift"] = max(self.error.get("mount_drift", 0.), drift)
            check(drift < 1e-8 and 2.115 < mount[2,3] < 2.117, "Physical camera mount changed")
        check(len(self.views)==597 and len(self.mounts)==3, "Expected all 597 calibrations")
        self.observations(cfg)
        # The utility vehicle and its overhead equipment are two Waymo tracks.
        # Only the displayed equipment follows its carrier. The archived policy
        # trajectory and all contact decisions stay byte-for-byte unchanged.
        self.carrier, self.equipment = "_5I5hn_f7wcVb0-8HolQcg", "iRrRRH9A1cVpEnQ2FQ9ywA"
        link = np.stack([np.linalg.inv(r[self.carrier]) @ r[self.equipment] for r in self.refs.values()])
        self.attachment = rigid(link[0])
        drift = float(np.max(np.linalg.norm(link[:,:3,3] - self.attachment[:3,3],axis=1)))
        check(len(link)==81 and drift < .5, "Utility equipment not attached in reference")
        self.bindings["visual_assembly"] = dict(carrier="a19",upper="a23",
            relative_raw070=self.attachment.tolist(),reference_max_drift_m=drift,
            physics_modified=False)
        for k, dims in self.physics_dims.items():
            check(np.max(abs(self.dims[70][k] - dims)) < .002, "Wrong dimensions for " + k)
        self.validate()

    def model_pose(self, mat):
        T = self.norm @ rigid(mat)
        T[:3, :3] /= self.unit
        return rigid(T)

    def observations(self, cfg):
        folder = Path(cfg["editable_observations"]) / "observations"
        digest = hashlib.sha256()
        for raw in range(70, 151):
            path = folder / ("%03d.json" % raw)
            raw_data = path.read_bytes()
            digest.update(raw_data)
            obs = json.loads(raw_data)
            check(obs["raw"] == raw, "Physical timestamp mismatch")
            by_track = {box["track"]: box for box in obs["boxes"]}
            poses = {tid: rigid(by_track[tid]["world_from_actor"]) for tid in self.rev if tid in by_track}
            dims = {tid: np.array(by_track[tid]["dimensions"]) for tid in poses}
            for alias in ("a9", "a20"):
                poses[alias] = poses.pop(TRACK[alias])
                dims[alias] = dims.pop(TRACK[alias])
            poses["ped31"] = rigid(self.ped[raw])
            dims["ped31"] = self.ped_dims[raw]
            ego = rigid(obs["ego_world"]).copy()
            ego[:3, 3] += ego[:3, :3] @ EGO_BOX
            poses["ego"] = ego
            self.refs[raw], self.dims[raw] = poses, dims
        self.bindings["actor_observations"] = digest.hexdigest()

    def validate(self):
        for branch, frames in self.frames.items():
            check(len(frames) == 81, "Expected 81 physical states per branch")
            for step, frame in enumerate(frames):
                raw = 70 + step
                check((frame["raw"], frame["step"]) == (raw, step)
                      and abs(frame["t"] - step * .1) < 1e-5, "State clock")
                for name in CAMS.values():
                    v = self.views[raw, name]
                    check(v["frame_timestamp_us"] == frame["map_timestamp"] and
                          (v["W"], v["H"]) == (480, 320), "Camera clock or resolution")
                    w = v["exposure_offset_ms"] / 100.
                    check(0 <= w <= 1 and abs((v["model_timestamp"] + 1.98) / .02 - raw - w) < .005,
                          "Camera model time")
                    if step + 1 < len(frames):
                        delta = np.array(v["T_world_from_camera"])[:3, 3] - np.array(v["T_source_world_from_camera"])[:3, 3]
                        lerp = ((1-w) * np.asarray(frame["map_offset"]) +
                                w * np.asarray(frames[step+1]["map_offset"]))
                        self.error["map_offset_m"] = max(self.error["map_offset_m"], float(np.linalg.norm(delta - lerp)))
                for key in ("a9", "a20", "ped31", "ego"):
                    src = frame["original"][key]
                    ref = self.refs[raw][key]
                    check(src is not None, "Missing original anchor")
                    self.error["xyz_m"] = max(self.error["xyz_m"], float(np.linalg.norm(xyz(src) - ref[:3, 3])))
                    self.error["yaw_rad"] = max(self.error["yaw_rad"], abs(wrap(src["yaw"] - yaw(ref))))
                    xyz(frame[key])
                check(not set(TRACK.values()) & set(frame["others"]), "Duplicate actors")
                for tid, box in frame["others"].items():
                    if tid in self.rev:
                        xyz(box)
                if branch == "yield":
                    base = self.frames["plain"][step]
                    check(frame["original"] == base["original"] and frame["map_offset"] == base["map_offset"],
                          "Pair source mismatch")
                    check(np.linalg.norm(xyz(base["ped31"]) - xyz(frame["ped31"])) < 1e-5,
                          "Paired pedestrian trajectories differ")
        check(self.error["xyz_m"] < .003 and self.error["yaw_rad"] < .002 and self.error["map_offset_m"] < .001,
              "Physics and S1 frames do not match: %s" % self.error)

    def sample(self, branch, index, offset):
        """Interpolate the simulation in map space, then undo this exposure's map offset."""
        frames = self.frames[branch]
        index = min(float(len(frames)-1), max(0., index))
        lo = int(math.floor(index))
        hi = min(lo + 1, len(frames)-1)
        w = index - lo
        a, b = frames[lo], frames[hi]
        pa = {**a["others"], **{k: a[k] for k in ("a9", "a20", "ped31", "ego")}}
        pb = {**b["others"], **{k: b[k] for k in ("a9", "a20", "ped31", "ego")}}
        actor = {}
        for key in pa:
            if key not in TRACK and key not in self.rev and key != "ego":
                continue
            box = pa[key]
            c = xyz(box) + a["map_offset"]
            angle = box["yaw"]
            if key in pb and w:
                c += w * (xyz(pb[key]) + b["map_offset"] - c)
                angle += w * wrap(pb[key]["yaw"] - angle)
            ref = self.refs[a["raw"]].get(key)
            if ref is None:
                # Retain the last known local pitch/roll for a simulated actor that
                # has moved beyond the end of its source trajectory.
                ref = next(self.refs[t][key] for t in range(a["raw"], 69, -1) if key in self.refs[t])
            actor[key] = pose_at(ref, c - offset, angle)
        actor[self.equipment] = rigid(actor[self.carrier] @ self.attachment)
        return actor

    def reference_ego(self, branch, index, offset):
        frames = self.frames[branch]
        index = min(max(0., index), float(len(frames)-1))
        lo = math.floor(index)
        a, b = frames[lo], frames[min(lo+1, len(frames)-1)]
        w = index - lo
        x, y = a["original"]["ego"], b["original"]["ego"]
        center = (1-w)*(xyz(x)+a["map_offset"]) + w*(xyz(y)+b["map_offset"])
        heading = x["yaw"] + w * wrap(y["yaw"]-x["yaw"])
        return pose_at(self.refs[a["raw"]]["ego"], center-offset, heading)

    def exposure(self, branch, step, name):
        raw = 70 + step
        v = self.views[raw, CAMS.get(name, "CAM_FRONT")]
        cam_map = rigid(v["T_world_from_camera"])
        cam_source = rigid(v["T_source_world_from_camera"])
        offset = cam_map[:3, 3] - cam_source[:3, 3]
        physical_index = step + v["exposure_offset_ms"] / 100.
        actor = self.sample(branch, physical_index, offset)
        ego_box = actor["ego"]
        # Apply the simulated change at the same time to the measured exposure.
        # Avoid treating the scan clock as a measured camera pose.
        reference = self.reference_ego(branch, physical_index, offset)
        delta = ego_box @ np.linalg.inv(reference)
        ego = rigid(delta @ rigid(v["T_world_from_ego_exposure"]))
        # Both poses are measured in the source frame. The map offset is applied
        # exactly once to each simulated state in sample(), never to the mount.
        E = np.linalg.inv(rigid(v["T_world_from_ego_exposure"])) @ cam_source
        check(abs(E-self.mounts[v["camera"]]).max()<1e-8, "Exposure mount mismatch")
        T = rigid(ego @ E)
        self.error["camera_se3"] = max(self.error["camera_se3"], float(abs(np.linalg.inv(ego) @ T - E).max()))
        K = np.array(v["K"])
        if name == "observer":
            # Both arms use one measured optical pose and native intrinsics.
            anchor = self.views[110, "CAM_FRONT"]
            T = rigid(anchor["T_world_from_camera"]).copy()
            T[:3, 3] -= offset
            K = np.array(anchor["K"])
        K[:2] *= self.scale
        meta = dict(K=K.tolist(), world_camera=T.tolist(), exposure_offset_ms=v["exposure_offset_ms"],
                    map_offset=offset.tolist(), model_timestamp=v["model_timestamp"],
                    physics_index=min(80., max(0., physical_index)),
                    endpoint_clamped=not 0 <= physical_index <= 80,
                    tracked_vehicles=len(actor)-2, actors={})
        for key in TAGS:
            dims = self.physics_dims[key]
            meta["actors"][key] = project(T, K, dims, actor[key], self.width, self.height)
        return actor, T, K, meta
