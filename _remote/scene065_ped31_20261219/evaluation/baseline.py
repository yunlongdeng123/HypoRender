"""Read the old S1 35K, real photos and annotations for evaluation only.

From the scene065_ped31_20261219 job: evaluate_frame(..., **get(raw,camera)).
No render or training dependencies. The held-out observations are opened only
when explicitly requesting their corresponding evaluation frames.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import gzip
import json

import numpy as np
from PIL import Image
from .ped31_eval import CAMERAS, _camera

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT.parent
MEDIA = JOBS / "S1_front3_vehicle_box_only_20261210/extension40/media/step_035000"
VIEWS = JOBS / "S1_full_scene_retrain_20261206/prepared/views.json"
TRACKS = JOBS / "hugsim_alignment_20261206/data/physics/map_tracks.json.gz"
OBS = ROOT / "observations"
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
VIEW_PIN = "193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4"
TRACK_PIN = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
PED = "hwjbzpqVKF5st6Cw21qCyg"
# From context/reference_actor_candidates/actor_aliases.csv, scene waymo-val-065.
IDS = {"a9": "NTjq-OhZ_97OMJ4xwJAxXg", "a3": "FDoqPvKui7wiOzIdTqqYiw",
       "a10": "OPSWYvN-v6rFs-PVaUpiaw", "a27": "sRHdWSdcMDdUZIdQiZXJhw"}
SIZE = (320, 480)
SIGNS = np.array(list(product((-.5, .5), repeat=3)))


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(path, pin):
    buf = Path(path).read_bytes()
    _check(sha256(buf).hexdigest() == pin, f"Input digest mismatch: {path}")
    return buf


def _rgb(blob, width):
    with Image.open(BytesIO(blob)) as im:
        _check(im.size == (width, 320) and im.mode == "RGB", "Unexpected physical camera RGB")
        return np.array(im)


def _box(bounds):
    """Project continuous bounds onto all pixel cells intersecting the rectangle."""
    x0, y0, x1, y1 = np.asarray(bounds, dtype=float)
    _check(np.isfinite(bounds).all() and x0 <= x1 and y0 <= y1, "Invalid projected rectangle")
    m = np.zeros(SIZE, dtype=bool)
    x, y = np.floor([x0+.5, y0+.5]).astype(int).clip(0, [480, 320])
    u, v = np.ceil([x1+.5, y1+.5]).astype(int).clip(0, [480, 320])
    m[y:v, x:u] = True
    return m


def _vehicle(box, view):
    if box is None:
        return np.zeros(SIZE, bool)
    t = np.asarray(view["T_source_world_from_camera"])
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    corners = (SIGNS * box["dimensions"]) @ rot.T + box["xyz"]
    q = (corners - t[:3, 3]) @ t[:3, :3] @ np.array(view["K"]).T
    if q[:, 2].max() < .2:
        return np.zeros(SIZE, bool)
    if q[:, 2].min() < .2:
        return None  # A box crossing the camera near plane has no stable rectangle.
    uv = q[:, :2] / q[:, 2:] - .5
    return _box(np.r_[uv.min(0), uv.max(0)])


def _person(info):
    if info["status"] in ("outside_fov", "no_track"):
        return np.zeros(SIZE, bool)
    if not info.get("accepted", 0):
        return None  # No independent evidence of visibility, including occlusions.
    return _box(info["xyxy"])


@lru_cache(maxsize=1)
def _index():
    v = json.loads(_read(VIEWS, VIEW_PIN))
    views = {(r["raw"], r["camera"]): r for r in v}
    _check(len(v) == 597 and set(views) == set(product(range(199), CAMERAS)), "Views")
    f = json.loads(gzip.decompress(_read(TRACKS, TRACK_PIN)))["frames"]
    _check([r["raw"] for r in f] == list(range(199)), "World clock")
    boxes = [{b["track_id"]: b for b in r["boxes"] if b["track_id"] in IDS.values()} for r in f]
    _check({k for row in boxes for k in row} == set(IDS.values()), "Vehicle identity")
    m = json.loads((OBS/"metrics.json").read_bytes())
    _check(m["verified"] and m["stage"] == "full" and m["track_id"] == PED
           and m["views"] == VIEW_PIN and [r["raw"] for r in m["frames"]] == list(range(199))
           and tuple("CAM_" + k.upper() for k in m["camera_order"]) == CAMERAS, "Observation provenance")
    return views, boxes, m


@lru_cache(maxsize=1)
def _manifest():
    m = json.loads((MEDIA/"manifest.json").read_bytes())
    _check(m["sha256"] == MODEL and m["step"] == 35000 and not m["engineering"]
           and tuple(m["cameras"]) == CAMERAS and m["size"] == [1440, 320]
           and [r["raw"] for r in m["frames"]] == list(range(199)), "35K manifest")
    return m


@lru_cache(maxsize=1)
def _strip(raw):
    spec = _manifest()["frames"][raw]
    _check(spec["file"] == f"raw{raw:03}.png", "Wrong 35K raw")
    return _rgb(_read(MEDIA / spec["file"], spec["sha256"]), 1440)


@lru_cache(maxsize=2)
def _points(split):
    package = _index()[2]["packages"][split]
    _check(package["file"] == split+".npz", "Observation split filename")
    keys = ("sup_raw", "sup_camera", "sup_x", "sup_y", "sup_weight")
    with np.load(BytesIO(_read(OBS/package["file"], package["sha256"])), allow_pickle=False) as z:
        times = [i for i in range(199) if (i % 5 == 4) == (split == "val")]
        _check(z["raw"].tolist() == times and set(z["sup_raw"].tolist()) <= set(times),
               "Supervision split")
        return {k: z[k] for k in keys}


def get(raw, camera="CAM_FRONT", *, include_old=True, edges=False):
    """Return keyword arguments for evaluate_frame at one calibrated native view."""
    camera = _camera(camera)
    _check(isinstance(raw, (int, np.integer)) and 0 <= raw <= 198, "Wrong raw")
    index = CAMERAS.index(camera)
    views, boxes, obs = _index()
    view = views[raw, camera]
    reference = _rgb(_read(view["image"], view["input_sha256"]["image"]), 480)
    before = _strip(raw)[:, index*480:(index+1)*480].copy() if include_old else None
    split = "val" if raw % 5 == 4 else "train"
    frame = obs["frames"][raw]
    _check(frame["split"] == split, "Split mismatch")
    v = frame["views"][obs["camera_order"][index]]
    mask = _person(v)
    p = _points(split)
    select = (p["sup_raw"] == raw) & (p["sup_camera"] == index)
    x, y = p["sup_x"][select], p["sup_y"][select]
    _check(((x >= 0) & (y >= 0) & (x < 480) & (y < 320)).all(), "LiDAR projection bounds")
    support = np.zeros(SIZE, np.float32)
    support[y, x] = p["sup_weight"][select]
    _check(np.count_nonzero(support) == len(x) == v.get("accepted", 0), "LiDAR count")
    if edges and camera=="CAM_FRONT":
        from core.edge import add_evaluation
        mask=add_evaluation(raw,v.get('xyxy'),mask,support)
    cars = {alias: _vehicle(boxes[raw].get(track), view) for alias, track in IDS.items()}
    return dict(before=before, reference=reference, mask=mask, cars=cars,
                support=support, mask_kind="projection")
