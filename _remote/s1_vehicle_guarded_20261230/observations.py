"""Scene-065 training observations. Runtime loads only a pinned local JSON.

Counts are *opportunities*: no label establishes visibility, nonzero gradients,
confidence, a successful optimizer update, or permission to grow a Gaussian.
Step and window boundaries are 1-based and inclusive. A checkpoint's native
sampler is still authoritative. Check each actual draw before using its stats.
"""
from bisect import bisect_left, bisect_right
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "observations.json"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
ACTOR_IDS = (2, 3, 4, 8, 10, 11, 12, 13, 14, 18, 19, 20, 21, 23, 24, 26)
ACTORS = tuple(f"a{i-1}" for i in ACTOR_IDS)
TRAIN = tuple(i for i in range(199) if i % 5 != 4)
VIEWS = tuple((i, c) for i in TRAIN for c in CAMERAS)
STEPS = 25000
DRAW_SHA = "98ef8ef5f6fd2faea3dae3ccfde1e8e85c608a73c84214a2facc8f85cadc98bd"
CONFIG_SHA = "d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578"
PIN = "fd1159e54af3f1bc2942627fc1aa1cc51b931d549c5b3a594723ff9dcacbe5ec"
FIELDS = ("label_px", "core_px", "body_px", "depth_px")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    # Native CameraSampler sorts image_0/<id> before images/<raw>_<camera>.
    # Its time jitter uses a different RNG. Do not touch global Python RNG.
    rng = random.Random(0)
    ordered = sorted(VIEWS, key=lambda x: (x[1] != CAMERAS[0], x[0], x[1]))
    stack, draws = [], []
    digest = hashlib.sha256()
    for step in range(1, STEPS + 1):
        if not stack:
            stack = ordered.copy()
        raw, camera = stack.pop(rng.randrange(len(stack)))
        draws.append((raw, camera))
        digest.update(f"{step},{raw},{camera}\n".encode("ascii"))
    require(digest.hexdigest() == DRAW_SHA, "camera sequence drift")
    return tuple(draws)


class _History:
    def __init__(self):
        self.steps = []
        self.pixels = [0]
        self.raw = {}
        self.camera = {}
        self.body = []
        self.body_raw = {}
        self.depth = []
        self.depth_raw = {}

    def add(self, step, raw, camera, values):
        labels, core, body, depth = values
        if body:
            self.body.append(step)
            self.body_raw.setdefault(raw, []).append(step)
        if depth:
            self.depth.append(step)
            self.depth_raw.setdefault(raw, []).append(step)
        if core >= 8:
            self.steps.append(step)
            self.pixels.append(self.pixels[-1] + core)
            self.raw.setdefault(raw, []).append(step)
            self.camera.setdefault(camera, []).append(step)

    def summary(self, start, end):
        def count(times):
            return bisect_right(times, end) - bisect_left(times, start)

        def seen(times):
            j = bisect_left(times, start)
            return j < len(times) and times[j] <= end

        lo = bisect_left(self.steps, start)
        hi = bisect_right(self.steps, end)
        names = tuple(c for c in CAMERAS if seen(self.camera.get(c, ())))
        return dict(count=hi-lo, raws=sum(seen(x) for x in self.raw.values()),
                    cameras=len(names), camera_names=names,
                    first=self.steps[lo] if hi > lo else None,
                    last=self.steps[hi-1] if hi > lo else None,
                    pixels=self.pixels[hi]-self.pixels[lo],
                    body_count=count(self.body), depth_count=count(self.depth),
                    body_raws=sum(seen(x) for x in self.body_raw.values()),
                    depth_raws=sum(seen(x) for x in self.depth_raw.values()))


class Observations:
    """Identity opportunities by actor name. The history index is optional RAM only."""
    actors = ACTORS
    cameras = CAMERAS
    draw_sha256 = DRAW_SHA
    steps = STEPS

    def __init__(self, path):
        content = Path(path).read_bytes()
        self.sha256 = sha(content)
        require(self.sha256 == PIN, "unexpected observation manifest digest")
        doc = json.loads(content)
        require(doc["schema"] == 1 and doc["draw_sha256"] == DRAW_SHA
                and doc["steps"] == STEPS and doc["seed"] == 0
                and tuple(doc["train"]) == TRAIN and tuple(doc["actors"]) == ACTORS
                and tuple(doc["cameras"]) == CAMERAS and tuple(doc["fields"]) == FIELDS,
                "unexpected split or schema")
        self._draws = schedule()
        self._table = {}
        for raw, camera, sparse in doc["views"]:
            key = (raw, camera)
            require(key in VIEWS and key not in self._table, "bad view")
            self._table[key] = values = {}
            for actor, *row in sparse:
                require(actor in ACTORS and actor not in values and len(row) == 4
                        and all(type(x) is int and 0 <= x <= 480*320 for x in row)
                        and row[1] <= row[0] and row[3] <= row[2], "bad support")
                values[actor] = tuple(row)
        require(set(self._table) == set(VIEWS), "incomplete training set")
        self._history = {a: _History() for a in ACTORS}
        self._through = 0

    def draw(self, step):
        require(type(step) is int and 1 <= step <= STEPS, "invalid absolute step")
        return self._draws[step-1]

    def check(self, step, raw, camera_name):
        if (raw, camera_name) != self.draw(step):
            raise ValueError(f"train draw mismatch at step {step}")
        return True

    def lookup(self, raw, camera_name, actor):
        """One training observation. E.g. lookup(198, 'CAM_FRONT', 'a18')."""
        require(actor in ACTORS and (raw, camera_name) in self._table,
                "unknown actor or non-training view")
        row = self._table[raw, camera_name].get(actor, (0, 0, 0, 0))
        return dict(zip(FIELDS, row), eligible=row[1] >= 8)

    def at(self, step, start=1):
        """Summarize [start, step]. An empty interval includes no observations."""
        require(type(step) is int and type(start) is int and 0 <= step <= STEPS
                and 1 <= start <= STEPS+1, "invalid observation window")
        if start > step:
            return {a: _History().summary(1, 0) for a in ACTORS}
        # Only materialize the requested prefix. Older queries remain causal
        # after a later query thanks to an upper bound in every range lookup.
        while self._through < step:
            n = self._through + 1
            raw, camera = self.draw(n)
            for actor, row in self._table[raw, camera].items():
                self._history[actor].add(n, raw, camera, row)
            self._through = n
        return {a: history.summary(start, step) for a, history in self._history.items()}


def load(path=DEFAULT):
    return Observations(path)


def verify_reference(job, draws, segments):
    """Read the frozen formal logs only; never use image values from validation."""
    protocol = json.loads((job / "formal_R/loaded_protocol.json").read_bytes())
    require(tuple(protocol["train_raws"]) == TRAIN and
            protocol["validation_raws"] == [r for r in range(199) if r not in TRAIN],
            "raw split drift")
    require(protocol["train_views"] == 480 and protocol["validation_views"] == 117,
            "view split drift")
    digest = hashlib.sha256()
    step = 0
    for folder in segments:
        with (folder / "steps.jsonl").open("rb") as f:
            for line in f:
                step += 1
                row = json.loads(line)
                raw, camera = draws[step-1]
                require((row["step"], row["raw"], row["camera_name"]) ==
                        (step, raw, camera), f"formal camera drift at {step}")
                digest.update(f"{step},{raw},{camera},{row['time_shift']}\n".encode())
    return step, digest.hexdigest()


def build():
    """CPU-only reference export. Runtime queries need none of these libraries."""
    import cv2
    import numpy as np
    from PIL import Image
    cv2.setNumThreads(1)
    work = Path("/root/autodl-tmp/_wsjob")
    z = work / "s1_h35_20261227"
    runtime = z / "coord/D/runtime"
    config = (runtime / "config_C.json").read_bytes()
    require(sha(config) == CONFIG_SHA, "training config drift")
    cfg = json.loads(config)
    require(tuple(cfg["dynamic_actor_ids"]) == ACTOR_IDS and cfg["seed"] == 0,
            "actor set or seed drift")
    source = Path(cfg["front3_views"]).read_bytes()
    require(sha(source) == cfg["front3_views_sha256"], "view index drift")
    # Legacy metadata flags were prepared for a different experiment. The
    # current formal loaded_protocol, CameraSampler and draw logs must agree.
    rows = {(r["raw"], r["camera"]): r for r in json.loads(source)
            if r["raw"] in TRAIN}
    require(rows.keys() == set(VIEWS), "missing training metadata")
    draws = schedule()
    refs = {}
    for name, root, folder, stop in [
            ("Z", z, "coord/trials/z1/job", 25000),
            ("B2", work / "s1_vehicle_staged_20261229", "P05/job", 10000)]:
        job = root / folder
        segments = [job / "formal_R", job / "formal_SH"]
        segments += [root / f"scale_z/{s}/run" for s in range(10000, stop+1, 5000)]
        steps, digest = verify_reference(job, draws, segments)
        require(steps == stop, "incomplete reference")
        refs[name] = dict(steps=steps, sha256_with_time_shift=digest)
    dataset = hashlib.sha256()
    views = []
    kernel = np.ones((5, 5), np.uint8)
    for raw, camera in VIEWS:
        row = rows[raw, camera]
        require((row["W"], row["H"]) == (480, 320), "grid mismatch")
        digests = []
        for key in ("instance", "semantic", "valid", "depth"):
            h = sha(Path(row[key]).read_bytes())
            require(h == row["input_sha256"][key], f"changed {key} {raw} {camera}")
            digests.append(h)
        with Image.open(row["instance"]) as f:
            instance = np.array(f)
        with Image.open(row["valid"]) as f:
            valid = np.array(f) > 0
        semantic = np.load(row["semantic"], allow_pickle=False)
        with np.load(row["depth"], allow_pickle=False) as f:
            depth = f["depth"]
        require(all(x.shape == (320, 480) for x in (instance, valid, semantic, depth))
                and np.isfinite(depth).all() and depth.min() >= 0, "invalid observation")
        physical = np.where(valid & np.isin(semantic, (13, 14, 15, 16, 17, 18)),
                            instance, 0)
        # This proxy is defined on the physical grid for ALL cameras. It is
        # deliberately distinct from the historical front ID supervision.
        measured = (depth > .5) & (depth < 80.)
        labels = physical
        if camera == CAMERAS[0]:
            path = runtime / f"inputs/mask/mask_0/Annotations/0065{raw:03d}.png"
            digests.append(sha(path.read_bytes()))
            with Image.open(path) as f:
                labels = cv2.resize(np.array(f, dtype=np.float32), (480, 320),
                                    interpolation=cv2.INTER_NEAREST)
            with np.load(runtime / f"cache/camera_{raw:03d}.npz", allow_pickle=False) as f:
                require(np.array_equal(f["labels"].reshape(320, 480), labels),
                        f"historical front labels drifted at {raw}")
        dataset.update(f"{raw},{camera},{','.join(digests)}\n".encode())
        sparse = []
        for index, actor in zip(ACTOR_IDS, ACTORS):
            mask = (labels == index).astype(np.uint8)
            body = (physical == index)
            if not (mask.any() or body.any()):
                continue
            # pair_losses.erode uses padded max_pool2d(1-mask); outside
            # pixels are excluded, hence an erosion pad of one, not zero.
            core = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
            sparse.append([actor, int(mask.sum()), int(core.sum()),
                           int(body.sum()), int((body & measured).sum())])
        views.append([raw, camera, sparse])
    doc = dict(schema=1, seed=0, train=TRAIN, actors=ACTORS, cameras=CAMERAS,
               fields=FIELDS, steps=STEPS, draw_sha256=DRAW_SHA,
               draw_encoding="UTF-8 step,raw,camera LF. Native seed 0, without replacement.",
               config_sha256=CONFIG_SHA, view_index_sha256=sha(source),
               training_inputs_sha256=dataset.hexdigest(), references=refs,
               identity="Historical front, rectified sides. Radius 2 erosion, core_px >= 8.",
               proxy="Physical vehicle class intersected with valid instance. Depth is 0.5 < optical Z < 80 m within that proxy.",
               scope="Precomputed opportunities only. Runtime must measure visibility, confidence, screen gradient, updates and contribution.",
               views=views)
    return (json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    data = build()
    print("observations.json", len(data), sha(data), flush=True)
    require(sha(data) == PIN, "reconstructed manifest differs")
    if DEFAULT.exists():
        require(DEFAULT.read_bytes() == data, "refusing to overwrite another manifest")
    else:
        with DEFAULT.open("xb") as f:
            f.write(data)

