"""CPU-only physical-time camera/actor replay. Linux, one camera per worker."""
import hashlib
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cpu_backend
from scene import CAMS, NAMES, S, SHA, read, save, sha

CHECKS = HERE / "checks"
STILLS = HERE / "media"
REPLAY = HERE / "sequence"
REF = S / "extension40/media/step_035000"


def cases():
    result = {}
    for name in ("profiles", "causal"):
        plan = read(CHECKS / (name + ".json"))
        assert plan["checkpoint_sha256"] == SHA
        for key, case in plan["branches"].items():
            assert key not in result and [r["raw"] for r in case["rows"]] == list(range(199))
            result[key] = case["rows"]
    return result


class Timed:
    def __init__(self, k):
        self.k = k
        proof = read(CHECKS / "poses.json")
        assert proof["checkpoint"] == SHA and proof["verified"]
        assert sha(HERE.parent / "cpu_backend.py") == proof["backend"]
        assert sha(HERE.parent / "libsplat_metric.so") == proof["rasterizer"]
        path = HERE / "pose_cache" / ("timed_%d.npz" % k)
        assert sha(path) == proof["pose_files"][k]["sha256"]
        with np.load(path, allow_pickle=False) as z:
            self.data = d = dict(z)
        self.b = b = cpu_backend.Backend(k)
        f = b.frame
        # Each isolated process uses one backend. Add the few absent actors to
        # its buffers in canonical axes and gate their visibility per exposure.
        _, _, state = b._shadows._constants(k)
        missing = ~state["available"].astype(bool)
        assert np.array_equal(state["actors"], d["tags"])
        assert np.allclose(d["K"], f.K, rtol=0, atol=5.e-5)
        assert np.max(abs(d["camera"][70] - b.T)) < .001
        if missing.any():
            f.raw = np.concatenate((f.raw, d["extra"]))
            f.shadow = np.concatenate((f.shadow, np.ones(len(d["extra"]), "f")))
            # Avoid a second 500 MiB anonymous allocation in the 2 GiB cgroup.
            import tempfile
            self.temp = tempfile.TemporaryFile(dir=HERE / "pose_cache")
            co = np.memmap(self.temp, dtype="f", mode="w+", shape=(len(f.raw),16,3))
            co[:len(f.co)] = f.co
            co[len(f.co):] = d["co"]
            f.co = co
            f.tags = np.array([0, *d["tags"]], dtype=np.int32)
            f.dir[d["tags"][missing]] = f.O
            b.tags.update(map(int, d["tags"][missing]))
            state["centers"][missing] = 0.
            state["actor_rot"][missing] = np.eye(3)
            state["available"][missing] = True
        self.start = np.eye(4)
        self.start[:3,:3] = f.O.T
        self.start[:3,3] = f.origin[:3,3]
        self.p0 = state["centers"].astype(float)
        self.r0 = state["actor_rot"].astype(float)
        self.inverse = np.linalg.inv(b.T)
        f.threads = 1

    def render(self, i, row):
        assert i == row["raw"]
        d = self.data
        e = np.array(row["ego_delta_map_m"])
        a = np.array(row["a9_delta_map_m"])
        assert e[2] == a[2] == 0 and np.isfinite([e, a]).all()
        # S1 uses a single normalisation transform. In this worker it is
        # expressed in the metric frame of raw070. Only deltas cross frames.
        D = np.eye(4) if i == 70 else d["camera"][i] @ self.inverse
        D[:3,3] += e
        motion, removed = {}, set()
        for j, tag in enumerate(d["tags"]):
            if not d["active"][i,j]:
                removed.add(int(tag))
                continue
            M = np.eye(4)
            if i != 70:
                rel = d["rotation"][i,j] @ self.r0[j].T
                M[:3,:3] = rel
                M[:3,3] = d["position"][i,j] - rel @ self.p0[j]
                M = self.start @ M @ np.linalg.inv(self.start)
            if tag == NAMES["a9"]:
                M[:3,3] += a
            if not np.array_equal(M, np.eye(4)):
                motion[int(tag)] = M
        out = self.b.render(D, motion, removed)
        assert not np.isin(out["owner"], list(removed)).any()
        return out["rgb"], out["owner"]


def gold(i, k):
    with Image.open(REF / ("raw%03d.png" % i)) as im:
        return np.asarray(im.convert("RGB"))[:, k*480:k*480+480]


def delta(rgb, ref):
    diff = abs(rgb.astype("i") - ref)
    return dict(mae=float(diff.mean()), p999=float(np.percentile(diff, 99.9)), maximum=int(diff.max()))


def encode(rgb, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    Image.fromarray(rgb).save(tmp, format="PNG", compress_level=2)
    with Image.open(tmp) as im:
        assert np.array_equal(rgb, np.asarray(im))
    if path.exists():
        assert sha(path) == sha(tmp)
        tmp.unlink()
    else:
        tmp.replace(path)
    return sha(path)


def stills(k, backend, plans):
    images = []
    raw = 70
    for case, rows in plans.items():
        rgb, tags = backend.render(raw, rows[raw])
        if case == "log":
            original = rgb
            cal = delta(rgb, gold(raw, k))
            assert cal["mae"] < .01 and cal["p999"] <= 1, cal
        file = case + "_" + CAMS[k] + ".png"
        images.append(dict(case=case, camera=CAMS[k], file=file, sha256=encode(rgb, STILLS / file),
                           a9_pixels=int((tags == NAMES["a9"]).sum()),
                           changed=int((rgb != original).any(axis=2).sum())))
    assert np.array_equal(original, backend.render(raw, plans["log"][raw])[0])
    save(CHECKS / ("cpu_%d.json" % k), dict(images=images, calibration=cal, restored=True,
         plans={n:sha(CHECKS / (n+".json")) for n in ("profiles","causal")}, source=sha(__file__)))
    print("stills", CAMS[k], cal, flush=True)


def collect():
    parts = [read(CHECKS / ("cpu_%d.json" % k)) for k in range(3)]
    images = [r for part in parts for r in part["images"]]
    assert all(sha(STILLS / r["file"]) == r["sha256"] for r in images)
    assert all(p["restored"] and p["plans"] == parts[0]["plans"] and p["source"] == sha(__file__) for p in parts)
    assert len({(r["case"],r["camera"]) for r in images}) == 3*len(cases())
    save(CHECKS / "cpu.json", dict(raw=70, verified=True, checkpoint=SHA, images=images, restored=True,
         plans=parts[0]["plans"], source=sha(__file__), calibration=[p["calibration"] for p in parts]))


def sequence(b, plans, names, indices, probe):
    root = HERE / "probe" if probe else REPLAY
    folder = root / ("_".join(names))
    pins = dict(cases=names, source=sha(__file__), poses=sha(CHECKS/"poses.json"),
                profiles=sha(CHECKS/"profiles.json"), causal=sha(CHECKS/"causal.json"))
    if (folder / "binding.json").is_file():
        assert read(folder / "binding.json") == pins
    else:
        save(folder / "binding.json", pins)
    origin = HERE.parent / "single/r2/native/a9_speed/front"
    record = read(origin / "complete.json")
    assert not record["probe"] and record["checkpoint"] == SHA
    assert record["pins"]["speed.json"] == sha(HERE.parent / "single/speed.json")
    manifest = read(REF / "manifest.json")
    assert not manifest["engineering"] and manifest["sha256"] == SHA
    rows = []
    for i in indices:
        key = "raw%03d" % i
        entry = folder / (key + ".json")
        if entry.exists():
            row = read(entry)
            assert row["raw"] == i and all(sha(root / n / (key+".png")) == v["sha256"] for n,v in row["outputs"].items())
            rows.append(row)
            continue
        original = gold(i, 1)
        assert manifest["frames"][i]["sha256"] == sha(REF / (key+".png"))
        archive = record["rows"][i]
        assert archive["raw"] == i and archive["gold_error"] == 0
        def saved(name):
            files = []
            for suffix in ("", "_owner"):
                file = "owner.png" if name == "native" and suffix else name + suffix + ".png"
                path = origin / key / file
                assert archive["files"][file] == sha(path)
                with Image.open(path) as im:
                    files.append(np.array(im))
            return files
        base, tags = b.render(i, plans["log"][i]) if probe else saved("base")
        if not probe:
            assert np.array_equal(base, original)
        cal = delta(base, original)
        if probe or i % 10 == 0:
            print(key, "replay", cal, "rss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
        assert cal["mae"] < .12 and cal["p999"] <= 6, (i, cal)
        outputs = {}
        for n in names:
            r = plans[n][i]
            same = not any(r["ego_delta_map_m"] + r["a9_delta_map_m"])
            source = "cpu"
            if same:
                rgb, owners = base, tags
                if not probe:
                    source = "archived_gpu"
            elif not probe and n == "replay_brake":
                assert archive["edit"] == dict(actor="a9",move=r["a9_delta_map_m"]) and not any(r["ego_delta_map_m"])
                rgb, owners = saved("native")
                source = "archived_gpu"
            else:
                rgb, owners = b.render(i,r)
            outputs[n] = dict(source=source, sha256=encode(rgb, root/n/(key+".png")), identical_control=same,
                              a9_pixels=int((owners == NAMES["a9"]).sum()),
                              changed=int((rgb != base).any(axis=2).sum()))
        row = dict(raw=i, calibration=cal, outputs=outputs,
                   calibration_source="cpu_vs_gold" if probe else "archived_gpu_vs_gold")
        save(entry, row)
        rows.append(row)
    save(folder / "complete.json", dict(binding=pins, rows=rows, checkpoint=SHA, probe=probe))


if __name__ == "__main__":
    assert __debug__
    action = sys.argv[1]
    if action == "collect":
        collect()
    else:
        plans = cases()
        k = int(sys.argv[2]) if action == "stills" else 1
        backend = Timed(k)
        if action == "stills":
            stills(k, backend, plans)
        else:
            assert action in ("probe", "sequence")
            ids = [70,0,10,36,62,80,99,103,108,119,150,198] if action == "probe" else range(199)
            sequence(backend, plans, sys.argv[2:], ids, action == "probe")
