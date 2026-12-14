"""Synthetic CPU acceptance for the incremental publisher and actual FFmpeg.

All images and receipts below are synthetic only and confined to a temporary
directory. No scene assets, SSH or GPU are accessed.
"""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import media_build as m


def put(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf8")
    return m.sha(p)


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Bad input was accepted")


class Fixture:
    def __init__(self, path):
        self.run = path / "synthetic"
        self.dest = path / "media"
        self.picks = path / "keys.json"
        put(self.picks, ["E4_100"])
        self.binding = put(self.run / "binding.json", dict(folder=str(self.run), route=m.ROUTE,
            checkpoint=m.SHA, hardware={}, frozen={"plan.json":"test"}))
        self.gate = put(self.run / "smoke_gate.json", dict(binding_sha256=self.binding,
            requirements=dict(paired_cuda_seconds=600, s1_cold_replay=True)))
        self.tiles = {}
        self.origin = {}
        for method, green in zip(("native","candidate","static","recam"), (20,60,100,140)):
            for n, cam in enumerate(m.CAMS):
                for odd in (0,1):
                    img = m.Image.new("RGB", (480,320), (n*90,green,odd*130))
                    img.paste((210,90,135), (0,20,480,25))
                    if method == "recam":
                        img = m.canvas(img)
                    file = path / f"{method}_{cam}_{odd}.png"
                    img.save(file)
                    self.tiles[method,cam,odd] = (file, m.sha(file), m.rgb_hash(img))

    def folder(self, name):
        return self.run / "stages" / name / "1/out"

    def commit(self, name, action, body):
        stage = self.run / "stages" / name
        out = self.folder(name)
        request = put(stage / "active.json", dict(attempt="1", spec=dict(
            stage=dict(name=name, action=action), binding_sha256=self.binding, gate_sha256=self.gate)))
        proof = put(out / ("pair.json" if action == "prepare" else "complete.json"), body)
        put(stage / "accepted.json", dict(output=str(out), request_sha256=request, receipt_sha256=proof))
        return proof

    def s1(self, probe):
        name = "probe" if probe else "s1_formal"
        keys = ["base", "a9_3", "both_5", "E4_048", "delete_a9", "delete_a3", "E5_042", "base_restore"]
        if not probe:
            keys = ["base", "a9_3"] + [f"pose_{i}" for i in range(12)]
            keys += [f"{case}_{i:03d}" for case in m.CASES for i in range(m.N)]
        receipts = {}
        for key in keys:
            t = int(key[3:]) if key.startswith(("E4_", "E5_")) else 0
            dest = self.folder(name) / key
            dest.mkdir(parents=True)
            files, views = {}, {}
            for cam in m.CAMS:
                hashes = {}
                for method in (("native", "candidate", "static") if probe else ("native", "candidate")):
                    file, checksum, rgb = self.tiles[method,cam,t%2]
                    p = dest / (cam + "_" + method + ".png")
                    shutil.copyfile(file, p)
                    files[p.name] = checksum
                    hashes[method] = rgb
                    if method == "candidate":
                        self.origin[key,cam] = (p, checksum)
                views[cam] = dict(hashes=hashes)
            receipts[key] = put(dest / "receipt.json", dict(key=key, checkpoint=m.SHA,
                anchor_raw=70, timestamp=t/10, plan_sha256="test", files=files, views=views))
        self.commit(name, "probe" if probe else "formal_s1", dict(mode="probe" if probe else "formal",
            checkpoint=m.SHA, anchor_raw=70, plan_sha256="test", cameras=m.CAMS, states=len(keys),
            keys=keys, receipts=receipts))

    def recam(self, case, cam):
        name = case + "_" + cam
        folder = self.folder(name) / "attempts" / "1/frames"
        folder.mkdir(parents=True)
        frames, rows = [], []
        for i in range(m.N):
            key = f"{case}_{i:03d}"
            original, signature = self.origin[key,cam]
            pic = dict(rgb_sha256="synthetic")
            shared = dict(step=i, key=key, timestamp_s=i/10)
            rows.append(dict(shared, input_path=str(original), input_sha256=signature,
                receipt_sha256=m.sha(original.parent / "receipt.json"), source=pic, condition=pic))
            file, signature, rgb = self.tiles["recam",cam,i%2]
            target = folder / (key + ".png")
            shutil.copyfile(file, target)
            frames.append(dict(shared, index=i, path=str(target), sha256=signature, rgb_sha256=rgb))
        common = dict(case=case, camera=cam, route=m.ROUTE)
        pair_sha = self.commit(name+"_pair", "prepare", dict(common, rows=rows, fps=10,
            verified_native_preprocessing=m.N))
        self.commit(name, "formal", dict(status="DYNAMIC_RECAM_WINDOW_COMPLETE", phase="formal",
            hardware={}, cold_restore_from=None, frames=frames,
            pair_path=str(self.folder(name+"_pair") / "pair.json"),
            identity=dict(common, checkpoint_sha256=m.SHA, steps=50, seed=0, offset_m=0,
                          anchor_raw=70, pair_sha256=pair_sha)))

    def render(self, expected):
        status = m.publish(self.run, self.dest, self.picks)
        manifest = m.read(self.dest / "manifest.json", status["sha256"])
        m.check(manifest["recam_windows"] == expected, "Wrong coverage")
        for item in manifest["files"]:
            m.check(m.sha(self.dest / item["path"]) == item["sha256"], "File checksum")
        print(json.dumps(dict(synthetic=True, windows=expected, count=status["files"], reused=status["reused"])),
              flush=True)
        return manifest


def main():
    with TemporaryDirectory(dir=m.HERE) as tmp:
        scene = Fixture(Path(tmp))
        scene.s1(True)
        first = scene.render(0)
        m.check(not first["videos"] and len(first["stills"]) == 8, "Probe scope")
        scene.s1(False)
        scene.recam("E4", "front")
        part = scene.render(1)
        m.check(set(part["videos"]["E4"]["recam"]) == {"front"} and "recam" not in part["videos"]["E5"]
                and "E4_100" in part["stills"], "Pending cameras leaked into media")
        for case in m.CASES:
            for cam in m.CAMS:
                if (case,cam) != ("E4","front"):
                    scene.recam(case,cam)
        final = scene.render(6)
        for case in m.CASES:
            for mode in m.METHODS:
                tracks = final["videos"][case][mode]
                m.check(set(tracks) == {*m.CAMS,"triple"}, "Incomplete camera set")
                for cam, item in tracks.items():
                    m.check(item["frames"] == 121 and item["fps"] == 10 and item["height"] == 480
                            and item["width"] == (2496 if cam == "triple" else 832), "Bad video shape")
        again = m.publish(scene.run, scene.dest, scene.picks)
        m.check(again["reused"] == again["files"] and m.read(scene.dest/"manifest.json") == final,
                "Nondeterministic republication")
        png = final["stills"]["E4_100"]["recam"]["front"]
        with m.Image.open(scene.dest / png["path"]) as image:
            m.check(m.rgb_hash(image) == scene.tiles["recam","front",0][2], "ReCam PNG changed")
        put(scene.picks, ["E4_999"])
        rejected(lambda: m.publish(scene.run, scene.dest, scene.picks))
        scene.origin["E5_120","front"][0].write_bytes(b"damaged")
        rejected(lambda: m.Source(scene.run))
        print("SYNTHETIC_MEDIA_OK videos=24 independently_decoded_frames=2904 negative_tests=2")


if __name__ == "__main__":
    main()
