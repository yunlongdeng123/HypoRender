"""Sparse C plumbing with synthetic rasters and call records. Never launches Qwen."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import a3_reference as ref
from a3_reference import adapter, c, q, read, save, sha

# Import by path because the legacy S1 scene directory also contains capture.py.
spec = importlib.util.spec_from_file_location("progressive_capture", Path(__file__).with_name("capture.py"))
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class FakeScene:
    def __init__(self):
        self.views = {(r["raw"], r["camera"]): r for r in adapter.source_views()}
        _, self.origins, _ = adapter.rig._bind(adapter.rig._read(adapter.CHECKS))

    def render(self, raw, cam, *, layers=False, delete=None, **kwargs):
        row = self.views[raw, adapter.g.CAMS[cam]]
        pose = np.asarray(row["T_source_world_from_camera"], float).copy()
        pose[:3, 3] += self.origins[raw]
        k = np.asarray(row["K"], float).copy()
        k[:2, 2] -= .5
        image = np.full((320, 480, 3), raw + 10*cam, np.uint8)
        owner = np.zeros(image.shape[:2], np.uint8)
        owner[0, 0] = 10
        if not delete and raw != 60:
            owner[12:16, 5:11] = 4
            image[12:16, 5:11] = 0
        a = np.ones(owner.shape, np.float32)
        data = dict(rgb=image, owner=owner, shadow=np.array([bool(delete)]), alpha=a, depth=a,
                    checkpoint=q.SHA, gold_max_error=None if delete else 0,
                    timestamp=row["model_timestamp"], T_map_camera=pose, K=k)
        if layers:
            w = a * .75
            w[0, 0], w[0, 1] = 0, .375
            rgb = image.astype(np.float32)/255
            static = (w / .75)[..., None] * rgb
            data.update(static_rgb=rgb.copy(), rgb_linear=rgb, environment=np.zeros_like(rgb),
                        other=rgb-static, static_contribution=static, static_visible=w,
                        static_alpha=a*.75, closure_error=0.)
        return data


def fake_launch(out, count, rehash):
    manifest = read(out / "manifest.json")
    for job in manifest["jobs"]:
        target = out / job["output"]
        if target.exists():
            continue
        if count == 0:
            break
        count -= 1
        call = {k: manifest[k] for k in c.OPTIONS}
        call.update(job=job, history_candidates=[], prompt=job["prompt"],
                    actual_image_metadata=[dict(size=[1536,1024], mode="RGB"), {}],
                    ordered_images=[dict(role="current_geometry", path=job["primary"]),
                                    dict(role="fixed_appearance", path=manifest["references"]["static"])])
        rec = dict(status="prediction_complete", job=job, effective_call=call,
                   num_steps=40, timesteps=list(range(40)), seconds=1., peak_reserved_gib=0.,
                   raw_prediction_before_postprocessing=True, runtime=dict(versions={}),
                   condition_vae=[dict(shape=[1,4])]*2)
        q.png(target, q.rgb(out / job["primary"]) + np.uint8(20))
        save(target.with_suffix(".json"), rec)


class ProbeTest(unittest.TestCase):
    def setUp(self):
        drive = Path("D:/worldsim_artifacts")
        temp = tempfile.TemporaryDirectory(dir=drive if drive.is_dir() else None)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / "probe"
        self.camera = self.root / "native/delete_a3/front_right"
        self.source = self.root / "fixed.png"
        q.png(self.source, np.zeros((4, 4, 3), np.uint8))
        prior = dict(seed=42, num_inference_steps=40, sampling={}, model_recipe=dict(runtime={}),
                     jobs=[dict(group="C", layer="static", raw=i, bypass=None, prompt="test")
                           for i in ref.RAWS])
        self.prior = prior
        for obj, name, value in ((q, "FIXED", sha(self.source)),
                                 (q, "recipe", lambda: (deepcopy(prior), None, self.source)),
                                 (ref, "_launch", fake_launch)):
            replacement = patch.object(obj, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.scene = FakeScene()
        save(self.root / "binding.json", dict(case=ref.CASE, probe=True))
        op = dict(ego_delta=[0.]*3, a9_delta=[0.]*3, delete="a3")
        self.rows = [capture.frame(self.scene, ref.CASE, i, 2, op, self.camera / c.key(i))
                     for i in ref.RAWS]
        self.pin_run()

    def pin_run(self):
        pin = sha(self.root / "binding.json")
        b = dict(case=ref.CASE, camera=self.camera.name, probe=True, checkpoint=q.SHA, pins=pin)
        save(self.camera / "binding.json", b)
        save(self.camera / "complete.json", dict(b, training=0, rows=self.rows))
        save(self.root / "complete.json", dict(case=ref.CASE, checkpoint=q.SHA, verified=True,
             probe=True, training=0, binding=pin, receipts={self.camera.name: sha(self.camera / "complete.json")}))

    def test_sparse_resume_and_cold_replay(self):
        self.assertEqual(ref.prepare(self.camera, self.out, [60, 70, 90])["eligible"], 2)
        m = read(self.out / "manifest.json")
        self.assertEqual([j["new_source_binding"]["camera"] for j in m["jobs"]], ["front_right"]*2)
        self.assertFalse(ref.infer(self.out, 1)["complete"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            ref.finish(self.out, True)
        self.assertEqual(ref.replay(self.out)["calls"], 1)
        self.assertEqual(ref.infer(self.out)["new_calls"], 1)
        self.assertEqual(ref.infer(self.out)["new_calls"], 0)
        result = ref.finish(self.out, True)
        self.assertEqual(result, ref.finish(self.out))
        self.assertEqual(result["calls"], 2)
        self.assertEqual(result["rows"][0]["route"], "native_no_dominant_a3")
        self.assertEqual(q.rgb(self.out / "frames/raw070.png")[0, :3, 0].tolist(), [90,100,110])
        path = self.out / "predictions/raw070/static.json"
        receipt = read(path)
        receipt["effective_call"]["ordered_images"].reverse()
        save(path, receipt)
        with self.assertRaisesRegex(ValueError, "prediction"):
            ref.finish(self.out)

    def test_wrong_exposure_and_edit(self):
        row = self.rows[1]
        for change, value in (("K", np.eye(3).tolist()), ("edit", dict(actor="a7", remove=True)),
                              ("camera", self.scene.render(70, 1)["T_map_camera"].tolist())):
            original = row[change]
            row[change] = value
            save(self.camera / "raw070/receipt.json", row)
            self.pin_run()
            with self.assertRaisesRegex(ValueError, "Foreign exposure"):
                ref.prepare(self.camera, self.root / change, [70])
            row[change] = original

    def test_reject_changed_contribution_and_bypass(self):
        self.prior["jobs"][1]["bypass"] = True
        with self.assertRaisesRegex(ValueError, "original"):
            ref.templates()
        self.prior["jobs"][1]["bypass"] = None
        path = self.camera / "raw070/layers.npz"
        with np.load(path, allow_pickle=False) as z:
            layers = dict(z)
        layers["other"][0, 0, 1] += .02
        np.savez_compressed(path, **layers)
        self.rows[1]["files"]["layers.npz"] = sha(path)
        save(path.parent / "receipt.json", self.rows[1])
        self.pin_run()
        with self.assertRaisesRegex(ValueError, "visible contributions"):
            ref.prepare(self.camera, self.out, [70])


if __name__ == "__main__":
    unittest.main()
