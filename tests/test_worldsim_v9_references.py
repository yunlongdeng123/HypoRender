"""条件控制、因果历史和原生合成绑定的数值 / 数据流检查。"""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from motion_proj.worldsim_v9.reference_probe import (
    PROMPTS, STATE, VERSIONS, conditions, history_geometry, load_conditions,
    prediction, record_composite, select_history, write,
)
from motion_proj.worldsim_v9.reference_evaluation import ycbcr


class ReferenceProbeTests(unittest.TestCase):
    def test_color_metric_separates_neutral_exposure_from_chroma_change(self):
        road = np.array([[[50., 60., 70.], [80., 80., 80.]]], dtype="f4")
        neutral = ycbcr(road + 3) - ycbcr(road)
        np.testing.assert_allclose(neutral[..., 0], 3, atol=1e-5)
        np.testing.assert_allclose(neutral[..., 1:], 0, atol=1e-5)
        tint = road.copy()
        tint[..., 2] += 12
        self.assertGreater(float(np.abs(ycbcr(tint)[..., 1:]-ycbcr(road)[..., 1:]).mean()), 1)

    def job(self, group="D", raw=113, layer="a20"):
        return {"group": group, "raw": raw, "layer": layer, "window": "removal",
                "state": STATE[layer], "versions": VERSIONS.copy(), "prompt": PROMPTS[layer],
                "primary": f"assets/{raw:03d}/{layer}_model.png", "output": prediction(group, layer, raw), "bypass": None}

    def test_history_rejects_future_other_edit_versions_and_non_predictions(self):
        job = self.job()
        good = {**self.job(raw=112), "completed": True, "is_prediction": True,
                "geometry": {"eligible": True, "score": .9}}
        self.assertEqual(select_history(job, [good]), good)
        changes = [{"raw": 114}, {"raw": 113}, {"raw": 110}, {"group": "C"}, {"window": "opening"},
                   {"layer": "static"}, {"state": "keep_A9"}, {"versions": {"appearance": "old"}},
                   {"completed": False}, {"is_prediction": False}, {"geometry": {"eligible": False}}]
        for change in changes:
            with self.subTest(change=change):
                self.assertIsNone(select_history(job, [{**good, **change}]))

    def test_fixed_prompt_and_actual_image_order_preserve_rgba(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path, color in (("assets/113/a20_model.png", (10, 0, 0, 30)),
                                ("assets/references/identity.png", (0, 20, 0, 40))):
                file = root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGBA", (32, 32), color).save(file)
            manifest = {"references": {"a20": "assets/references/identity.png"}, "seed": 42,
                        "num_inference_steps": 40, "sampling": {"use_kv_cache": True},
                        "model_recipe": {"model": "frozen"}, "windows": {"removal": [112, 113]},
                        "history": {"maximum_frame_gap": 2, "a20_min_bbox_iou": .5, "a20_max_center_shift_px": 32}}
            calls = [conditions(root, manifest, self.job(group=group)) for group in "BCD"]
            self.assertEqual(len({call["prompt"] for call in calls}), 1)
            self.assertEqual([len(call["ordered_images"]) for call in calls], [1, 2, 2])
            self.assertTrue(calls[-1]["history_fallback_to_C"])
            for raw in (112, 113):
                file = root / f"assets/{raw:03d}/native_a20_rgba.png"
                file.parent.mkdir(parents=True, exist_ok=True)
                actor = Image.new("RGBA", (480, 320))
                actor.paste((1, 2, 3, 255), (200, 170, 240, 210))
                actor.save(file)
            donor = root / prediction("D", "a20", 112)
            donor.parent.mkdir(parents=True)
            Image.new("RGBA", (32, 32), (0, 0, 30, 50)).save(donor)
            write(donor.with_suffix(".json"), {"job": self.job(raw=112), "status": "prediction_complete",
                                             "raw_prediction_before_postprocessing": True})
            with_history = conditions(root, manifest, self.job())
            self.assertEqual([item["role"] for item in with_history["ordered_images"]],
                             ["current_geometry", "fixed_appearance", "causal_history"])
            self.assertEqual(load_conditions(root, with_history)[2].getpixel((0, 0)), (0, 0, 30, 50))
            images = load_conditions(root, calls[1])
            self.assertEqual([image.getpixel((0, 0)) for image in images], [(10, 0, 0, 30), (0, 20, 0, 40)])
            Image.new("RGB", (32, 32)).save(root / "assets/references/identity.png")
            with self.assertRaisesRegex(ValueError, "alpha"):
                load_conditions(root, calls[1])

    def test_static_history_rejects_disoccluded_road(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for raw, depth in ((0, 10), (1, 10)):
                dest = root / f"assets/{raw:03d}"
                dest.mkdir(parents=True)
                Image.new("RGB", (480, 320)).save(dest / "native_static.png")
                np.savez(dest / "geometry.npz", static_depth_m=np.full((320, 480), depth, dtype="f4"),
                         static_alpha=np.ones((320, 480), dtype="f4"))
            np.savez(root / "assets/poses.npz", K_raster=np.repeat(np.eye(3)[None], 2, axis=0),
                     T_camera_from_world=np.repeat(np.eye(4)[None], 2, axis=0))
            np.savez(root / "assets/vehicle_regions.npz", regions_packed=np.zeros((2, 320, 60), dtype="u1"))
            settings = {"static_min_pixels": 1000, "static_min_coverage": .6}
            self.assertTrue(history_geometry(root, 1, 0, "static", settings)["eligible"])
            np.savez(root / "assets/000/geometry.npz", static_depth_m=np.full((320, 480), 6, dtype="f4"),
                     static_alpha=np.ones((320, 480), dtype="f4"))
            rejected = history_geometry(root, 1, 0, "static", settings)
            self.assertFalse(rejected["eligible"])
            self.assertEqual(rejected["valid_pixels"], 0)

    def test_native_composites_must_bind_completed_predictions(self):
        with tempfile.TemporaryDirectory() as run_folder, tempfile.TemporaryDirectory() as exports:
            root, source = Path(run_folder), Path(exports)
            write(root / "manifest.json", {"windows": {"removal": [112]}})
            frame = source / "112"
            frame.mkdir()
            expected = {layer: prediction("B", layer, 112) for layer in ("static", "a20")}
            receipt = {"native_float_compositor": True, "raw": 112, "predictions": expected,
                       "contains_observed_rgb": False}
            write(frame / "provenance.json", receipt)
            for name in ("joint.png", "delete_a9.png", "static.png", "a20.png"):
                Image.new("RGBA" if name == "a20.png" else "RGB", (480, 320)).save(frame / name)
            for name in expected.values():
                write((root / name).with_suffix(".json"), {"status": "prediction_complete"})
                Image.new("RGBA", (480, 320)).save(root / name)
            bad = copy.deepcopy(receipt)
            bad["predictions"]["a20"] = prediction("C", "a20", 112)
            write(frame / "provenance.json", bad)
            with self.assertRaisesRegex(ValueError, "绑定不匹配"):
                record_composite(root, "B", source)
            write(frame / "provenance.json", receipt)
            record_composite(root, "B", source)
            self.assertTrue((root / "groups/B/04_composite/112/a20.png").is_file())
            with self.assertRaisesRegex(ValueError, "保留"):
                record_composite(root, "B", source)


if __name__ == "__main__":
    unittest.main()
