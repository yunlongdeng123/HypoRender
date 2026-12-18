"""CPU checks. Run python -B -m unittest evaluation.test_eval from the job."""
import json
import unittest
from io import BytesIO
from unittest.mock import patch
import numpy as np
from PIL import Image
from . import baseline
from .ped31_eval import CAMERAS, STAGES, evaluate_frame, summarize
from .baseline import _person, _vehicle


def example(raw=51, camera="CAM_FRONT", offset=0, jitter=0):
    shape = (24, 48)
    mask = np.zeros(shape, bool)
    if camera == "CAM_FRONT":
        mask[4:14, 8+offset:12+offset] = True
    bg = np.full((*shape, 3), 64, np.uint8)
    old = bg.copy()
    ref = bg.copy()
    ref[mask] = 192
    a = np.zeros(shape, bool)
    a[10:22, 34:44] = True

    def pkg(m):
        rgb = bg.copy()
        rgb[m] = 192
        feat = np.zeros((9, *shape), np.float32)
        feat[4] = (~a & ~m)
        feat[5] = a
        feat[8] = m
        return dict(render=rgb.transpose(2, 0, 1).astype(np.float32)/255,
                    alpha=np.ones((1, *shape), np.float32), feature=feat)

    pred = np.roll(mask, jitter, axis=1)
    return dict(raw=raw, camera=camera, train=raw % 5 != 4, reference=ref, mask=mask,
                before=old, keep=pkg(pred), deleted=pkg(np.zeros_like(mask)),
                restored=pkg(pred), tags=[0, 10, 4, 11, 1031], cars={"a9": a, "a27": a},
                background=bg, background_valid=mask.copy())


class TestEvaluation(unittest.TestCase):
    def test_loader(self):
        # Simulate the three-camera strip, independent camera reference and
        # split-specific sparse support without reading a training package.
        raw = 39
        strip = np.zeros((320, 1440, 3), np.uint8)
        strip[:, :480], strip[:, 480:960], strip[:, 960:] = 3, 7, 19
        buf = BytesIO()
        Image.fromarray(strip[:, :480]).save(buf, format="PNG")
        views = {(raw, c): dict(image="ref", input_sha256={"image":"unused"}) for c in CAMERAS}
        names = [c[4:].lower() for c in CAMERAS]
        info = {k: dict(status="outside_fov") for k in names}
        info["front"] = dict(status="evaluated", xyxy=[3, 4, 20, 30], accepted=1)
        obs = dict(frames={raw: dict(split="val", views=info)}, camera_order=names)
        points = dict(sup_raw=np.array([raw]), sup_camera=np.array([1]),
                      sup_x=np.array([15]), sup_y=np.array([8]), sup_weight=np.array([.75]))
        with patch.object(baseline, "_index", return_value=(views,{raw:{}},obs)), \
             patch.object(baseline, "_points", return_value=points) as pts, \
             patch.object(baseline, "_read", return_value=buf.getvalue()), \
             patch.object(baseline, "_strip", return_value=strip):
            for c, value in zip(CAMERAS, (3, 7, 19)):
                r = baseline.get(raw, c)
                pts.assert_called_with("val")
                self.assertTrue((r["before"] == value).all())
                self.assertTrue((r["reference"] == 3).all())
                self.assertEqual(r["support"][8, 15], .75 if c == "CAM_FRONT" else 0.)
                self.assertEqual(bool(r["mask"].any()), c == "CAM_FRONT")
            self.assertIsNone(baseline.get(raw, include_old=False)["before"])
            points["sup_camera"][0] = 2
            with self.assertRaises(ValueError):
                baseline.get(raw)

    def test_four(self):
        result = summarize([evaluate_frame(**example(i, c))
                            for i in STAGES["four"] for c in CAMERAS])
        self.assertTrue(result["engineering_ok"])
        self.assertEqual(result["decision"], "review")
        self.assertEqual(result["splits"]["heldout"]["frames"], 0)
        self.assertEqual(result["splits"]["train"]["negative"], 8)
        self.assertEqual(result["temporal"]["train"]["pairs"], 0)
        r = result["rows"][1]
        self.assertEqual(r["owner"]["centroid_error_xy"], [0, 0])
        self.assertAlmostEqual(r["person"]["delta_mae"], -128, places=4)
        self.assertAlmostEqual(r["delete"]["background"]["delta_mae"], -128, places=4)
        self.assertEqual(r["vehicles"]["a9"]["visible_mean"], 1)
        self.assertIsNone(r["vehicles"]["a27"]["visible_mean"])
        json.dumps(result, allow_nan=False)

    def test_sequence(self):
        rows = [evaluate_frame(**example(i, c, i-48, int(i == 51)))
                for i in STAGES["sequence"] for c in CAMERAS]
        r = summarize(reversed(rows), stage="clip")
        self.assertEqual(r["splits"]["heldout"]["frames"], 12)
        self.assertEqual(r["splits"]["train"]["frames"], 39)
        self.assertEqual(r["temporal"]["mixed"]["pairs"], 21)
        self.assertEqual(r["temporal"]["heldout"]["pairs"], 0)
        self.assertEqual(r["temporal"]["train"]["pairs"], 27)
        self.assertEqual(r["temporal"]["train"]["residual_motion_px"]["max"], 1)
        self.assertEqual(r["temporal"]["mixed"]["residual_motion_px"]["max"], 0)
        self.assertFalse(summarize(rows[:-1], "sequence")["engineering_ok"])
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1], "sequence")
        with self.assertRaises(ValueError):
            summarize(rows, "four")

    def test_delete_failure_and_ghost(self):
        a = example()
        a["deleted"]["render"] = a["keep"]["render"]
        r = evaluate_frame(**a)
        self.assertIn("no_rgb_response_in_roi", r["review"])
        self.assertEqual(r["delete"]["retained_reference_fraction"], 1)
        self.assertIn("no_improvement_against_clean_background", r["review"])
        a["deleted"] = a["keep"]
        self.assertIn("owner_after_deletion", evaluate_frame(**a)["failures"])
        a = example()
        a["restored"]["feature"][4, 0, 0] = 0
        a["restored"]["feature"][5, 0, 0] = 1
        self.assertIn("restore_mismatch", evaluate_frame(**a)["failures"])
        a = example()
        a["deleted"]["feature"] = a["deleted"]["feature"][:-1]
        self.assertTrue(evaluate_frame(**a)["delete"]["channel_omitted"])
        a["deleted"]["alpha"][0, 1, 1] = .5
        self.assertIn("owner_closure_or_bounds", evaluate_frame(**a)["failures"])

    def test_negative_unknown_and_sparse(self):
        a = example()
        a["support"] = a["mask"].astype(np.float32)*.7
        self.assertEqual(evaluate_frame(**a)["owner"]["lidar"]["weighted_visibility"], 1)
        a["keep"] = a["restored"] = a["deleted"]
        self.assertIn("no_owner_on_high_confidence_support", evaluate_frame(**a)["failures"])
        a["support"][1, 1] = 1
        with self.assertRaises(ValueError):
            evaluate_frame(**a)
        a = example()
        a["mask"][:] = False
        self.assertIn("owner_in_negative_view", evaluate_frame(**a)["failures"])
        a.update(mask=None, before=None)
        r = evaluate_frame(**a)
        self.assertIsNone(r["person"]["mae"])
        self.assertIsNone(r["image"]["delta_mae"])
        self.assertEqual(r["region"], "unknown")
        a = example()
        a.update(background=None, background_valid=None)
        self.assertIn("incomplete_clean_background", evaluate_frame(**a)["review"])

    def test_regression_and_precision(self):
        a = example()
        a["keep"]["render"][:, a["cars"]["a9"]] = 0
        a["restored"]["render"][:, a["cars"]["a9"]] = 0
        r = evaluate_frame(**a)
        self.assertIn("a9_region_regression", r["review"])
        self.assertIn("a27_region_regression", r["review"])
        a = example(camera="CAM_FRONT_LEFT")
        a["keep"]["feature"][-1] += 1.e-7
        r = evaluate_frame(**a)
        self.assertEqual(r["owner"]["mass_px"], 0)
        self.assertEqual(r["failures"], [])

    def test_input_integrity(self):
        for bad in (dict(train=False), dict(raw=199), dict(camera="rear"),
                    dict(tags=[0, 10, 4, 4, 1031]), dict(tags=[0, 10, 11, 4]),
                    dict(mask=np.zeros((1, 1))), dict(reference=np.full((24, 48, 3), np.nan))):
            with self.assertRaises(ValueError):
                evaluate_frame(**{**example(), **bad})
        self.assertFalse(_person(dict(status="no_track")).any())
        self.assertIsNone(_person(dict(status="no_in_box_returns")))
        v = dict(T_source_world_from_camera=np.eye(4), K=[[10,0,50],[0,10,50],[0,0,1]])
        obj = dict(dimensions=[2, 2, 2], yaw=0., xyz=[0, 0, 10])
        self.assertEqual(int(_vehicle(obj, v).sum()), 16)
        self.assertIsNone(_vehicle(dict(obj, xyz=[0,0,1]), v))


if __name__ == "__main__":
    unittest.main()
