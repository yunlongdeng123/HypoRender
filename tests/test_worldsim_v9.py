"""覆盖回接、遮挡、供体冲突及来源保护的数值约束。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from motion_proj.worldsim_v9.cli import prepare, validate_inputs
from motion_proj.worldsim_v9.local_edit import (
    LocalEditConfig, compose_static_delta, correspondence, local_static,
    luminance_consensus, protect_chroma_halo, regions, source_priority,
)
from motion_proj.worldsim_v9.visibility import aligned_delta, transfer


class LocalEditTests(unittest.TestCase):
    def test_writeback_preserves_core_keep_and_vehicle_rays(self):
        native = np.full((20, 20, 3), 80, np.uint8)
        edited = native + 10
        footprint = np.zeros((20, 20), bool)
        footprint[10, 10] = True
        reg = regions(native, edited, footprint, footprint,
                      LocalEditConfig(core_margin_px=1, transition_px=3, first_road_row=30))
        after = local_static(native, edited, reg["weight"])
        np.testing.assert_array_equal(after[reg["core"]], edited[reg["core"]])
        np.testing.assert_array_equal(after[reg["keep"]], native[reg["keep"]])
        # 独立静态色差仅按当前射线 W/alpha 传递；车辆射线保留基线。
        alpha = np.ones((20, 20), np.float32) * .8
        weight = alpha * .25
        joint = np.full_like(native, 120)
        composed = compose_static_delta(joint, edited, after, weight, alpha, footprint)
        np.testing.assert_array_equal(composed[footprint], joint[footprint])
        np.testing.assert_array_equal(composed[reg["keep"]], 118)

    def test_weak_magenta_halo_survives_outside_vehicle_boxes(self):
        native = np.full((40, 40, 3), 100, np.uint8)
        native[25:28, 25:28] = [106, 100, 106]
        edited = np.full_like(native, 100)
        empty = np.zeros((40, 40), bool)
        config = LocalEditConfig(first_road_row=0, strong_edit_levels=24)
        original = regions(native, edited, empty, empty, config)
        protected = protect_chroma_halo(native, edited, original, config)
        self.assertFalse(original["core"][26, 26])
        self.assertTrue(protected["core"][26, 26])
        after = local_static(native, edited, protected["weight"])
        np.testing.assert_array_equal(after[26, 26], [100, 100, 100])

    def test_signed_visibility_transfer_and_zero_opacity(self):
        model_input = np.full((4, 4, 3), 100, np.uint8)
        edited = model_input.copy()
        edited[..., 0] -= 20
        edited[..., 2] += 10
        delta = aligned_delta(edited, model_input, (2, 2))
        alpha = np.array([[.5, 0], [.8, 1]], np.float32)
        weight = alpha * .25
        joint = np.full((2, 2, 3), .5, np.float32)
        after = transfer(joint, weight, alpha, delta)
        np.testing.assert_allclose(after[0, 0], [.5-5/255, .5, .5+2.5/255], atol=1e-7)
        np.testing.assert_array_equal(after[0, 1], joint[0, 1])
        weight[0, 1] = .1
        with self.assertRaises(ValueError):
            transfer(joint, weight, alpha, delta)

    @staticmethod
    def frame(raw, depth=10., luminance_delta=0.):
        shape = (24, 24)
        return {"raw": raw, "native": np.full((*shape, 3), 100, np.uint8),
                "geometry": {"static_depth_m": np.full(shape, depth, np.float32)},
                "luma_eligible": np.ones(shape, bool),
                "luma_delta": np.full(shape, luminance_delta, np.float32), "priority": None}

    @staticmethod
    def poses():
        return {"K_raster": np.repeat(np.eye(3)[None], 3, axis=0),
                "T_camera_from_world": np.repeat(np.eye(4)[None], 3, axis=0)}

    def test_disoccluded_depth_cannot_supply_colors(self):
        current, other = self.frame(0), self.frame(1, depth=12)
        _, valid = correspondence(current, other, self.poses())
        self.assertFalse(valid.any())
        _, valid = correspondence(current, self.frame(1), self.poses())
        self.assertTrue(valid[5, 5])

    def test_luminance_needs_agreement_and_preserves_chroma(self):
        current = self.frame(0)
        donors = [self.frame(1, luminance_delta=20), self.frame(2, luminance_delta=21)]
        offset, _ = luminance_consensus(current, donors, self.poses())
        self.assertEqual(offset[10, 10], 3)
        color = np.array([100, 112, 105], np.int16)
        result = color + offset[10, 10]
        np.testing.assert_array_equal(result - result[1], color - color[1])
        donors[1]["luma_delta"][:] = -20
        offset, _ = luminance_consensus(current, donors, self.poses())
        self.assertFalse(offset.any())
        offset, _ = luminance_consensus(current, donors[:1], self.poses())
        self.assertFalse(offset.any())
        current["priority"] = "existing_observation_backed_selection"
        offset, _ = luminance_consensus(current, donors, self.poses())
        self.assertFalse(offset.any())

    def test_source_priority_is_explicit(self):
        self.assertEqual(source_priority(119, {}), "approved_anchor")
        self.assertEqual(source_priority(4, {"baseline_contains_observed_rgb": True}),
                         "existing_observation_backed_selection")
        self.assertIsNone(source_priority(9, {"baseline_contains_observed_rgb": False}))

    def test_missing_provenance_and_output_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "inputs"
            source.mkdir()
            (source / "manifest.json").write_text(json.dumps({"frame_ids": [0], "frames": {"0": {}}}))
            np.savez(source / "poses.npz", K_raster=np.eye(3)[None], T_camera_from_world=np.eye(4)[None])
            packed = np.zeros((1, 320, 60), np.uint8)
            np.savez(source / "vehicle_regions.npz", regions_packed=packed, targets_packed=packed)
            (source / "ground.json").write_text(json.dumps({"ground_proxy": {"plane_world": [0, 1, 0, 0]}}))
            with self.assertRaisesRegex(ValueError, "baseline_contains_observed_rgb"):
                validate_inputs(source)
            with self.assertRaisesRegex(ValueError, "相互包含"):
                prepare(source, source / "output")
            self.assertFalse((source / "output").exists())


if __name__ == "__main__":
    unittest.main()
