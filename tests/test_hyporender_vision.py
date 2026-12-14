"""Check the visual-policy boundary and control law without loading a model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from motion_proj.hyporender import vision


class VisualFollowerTest(unittest.TestCase):
    def setUp(self):
        self.images = {k: np.full((320, 480, 3), i, dtype=np.uint8)
                       for i, k in enumerate(("front_left", "front", "front_right"))}
        self.outputs = [[], [], []]
        self.seen = []

        def detect(image):
            index = int(image[0, 0, 0])
            self.seen.append(index)
            return self.outputs[index]

        with patch.object(vision, "_load_detector", return_value=detect):
            self.policy = vision.VisualFollower(Path("unused"))

    def test_triplet_and_no_privileged_inputs(self):
        for name in ("owner", "world_state", "depth", "actors", "future"):
            with self.assertRaises(ValueError):
                self.policy.act(dict(self.images, **{name: 1}), 1.)
        with self.assertRaises(ValueError):
            self.policy.act({"front": self.images["front"]}, 1.)
        for invalid in (np.zeros((320, 480, 3)), np.zeros((480, 832, 3), np.uint8)):
            with self.assertRaises(ValueError):
                self.policy.act(dict(self.images, front_right=invalid), 1.)
        for speed in (True, -1., float("nan"), float("inf"), [1.]):
            with self.assertRaises(ValueError):
                self.policy.act(self.images, speed)
        self.assertEqual(self.seen, [])

    def test_detection_filter_and_views(self):
        side = (3, .99, [100., 150., 380., 300.])
        self.outputs[:] = [[side], [(1, .95, side[2]), (3, .29, side[2]),
                                    (8, .8, [320., 130., 460., 310.]),
                                    (3, .9, [190., 95., 265., 127.])], [side]]
        result = self.policy.act(self.images, 0.)
        self.assertEqual(self.seen, [0, 1, 2])
        self.assertEqual(result["diagnostics"]["camera_counts"],
                         {"front_left": 1, "front": 2, "front_right": 1})
        self.assertIsNone(result["diagnostics"]["range_proxy_m"])
        self.assertEqual(result["acceleration"], 2.5)
        self.assertEqual(result["steering"], 0.)
        json.dumps(result, allow_nan=False)

    def test_wider_lead_brakes_and_replay_is_stateless(self):
        far = (3, .98, [208., 150., 272., 188.])
        near = (6, .30, [130., 120., 350., 280.])
        self.outputs[1] = [far]
        first = self.policy.act(self.images, 3.)
        self.outputs[1] = [near, far]
        second = self.policy.act(self.images, 3.)
        self.assertEqual(second["diagnostics"]["lead"]["class_id"], 6)
        self.assertGreater(first["acceleration"], 0.)
        self.assertLess(second["acceleration"], 0.)
        self.assertEqual(self.policy.act(self.images, 10.)["acceleration"], -4.5)
        self.outputs[1] = [far]
        self.assertEqual(first, self.policy.act(self.images, 3.))
        json.dumps(second, allow_nan=False)

    def test_bad_model_or_output_is_not_a_missed_detection(self):
        self.outputs[1] = [(3, float("nan"), [110., 120., 300., 220.])]
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.policy.act(self.images, 0.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            with self.assertRaises(FileNotFoundError):
                vision.VisualFollower(path)
            path.write_bytes(b"invalid checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                vision.VisualFollower(path)


if __name__ == "__main__":
    unittest.main()
