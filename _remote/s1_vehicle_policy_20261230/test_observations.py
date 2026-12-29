"""CPU smoke tests for the pinned training-observation gate."""
import random
import unittest
from unittest.mock import patch

import observations as ob


class TestObservations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = ob.load()

    def test_split_and_pinning(self):
        state = random.getstate()
        draws = ob.schedule()
        self.assertEqual(state, random.getstate())
        self.assertEqual(len(draws), 25000)
        for i in range(0, 25000, 480):
            chunk = draws[i:i+480]
            self.assertEqual(len(chunk), len(set(chunk)))
            self.assertTrue(set(chunk) <= set(ob.VIEWS))
        self.assertEqual(len(ob.VIEWS), 480)
        self.assertFalse(any(raw % 5 == 4 for raw, camera in draws))
        with patch.object(ob.Path, "read_bytes", return_value=b"{}"):
            with self.assertRaises(ValueError):
                ob.load()

    def test_runtime_contract(self):
        obs = self.obs
        self.assertEqual(obs.draw(600), (88, "CAM_FRONT"))
        self.assertTrue(obs.check(600, 88, "CAM_FRONT"))
        with self.assertRaises(ValueError):
            obs.check(600, 88, "CAM_FRONT_LEFT")
        with self.assertRaises(ValueError):
            obs.lookup(4, "CAM_FRONT", "a3")
        for wrong in (0, -1, 25001, 1.5):
            with self.assertRaises(ValueError):
                obs.draw(wrong)
        self.assertTrue(all(not x["count"] for x in obs.at(0).values()))
        self.assertEqual(obs.at(499, start=500), obs.at(0))
        stats = obs.at(600, start=500)
        self.assertEqual([stats[a]["count"] for a in ob.ACTORS],
                         [29, 33, 43, 51, 33, 19, 16, 12, 20, 19, 0, 33, 31, 8, 25, 9])

    def test_rare_actor_and_resume(self):
        fresh = ob.load()
        self.assertEqual(fresh.lookup(197, "CAM_FRONT", "a18"),
                         dict(label_px=0, core_px=0, body_px=54, depth_px=0, eligible=False))
        self.assertEqual(fresh.lookup(198, "CAM_FRONT", "a18"),
                         dict(label_px=97, core_px=19, body_px=68, depth_px=0, eligible=True))
        self.assertEqual(fresh.at(458)["a18"]["first"], None)
        self.assertEqual(fresh.at(459)["a18"]["count"], 1)
        self.assertEqual(fresh.at(600)["a18"]["body_count"], 2)
        self.assertEqual(fresh.at(717, 500)["a18"]["count"], 0)
        self.assertEqual(fresh.at(718, 500)["a18"]["first"], 718)
        tail = fresh.at(25000)["a18"]
        self.assertEqual((tail["count"], tail["raws"]), (52, 1))
        resumed = ob.load()
        for start, end in [(1, 207), (1, 459), (500, 600), (500, 718),
                           (5001, 5100), (10001, 10100), (12501, 12600), (1, 14900)]:
            self.assertEqual(resumed.at(end, start), fresh.at(end, start))

    def test_direct_counts(self):
        obs = self.obs
        for start, end in [(1, 1), (481, 600), (4829, 5100), (12600, 12600)]:
            stats = obs.at(end, start)
            for actor in obs.actors:
                hits, body, depth = [], [], []
                for step in range(start, end+1):
                    raw, cam = obs.draw(step)
                    row = obs.lookup(raw, cam, actor)
                    if row["core_px"] >= 8:
                        hits.append((step, raw, cam, row["core_px"]))
                    if row["body_px"]:
                        body.append(raw)
                    if row["depth_px"]:
                        depth.append(raw)
                s = stats[actor]
                self.assertEqual(s["count"], len(hits))
                self.assertEqual(s["raws"], len({h[1] for h in hits}))
                self.assertEqual(s["cameras"], len({h[2] for h in hits}))
                self.assertEqual(set(s["camera_names"]), {h[2] for h in hits})
                self.assertEqual(s["pixels"], sum(h[3] for h in hits))
                self.assertEqual(s["body_count"], len(body))
                self.assertEqual(s["depth_count"], len(depth))
                self.assertEqual(s["body_raws"], len(set(body)))
                self.assertEqual(s["depth_raws"], len(set(depth)))


if __name__ == "__main__":
    unittest.main()

