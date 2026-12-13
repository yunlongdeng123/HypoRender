"""Motion contracts and replay tests. Does not access an accelerator or launch an experiment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

import longitudinal as motion
import gpu_experiment as experiment
from gpu_inputs import CHECKS


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = motion.read_scene()
        cls.series = json.loads((CHECKS / "profiles.json").read_bytes())

    def test_reproducible(self):
        self.assertEqual(motion.generate(), self.series)

    def test_speed_control(self):
        t = self.source["t"]
        peak = (1.875 * -2.) / (t[62]-t[10])
        details = motion.build(scene=self.source,peak_speed_delta_mps=float(peak))
        a = [r["ego_delta_map_m"] for r in details["rows"]]
        b = [r["ego_delta_map_m"] for r in self.series["branches"]["slow2"]["rows"]]
        np.testing.assert_allclose(a,b,atol=1.e-12)

    def test_monotone_response(self):
        gap = []
        for d in np.arange(-4.,4.01,.5):
            plan = motion.build(scene=self.source,delta_m=float(d))
            rows = plan["rows"]
            self.assertTrue(all(not any(r["a9_delta_map_m"]) for r in rows))
            self.assertTrue(all(not any(r["ego_delta_map_m"]) for r in rows[:11]+rows[108:]))
            np.testing.assert_allclose([r["ego_delta_map_m"] for r in rows],
                                       self.source["axis"] * np.array([r["ego_longitudinal_delta_m"] for r in rows])[:, None],
                                       atol=1.e-10)
            self.assertGreater(plan["summary"]["swept_lower_m"], 0.)
            gap.append(rows[80]["gap_m"])
        self.assertTrue((np.diff(gap)<0.).all())

    def test_reject(self):
        for kwargs in (dict(),dict(delta_m=True),dict(delta_m=np.nan),dict(delta_m=1,peak_speed_delta_mps=1),
                       dict(delta_m=-4.1),dict(delta_m=4.,peak_raw=11),
                       dict(delta_m=-1.5,return_raw=None),dict(delta_m=1.7,return_raw=None),
                       dict(delta_m=1.,start_raw=30,peak_raw=30),dict(delta_m=-1.,return_raw=200),
                       dict(delta_m=-1.,start_raw=118,peak_raw=170,return_raw=None)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                motion.build(scene=self.source,**kwargs)

    def test_cases(self):
        result = experiment.validate()
        self.assertEqual(result["checkpoint"],motion.speed.CHECKPOINT)
        self.assertEqual(len(result["fingerprint"]),64)

    def test_engineering_gate(self):
        # Exercise both the short and extended smoke path with tiny synthetic
        # worker receipts. No GPU claims are made from this control-flow test.
        from PIL import Image
        for duration, expected in ((320., 1), (180., 2), (10., None)):
            with self.subTest(duration=duration), TemporaryDirectory() as temp:
                root = Path(temp)
                cases = experiment.GROUPS["speed"]
                p = root/"fixture.png"
                Image.new("RGB", (2,2)).save(p)
                digest = experiment.sha(p)
                experiment.save(root/"binding.json",dict(native={}))
                formal = []
                def worker(python, script, args):
                    self.assertEqual(args, [root,*cases])
                    for case in cases:
                        for cam in experiment.source.CAMS:
                            experiment.save(root/"native"/case/cam/"complete.json",dict(
                                pins={}, checkpoint=motion.speed.CHECKPOINT,
                                rows=[dict(raw=i, gold_error=0, rgb=digest) for i in range(199)]))
                def sample(mode, case, start, steps):
                    if mode=="formal":
                        self.assertTrue((root/"gate.json").is_file())
                        self.assertEqual(steps, 50)
                        formal.append((case,start))
                    frames = [dict(rgb_sha256=digest, sha256=digest, path=str(p), key="raw%03d"%i)
                              for i in range(start,start+121)]
                    return dict(real_cuda_sampling_seconds=duration, frames=frames,
                                cold_restore_receipt_sha256="dummy",cold_restore_all_frame_hashes_equal=True), "dummy"
                if expected:
                    experiment.execute(root,cases,worker,sample)
                    gate = experiment.read(root/"gate.json")
                    self.assertEqual(len(gate["pairs"]), expected)
                    self.assertEqual(len(formal),4)
                    self.assertEqual(experiment.read(root/"unchanged.json")["native_matches"],306)
                    self.assertEqual(experiment.read(root/"status.json")["state"],"complete")
                else:
                    with self.assertRaises(AssertionError), experiment.running(root):
                        experiment.execute(root,cases,worker,sample)
                    self.assertFalse(formal)
                    self.assertFalse((root/"gate.json").exists())
                    self.assertEqual(experiment.read(root/"status.json")["state"],"failed")

    def test_seam(self):
        # A discontinuity at the nominal cut must be visible in the metric.
        from PIL import Image
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gate.json").write_text("{}")
            receipts = []
            for i,indices in enumerate(experiment.windows()):
                p = root / ("side%d.png" % i)
                Image.new("RGB",(2,2),(i*12,)*3).save(p)
                receipts.append({"frames":[dict(path=str(p),sha256=experiment.sha(p),key="raw%03d"%r)
                                           for r in indices]})
            experiment.join(root,"test",receipts)
            data = experiment.read(root/"outputs/test/front.json")
            self.assertEqual(data["cut_mae"],12.)
            self.assertEqual(data["before_mae"],0.)
            self.assertEqual(data["after_mae"],0.)
            self.assertEqual(len(data["rows"]),199)
            self.assertEqual(data["overlap_mae"],[12.]*43)
            receipts[-1]["frames"][22]["key"]="raw098"
            with self.assertRaises(AssertionError):
                experiment.join(root,"test",receipts)


if __name__ == "__main__":
    unittest.main()
