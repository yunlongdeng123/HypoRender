"""Run with python -B work/bridge/test_compare.py from the workspace root."""
import json
import math
import unittest

if __package__:
    from .compare import compare, paired
else:
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from compare import compare, paired


def row(actor, raw, delta=0.0, db=0.0):
    return dict(actor=actor, raw=raw, lp=dict(native=0.5, split=0.5+delta),
                psnr=dict(native=20, split=20+db))


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.counts = {f"a{i}": 4*i for i in range(1, 15)}
        self.rows = [row("a1", 9, -0.25, 2), row("a2", 9, 0.125, -1),
                     row("a1", 10, 0, 0), row("a2", 23, -0.125, 3)]

    def test_fixed_weights(self):
        got = compare(iter(self.rows), self.counts, 0.125)
        self.assertEqual(got["n"], 4)
        self.assertEqual(got["lp"]["split"], 0.4375)
        self.assertEqual(got["psnr"]["split"], 21)
        self.assertEqual(got["closed"]["native"], 0)
        self.assertAlmostEqual(got["closed"]["split"], 100*0.25/4/14/0.125)
        self.assertEqual(got["by_actor"]["a2"]["closed"]["split"], 0)
        self.assertEqual(got["by_actor"]["a1"]["closed"], got["closed"])
        self.assertEqual(got["by_actor"]["a1"]["n"], 2)
        self.assertEqual(got["by_actor"]["a1"]["lp"]["split"], 0.375)
        json.dumps(got, allow_nan=False)

    def test_global_blocks_and_ties(self):
        got = paired(self.rows, "split", "native")
        self.assertEqual(got["delta"], -0.0625)
        self.assertEqual(got["wins"], 2)
        self.assertEqual(got["psnr_delta"], 1)
        self.assertEqual(got["psnr_wins"], 2)
        self.assertEqual(got["actor_delta"], {"a1": -0.125, "a2": 0})
        self.assertEqual(got["leave10"], [-0.25/3, -0.125/3])
        self.assertIsNone(paired(self.rows[:2], "native", "split")["leave10"])
        self.assertEqual(got, paired(reversed(self.rows), "split", "native"))
        json.dumps(got, allow_nan=False)

    def test_bad_data(self):
        bad = [[], self.rows + self.rows[:1], [row("a1", -1)],
               [row("a1", 1.5)], [row("", 0)]]
        for invalid in (math.nan, math.inf, -math.inf, True, "0.2"):
            for metric in ("lp", "psnr"):
                r = row("a1", 4)
                r[metric]["split"] = invalid
                bad.append([r])
        for metric in ("lp", "psnr"):
            r = row("a1", 4)
            del r[metric]["split"]
            bad.append(self.rows + [r])
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    paired(data, "split", "native")
                with self.assertRaises(ValueError):
                    compare(data, self.counts, 0.1)

    def test_bad_denominators(self):
        for gap in (0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                compare(self.rows, self.counts, gap)
        for counts in ({}, {"a1": 4}, {**self.counts, "a1": 1}, {**self.counts, "a4": 0}):
            with self.assertRaises(ValueError):
                compare(self.rows, counts, 0.125)
        with self.assertRaises(ValueError):
            paired(self.rows, "unknown", "native")


if __name__ == "__main__":
    unittest.main()
