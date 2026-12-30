"""CPU-only public contract tests. Run python -IB tests/test_instance_quality.py."""
import copy
import json
from pathlib import Path
import sys
import unittest

# Direct execution in isolated mode omits the checkout from sys.path.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motion_proj.hyporender import instance_quality as quality


TRACKS = {3: "pickup", 8: "sedan"}
CAMERAS = ("front", "right")
BINDINGS = ("inputs", "policy", "projection", "labels", "initialization", "scoring", "code")


def observations(raws=(0, 1, 2)):
    return [{"raw": i, "camera": c, "train": True} for i in raws for c in CAMERAS]


def bindings():
    return {key: quality.digest({"part": key, "revision": 1}) for key in BINDINGS}


def evidence(total=60, hits=60, paired=30, both=30, conflict=0):
    return {"n": total, "hit": hits, "pairs": {"n": paired, "both": both, "conflict": conflict}}


def snapshot(decision):
    """Read back an independent JSON receipt, as a separate training process would."""
    return json.loads(json.dumps(decision, allow_nan=False))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.current = quality.decide("065", bindings(), [])
        self.receipt = snapshot(self.current)

    def test_iterator_cannot_hide_excluded_views(self):
        rows = observations()
        rows[-1]["train"] = False
        issues = quality.check_views(iter(rows), range(3), CAMERAS, TRACKS)
        self.assertEqual(issues[0]["code"], "VIEW_COVERAGE")

    def test_complete_pipeline_passes_before_initialization_and_training(self):
        findings = quality.check_views(observations(), [0, 1, 2], CAMERAS, TRACKS)
        findings += quality.validate_initial_points(
            [5, 6, 7], [3, 8, 0], TRACKS, [3, 8, 0], [False, False, True])
        views = {f"{i:03}_{camera}": {actor: {"n": 20, "hit": 20} for actor in ("a2", "a7")}
                 for i in range(3) for camera in range(2)}
        findings += quality.observation_findings(
            {"a2": evidence(), "a7": evidence()}, views, {k: {} for k in views})
        self.assertEqual(findings, [])
        current = quality.decide("065", bindings(), findings)
        self.assertEqual(current["status"], "PASS")
        self.assertEqual(current["schema"], quality.SCHEMA)
        for stage in ("initialize", "train", "resume"):
            with self.subTest(stage=stage):
                self.assertEqual(quality.require(current, snapshot(current), stage),
                                 quality.digest(current))

    def test_review_and_info_preserved_without_blocking(self):
        notes = [quality.issue("LOW_SUPPORT", "review", "Only one frame", actor="a2"),
                 quality.issue("COUNTS", "info", "Two actors")]
        current = quality.decide("065", bindings(), notes)
        self.assertEqual(current["findings"], notes)
        self.assertEqual(quality.require(current, snapshot(current), "train"), quality.digest(current))

    def test_each_dependency_change_invalidates_old_receipt(self):
        for key in BINDINGS:
            with self.subTest(binding=key):
                fresh = bindings()
                fresh[key] = quality.digest({"part": key, "revision": 2})
                current = quality.decide("065", fresh, [])
                with self.assertRaises(quality.QualityError):
                    quality.require(current, self.receipt, "resume")

    def test_malformed_evidence_rejected_before_receipt(self):
        for change in ({"inputs": "x" * 64}, {"policy": "a" * 63},
                       {"scoring": None}, {"extra": "0" * 64}):
            with self.subTest(change=change), self.assertRaises(quality.QualityError):
                quality.decide("065", {**bindings(), **change}, [])
        partial = bindings()
        del partial["initialization"]
        with self.assertRaises(quality.QualityError):
            quality.decide("065", partial, [])
        for scene, issues in (("", []), ("065", [{"severity": "block"}]),
                              ("065", [quality.issue("ERR", "unknown", "Bad severity")])):
            with self.subTest(scene=scene, issues=issues), self.assertRaises(quality.QualityError):
                quality.decide(scene, bindings(), issues)

    def test_missing_or_incomplete_receipt_and_empty_stage(self):
        missing = snapshot(self.receipt)
        del missing["bindings"]["code"]
        for receipt, stage in ((None, "train"), ({}, "train"), ({"status": "PASS"}, "resume"),
                               (missing, "train"), (self.receipt, "")):
            with self.subTest(receipt=receipt, stage=stage), self.assertRaises(quality.QualityError):
                quality.require(self.current, receipt, stage)

    def test_tampered_receipt_rejected(self):
        for change in ({"schema": "unbound"}, {"scene": "066"}, {"status": "BLOCK"},
                       {"findings": [quality.issue("NEW", "review", "Unexpected")]},
                       {"bindings": {**bindings(), "labels": "1" * 64}}):
            with self.subTest(change=change), self.assertRaises(quality.QualityError):
                quality.require(self.current, {**self.receipt, **change}, "train")
        changed = quality.decide("065", bindings(), [quality.issue("NEW", "info", "Changed audit")])
        with self.assertRaises(quality.QualityError):
            quality.require(changed, self.receipt, "train")

    def test_even_matching_forged_pass_cannot_override_blocking_evidence(self):
        issue = quality.issue("CROSS_CAMERA_ID", "block", "Wrong track", actor="a2")
        current = quality.decide("065", bindings(), [issue])
        self.assertEqual(current["status"], "BLOCK")
        with self.assertRaisesRegex(quality.QualityError, "CROSS_CAMERA_ID/a2"):
            quality.require(current, snapshot(current), "train")
        forged = {**current, "status": "PASS"}
        with self.assertRaises(quality.QualityError):
            quality.require(forged, snapshot(forged), "train")

    def test_stable_json_digest_and_nonfinite_rejection(self):
        self.assertEqual(quality.digest({"b": 1, "a": 2}), quality.digest({"a": 2, "b": 1}))
        with self.assertRaises(ValueError):
            quality.digest({"loss": float("nan")})


class DatasetTests(unittest.TestCase):
    def test_camera_coverage(self):
        good = observations()
        duplicate = list(good)
        duplicate[-1] = dict(duplicate[0])
        excluded = copy.deepcopy(good)
        excluded[0]["train"] = False
        wrong_camera = copy.deepcopy(good)
        wrong_camera[0]["camera"] = "rear"
        for bad in ([], good[:-1], good + [good[0]], duplicate, excluded, wrong_camera):
            with self.subTest(rows=bad):
                issues = quality.check_views(bad, [0, 1, 2], CAMERAS, TRACKS)
                self.assertIn(("VIEW_COVERAGE", "block"), [(i["code"], i["severity"]) for i in issues])

    def test_repeated_camera_or_time_in_expected_roster(self):
        # The observations themselves are complete and unique. The requested grid is not.
        for raws, cameras in [([0, 1, 2], ("front", "right", "front")),
                              ([0, 1, 2, 0], CAMERAS)]:
            with self.subTest(raws=raws, cameras=cameras):
                result = quality.check_views(observations(), raws, cameras, TRACKS)
                self.assertEqual([(x["code"], x["severity"]) for x in result],
                                 [("VIEW_COVERAGE", "block")])

    def test_non_bijective_or_invalid_tracks(self):
        for bad in ({}, {3: "x", 8: "x"}, {0: "background"}, {255: "ignore"},
                    {True: "boolean"}, {"3": "text"}, {3: "  "}):
            with self.subTest(actors=bad):
                issues = quality.check_views(observations(), [0, 1, 2], CAMERAS, bad)
                self.assertIn(("TRACK_MAP", "block"), [(i["code"], i["severity"]) for i in issues])


class InitializationTests(unittest.TestCase):
    def verify(self, ids, owners, expected, static_ok=None):
        issues = quality.validate_initial_points(ids, owners, TRACKS, expected, static_ok)
        self.assertTrue(all(item["severity"] == "block" for item in issues))
        return {item["code"]: item["count"] for item in issues}

    def test_wrong_car_unknown_owner_and_unresolved_point(self):
        self.assertEqual(self.verify([0, 1, 2, 3], [3, 8, 9, 3], [8, 3, 9, 255]),
                         {"SEED_OWNER": 4})

    def test_one_physical_return_cannot_seed_two_cars_or_static_and_dynamic(self):
        self.assertEqual(self.verify([8, 8, 12, 12], [3, 8, 0, 8], [3, 8, 0, 8],
                                     [False, False, True, False]), {"SHARED_SOURCE": 2})
        # Identical local point indices in different scans are independent.
        self.assertEqual(self.verify([8], [3], [3]), {})
        self.assertEqual(self.verify([8], [8], [8]), {})

    def test_same_owner_duplicate_within_one_scan(self):
        self.assertEqual(self.verify([13, 7, 13, 13], [3, 8, 3, 3], [3, 8, 3, 3]),
                         {"SHARED_SOURCE": 2})
        self.assertEqual(self.verify([0, 0], [0, 0], [0, 0], [True, True]),
                         {"SHARED_SOURCE": 1})

    def test_static_requires_explicit_eligibility(self):
        for value in (None, [False]):
            with self.subTest(eligibility=value):
                self.assertEqual(self.verify([4], [0], [0], value), {"STATIC_FOREGROUND": 1})
        self.assertEqual(self.verify([4], [0], [3], [False]),
                         {"SEED_OWNER": 1, "STATIC_FOREGROUND": 1})
        self.assertEqual(self.verify([4], [0], [0], [True]), {})

    def test_missing_source_identifiers(self):
        for invalid in (None, "", -1, float("inf"), float("nan")):
            with self.subTest(source=invalid):
                self.assertEqual(self.verify([invalid], [3], [3]), {"NO_POINT_SOURCE": 1})

    def test_inconsistent_initialization_arrays(self):
        for arrays in (([], [], []), ([1], [3], []), ([1, 2], [3], [3]), ([1], [3], [3], [])):
            with self.subTest(arrays=arrays), self.assertRaises(quality.QualityError):
                self.verify(*arrays)


class VisibilityTests(unittest.TestCase):
    def check_sequence(self, rows):
        views, cores = {}, {}
        for raw, camera, total, hit, fp in rows:
            key = f"{raw:03}_{camera}"
            views[key] = {"a2": {"n": total, "hit": hit}}
            cores[key] = {"a2": {"fp": fp}}
        return quality.observation_findings({"a2": evidence()}, views, cores)

    def test_contiguous_conflicts_are_grouped_per_camera_even_when_unordered(self):
        rows = [(raw, 1, 20, 0, 8) for raw in (8, 2, 3, 4, 6, 7, 9, 12)]
        rows.extend((raw, 0, 20, 20, 0) for raw in (2, 3, 4))
        results = self.check_sequence(rows)
        self.assertEqual({r["code"] for r in results}, {"VISIBLE_WITHOUT_LABEL", "CORE_OTHER_TRACK"})
        for row in results:
            self.assertEqual((row["severity"], row["actor"], row["camera"]), ("block", "a2", 1))
            self.assertEqual(row["intervals"], [[2, 4], [6, 9]])
            self.assertEqual(row["count"], 7)

    def test_gaps_cameras_and_sparse_frames_do_not_merge_into_persistence(self):
        rows = [(0, 0, 20, 0, 8), (1, 0, 20, 0, 8), (2, 1, 20, 0, 8),
                (3, 0, 20, 0, 8), (4, 0, 20, 0, 8),
                (5, 0, 19, 0, 7), (6, 0, 19, 0, 7), (7, 0, 19, 0, 7)]
        self.assertEqual(self.check_sequence(rows), [])

    def test_wrong_core_can_block_even_with_correct_detections(self):
        result = self.check_sequence([(raw, 2, 40, 40, 8) for raw in (111, 112, 113)])
        self.assertEqual([i["code"] for i in result], ["CORE_OTHER_TRACK"])
        self.assertEqual(result[0]["intervals"], [[111, 113]])

    def test_pair_count_and_conflict_fraction_boundaries(self):
        for paired, conflict, blocked in ((29, 3, False), (30, 2, False), (30, 3, True), (31, 4, True)):
            with self.subTest(paired=paired, conflict=conflict):
                state = evidence(paired=paired, both=paired-conflict, conflict=conflict)
                issues = quality.observation_findings({"a2": state}, {"000_0": {}}, {"000_0": {}})
                self.assertEqual([r["code"] for r in issues], ["CROSS_CAMERA_ID"] if blocked else [])
                if blocked:
                    self.assertEqual((issues[0]["severity"], issues[0]["count"], issues[0]["total"]),
                                     ("block", conflict, paired))

    def test_sparse_track_is_reviewed_below_but_not_at_minimum(self):
        tracks = {"a2": evidence(19, 1, 0, 0), "a7": evidence(20, 1, 0, 0)}
        issues = quality.observation_findings(tracks, {"000_0": {}}, {"000_0": {}})
        self.assertEqual([(r["code"], r["actor"], r["severity"]) for r in issues],
                         [("SPARSE_ACTOR", "a2", "review")])

    def test_missing_and_inconsistent_visibility_evidence(self):
        view = {"000_0": {}}
        bad = [({}, view, view), ({"a2": evidence()}, {}, {}),
               ({"a2": evidence()}, view, {"000_1": {}})]
        bad.extend(({"a2": item}, view, view) for item in (
            evidence(total=2, hits=3), evidence(paired=5, both=5, conflict=1),
            evidence(paired=4, both=5), evidence(conflict=-1)))
        for track, frames, cores in bad:
            with self.subTest(tracks=track), self.assertRaises(quality.QualityError):
                quality.observation_findings(track, frames, cores)


if __name__ == "__main__":
    unittest.main()
