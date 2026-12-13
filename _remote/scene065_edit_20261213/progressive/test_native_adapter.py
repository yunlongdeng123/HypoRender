"""CPU-only controls, transactions and layer bookkeeping. No S1 raster or CUDA."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

import native_adapter as adapter
from native_adapter import gpu, native, g
from rig_check import Double, Tensor, tensor


class Stub(Double):
    def __init__(self):
        super().__init__(adapter.source_views())
        rt = self.rt
        rt.tags = [0, 4, 10, 21]
        rt.b.bank.index = {4: 0, 10: 1, 21: 2}
        rt.b.shadow_enabled = True
        rt.b.dynamic = SimpleNamespace(bank=rt.b.bank)
        rt.poses = lambda moves, removed: gpu._Runtime.poses(rt, moves, removed)


def dispatch(exposure, delta, motions, removed, ids):
    """Use real map transforms and temporary bank edits on NumPy tensors."""
    rt = exposure.rt
    cam = exposure._camera(delta)
    i, k = cam.raw, g.CAMS.index(cam.camera_name)
    with rt.poses(motions, removed):
        p, q, available = rt.b.bank.pose(cam.timestamp)
        exposure.last_shadow = available.copy()
        base = rt.owner.pose(cam.timestamp)
        np.testing.assert_allclose(q, base[1], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(p[[0, 2]], base[0][[0, 2]])
        return dict(rgb=(i, k), owner=np.array([4 if available[0] else 0]),
                    moved=p[1] - base[0][1], camera_pose=cam.c2w)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = Stub()
        with patch.object(native, "Native", return_value=cls.stub):
            cls.engine = adapter.Adapter()

    def test_binding(self):
        summary = adapter.check()
        self.assertEqual(summary["exposures"], 597)
        self.assertEqual(summary["gpu_queries"], 0)
        with patch.dict(gpu.NAMES, a3=10), self.assertRaises(ValueError):
            adapter.check()

    @patch.object(native._Exposure, "_query", dispatch)
    def test_all_exposures_out_of_order(self):
        phase = np.array([.35, -.07, 0.])
        shift = np.array([.002, -.5, .008])
        for raw in np.random.default_rng(65).permutation(g.N).tolist():
            for k, cam in enumerate(g.CAMS):
                for edit, vec, actor, active in (
                        (dict(delete="a3"), np.zeros(3), np.zeros(3), False),
                        (dict(a9_delta=phase), np.zeros(3), phase, True),
                        (dict(ego_delta=shift), shift, np.zeros(3), True),
                        ({}, np.zeros(3), np.zeros(3), True)):
                    v = self.engine.render(raw, k, **edit)
                    row = self.stub.views[raw, cam]
                    self.assertEqual((v["raw"], v["camera"], v["timestamp"]),
                                     (raw, cam, row["model_timestamp"]))
                    self.assertEqual(v["gold_max_error"], None if edit else 0)
                    self.assertEqual(v["checkpoint"], g.MODEL)
                    self.assertEqual(v["owner"].item(), 4 if active else 0)
                    np.testing.assert_array_equal(v["shadow"], [active, True, True])
                    k0 = np.array(row["K"])
                    k0[:2, 2] -= .5
                    np.testing.assert_array_equal(v["K"], k0)
                    src = np.array(row["T_source_world_from_camera"])
                    src[:3, 3] += vec
                    model = self.stub.transform @ src
                    model[:3, :3] /= self.stub.rt.b.scale
                    src[:3, 3] += self.engine.rig._offsets[raw]
                    np.testing.assert_allclose(v["T_map_camera"], src, atol=1e-9, rtol=0)
                    np.testing.assert_allclose(v["camera_pose"], model, atol=1e-9, rtol=0)
                    np.testing.assert_allclose(v["moved"], self.stub.transform[:3, :3] @ actor,
                                               atol=1e-9, rtol=0)

    def test_native_transaction_and_layers(self):
        # Exercise the production _query and its closure test. The synthetic
        # renderer emits one constant static colour and two dynamic colours.
        rt, bank = self.stub.rt, self.stub.rt.b.bank
        history = []
        shape = (320, 480)
        def plane(v):
            return tensor(np.broadcast_to(np.float32(v), shape))

        def rgb(v):
            return tensor(np.broadcast_to(np.asarray(v, np.float32)[:, None, None], (3, *shape)))

        def render(cam, aux):
            active = bank.pose(cam.timestamp)[2]
            history.append(("render", active.tolist()))
            channels = [plane(x) for x in (0, 0, 0, 0, .25, 0, .25, .25)]
            return dict(render=rgb([.2, .15, .1]), alpha=plane(.75)[None], env_rgb=rgb([0]*3),
                        depth=plane(1.)[None], feature=tensor(np.stack(channels)))

        def factor(xyz, cam):
            active = bank.pose(cam.timestamp)[2]
            history.append(("shadow", active.tolist()))
            return active

        def layer(cam, tag):
            self.assertEqual(tag, 0)
            history.append(("static", bank.pose(cam.timestamp)[2].tolist()))
            return dict(rgb=rgb([.2, 0, 0]), alpha=plane(.25)[None], depth=plane(.2)[None])

        features = np.zeros((3, 8))
        features[np.arange(3), [4, 6, 7]] = 1
        state = dict(features=tensor(features), colors_precomp=tensor(np.diag([.2, .15, .1])))
        values = dict(render=render, static=SimpleNamespace(get_xyz=np.zeros((1, 3))),
                      receivers=[0], _factor=factor, independent=layer, states=lambda cam: [state],
                      _pass=lambda cam, x: [rgb(x["colors_precomp"].sum(0))])
        with patch.object(Tensor, "clamp_min", lambda a, x: np.maximum(a, x), create=True), \
                patch.dict(vars(rt.torch), ones_like=np.ones_like, bool=bool), \
                patch.dict(vars(rt), merge=lambda x: x), patch.dict(vars(rt.b), values):
            view = self.engine.render(90, 2, delete="a3", layers=True)
            self.assertEqual(history, [(k, [False, True, True]) for k in ("render", "shadow", "static")])
            self.assertLess(view["closure_error"], 1e-6)
            self.assertNotIn("parts", view)
            self.assertTrue({"static_" + k for k in ("rgb", "alpha", "visible", "premul",
                                                       "depth", "contribution")} <= set(view))
            np.testing.assert_allclose(view["rgb_linear"], view["environment"] + view["other"]
                                       + view["static_contribution"])
            np.testing.assert_array_equal(view["static_visible"], plane(.25))
            with patch.object(rt.b, "render", side_effect=RuntimeError("raster failed")):
                with self.assertRaisesRegex(RuntimeError, "raster failed"):
                    self.engine.render(100, 1, delete="a3")
            self.assertEqual(bank.pose, self.stub.pose)
            np.testing.assert_array_equal(bank.pose(0.)[2], [True] * 3)

    @patch.object(native._Exposure, "_query", dispatch)
    def test_guards(self):
        v = [1, 0, 0]
        for raw, cam in [(-1, 1), (199, 1), (True, 1), (0, 3), (0, -1), (0, 1.2)]:
            with self.assertRaises(ValueError):
                self.engine.render(raw, cam)
        for args in [dict(delete=k) for k in ("a0", "a9", "A3", 4, True)] + [
                dict(ego_delta=v, a9_delta=v), dict(delete="a3", ego_delta=v),
                dict(delete="a3", a9_delta=v), dict(a9_delta=[1, 2]),
                dict(ego_delta=[np.nan, 0, 0]), dict(a9_delta=[False, 0, 0]), dict(layers=1)]:
            with self.assertRaises(ValueError):
                self.engine.render(70, 1, **args)
        with patch.object(self.stub, "present", False), self.assertRaisesRegex(ValueError, "absent"):
            self.engine.render(80, 1, a9_delta=v)
        with patch.object(self.stub, "error", .01), self.assertRaisesRegex(ValueError, "Physical camera"):
            self.engine.render(80, 1)
        with patch.object(self.stub, "gold", return_value=(-1, -1)), self.assertRaisesRegex(
                ValueError, "35K replay"):
            self.engine.render(80, 1)


if __name__ == "__main__":
    unittest.main()
