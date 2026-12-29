"""Budget regression checks plus an in-memory event through the archived trainer."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import growth
import observations

HERE = Path(__file__).resolve().parent
EARLY = HERE.parent / "s1_vehicle_timing_20261229" / "early"
TARGET = HERE.parent / "s1_vehicle_guarded_20261230"


def selection():
    owners = np.array([2] * 14 + [3] * 9 + [4, 4])
    uid = np.arange(100, 125)
    avg = np.array([1.5] * 14 + [1.1] * 9 + [12., 5.])
    count = np.full(25, 4)
    count[0] = 1
    split = np.zeros(25, dtype=bool)
    split[:12] = True
    def select(room):
        return growth.allocate(owners, uid, avg, count, split, [2, 3, 4], [4, 7, 1], 1, room)
    chosen, report = select(100)
    assert report["raw_qualified"] == [14, 9, 2]
    assert report["eligible"] == [13, 9, 0] and report["selected"] == [8, 9, 0]
    assert report["split"] == [6, 0, 0] and not chosen[0] and not chosen[-1]
    assert select(0)[0].sum() == 0
    assert select(1)[0].nonzero()[0].tolist() == [1]
    assert select(2)[0].nonzero()[0].tolist() == [1, 14]
    for room in range(26):
        first, detail = select(room)
        assert int(first.sum()) == min(room, 17)
        assert np.array_equal(first, select(room)[0])
        assert not first[23:].any() and sum(detail["split"]) <= 6
    print("budget, deterministic ties, two-raw gate, protected split core: PASS")


def engine():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    sys.path.insert(0, str(EARLY))
    import test_lineage as fixture
    from test_lineage import tr, torch, cfg
    import importlib.util
    def read_module(name):
        spec = importlib.util.spec_from_file_location(name, TARGET / (name+".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        return module
    staged = read_module("staged")
    policy = read_module("growth")
    observations_v = read_module("observations")
    policy.observations = observations_v
    assert policy.source_pins() == growth.source_pins()
    obs = observations.load()
    torch.manual_seed(72)
    n = 30
    model = fixture.make_model(n)
    grad = torch.full((n,), .0002)
    high = grad.clone()
    high[12:15] = 0
    grad[12:15] = .01
    high[15:19] = 0
    # Actor a18 has a solid synthetic gradient but one identity raw before 600.
    model.abc_confidence[5:7] = 1
    model._opacity.data[5] = .3
    def take(m, i):
        m.abc_camera.raw, m.abc_camera.camera_name = obs.draw(i)
        return fixture.step(m, grid, i, grad, high)
    from contextlib import ExitStack
    with tempfile.TemporaryDirectory(dir=HERE) as folder, ExitStack() as stack:
        out = Path(folder)
        fixture.position_lr.install(tr, out)
        staged.install(tr, out)
        grid = fixture.e.install(tr, "B6")
        fixture.u.install(tr, "B6", out)
        policy.install(tr, out)
        for key in ("ones", "zeros", "full", "arange"):
            stack.enter_context(patch.object(torch, key, fixture.cpu_factory(getattr(torch, key))))
        stack.enter_context(patch.object(torch.cuda, "empty_cache", lambda: None))
        assert not take(model, 499)[0]
        assert model.denom.min().item() == 1
        active, stats = take(model, 500)
        assert not active and stats["warmup_observations"] == n
        assert model.denom[12:19].sum().item() == 0
        for i in range(501, 600):
            assert not take(model, i)[0]
        # A single additional sample cannot become a valid parent.
        high[15:19] = .002
        original = copy.deepcopy(model)
        rng = torch.get_rng_state()
        active, stats = take(model, 600)
        decision = stats["growth_policy"]
        assert active and sum(decision["selected"]) > 0
        assert decision["first"] == 500
        assert decision["distinct_raw"] == [obs.at(600,start=500)[name]["raws"] for name in obs.actors]
        pre = stats["pre_budget_rgb"]
        assert np.array_equal(decision["raw_qualified"], np.array(pre["no_rgb"])+pre["gained"]-np.array(pre["lost"]))
        assert decision["selected"][10] == 0 and decision["raw_qualified"][10] == 2
        assert decision["repeated"][2] == decision["raw_qualified"][2]-4
        assert int((model._actor_id == 19).sum()) == 2
        assert sum(stats["dynamic_grid_window"]["denominator"]) == (n-7)*101 + 4
        assert stats["vehicle_lineage"]["retired"][2] == 0
        # Recreate a training child at an interior step. The auxiliary RGB
        # breakdown is partial, decisions and state must agree exactly.
        assert grid.windows is None
        torch.set_rng_state(rng)
        with patch.object(fixture.u, "_write", return_value="replay.npz"):
            _, replay = take(original, 600)
        assert replay["dynamic_grid_window"]["partial_after_restore"]
        assert replay["growth_policy"] == decision
        assert "pre_budget_rgb" not in replay
        for key in ("research_uid", "_actor_id", "_xyz", "_opacity", "abc_birth", "abc_confidence"):
            assert torch.equal(getattr(original, key), getattr(model, key)), key
        assert not torch.cuda.is_initialized()
        print("native CPU topology, actual gradient mask, checkpoint prefix, identity and UID: PASS",
              decision["selected"])


if __name__ == "__main__":
    selection()
    if "--engine" in sys.argv:
        engine()
