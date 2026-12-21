"""Join admitted causal ReCam endpoints to identical policy observations."""
from pathlib import Path
import io
import os
import sys
import tempfile
import contextlib
entry = sys.modules["__main__"]
paired_path = Path(__file__).with_name("paired.py").resolve()
if Path(getattr(entry, "__file__", "")).resolve() == paired_path:
    # The ReCam directory also has a paired.py. Bind the running entry point.
    sys.modules["paired"] = entry
import paired as p
assert Path(p.__file__).resolve() == paired_path
import causal


def merge(prep, allow_pending=False):
    approved = causal.approved()
    report = p.read(causal.SNAPSHOT)
    assert allow_pending or not report["pending"], report["pending"]
    assert set(approved) == set(p.SOURCES)
    bank = {t: dict(a) for t, a in prep["cases"].items()}
    for t, outputs in approved.items():
        arms = bank[str(t)]
        assert "baseline" in outputs
        for key, path in outputs.items():
            r = report["cases"][str(t)]["arms"][key]
            assert r["status"] == "approved"
            a = p.front(arms["actual"], Path(path), r["sha256"])
            assert r["qwen_frames"] == list(range(t + 1 - causal.COUNTS[key], t + 1))
            if key == "baseline":
                assert a == arms["actual"]
            else:
                assert report["admissions"][str(t)]["card"]["source"] == arms["qwen"]["views"]["front"]["sha256"]
                if key in arms:
                    assert arms[key] == a
                arms[key] = a
        assert set(arms) == ({"native_front", "clean", "qwen", "actual"} | (set(outputs)-{"baseline"}))
    if os.environ.get("QSTUDY_WINDOW") == "1":
        import window
        return window.merge(bank,allow_pending)
    return bank


def preflight():
    from precheck import Dry
    prep = p.read(p.ROOT/"inputs.json")
    assert prep == p.inventory()
    bank = merge(prep, True)
    summary = {}
    for name in ("uniad", "vad", "sd"):
        class ReplayCheck(Dry):
            weight = "dry"
            def run(self, frame, variant, first, skip=False):
                result = super().run(frame, variant, first, skip)
                assert [h[1] for h in self.history[:-1]] == history[:frame["raw"]//5]
                if self.name == "uniad":
                    self.pre = []
                return result
        history = [f["variants"]["actual"]["bgr"] for f in p.read(p.T/"inputs.json")["frames"]]
        with tempfile.TemporaryDirectory(dir=p.ROOT) as d, contextlib.redirect_stdout(io.StringIO()):
            policy = ReplayCheck(name)
            result = p.replay(policy, bank, 0, list(p.SOURCES), Path(d), "mock")
            assert len(result["controls"]) == len(bank)
            assert result["forwards"] == policy.calls == 20 + sum(map(len, bank.values()))
            assert [b for _, b in policy.history] == history[:20]
            summary[name] = policy.calls
    status = p.read(causal.SNAPSHOT)
    print(dict(route_tests=summary, model_forwards=0, pending=status["pending"], rejected=status["rejected"]))


if __name__ == "__main__":
    preflight()
