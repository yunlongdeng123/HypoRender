"""CPU synthetic regressions, plus optional diagnostics on the selected real PNGs."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import preserve as p


def synthetic():
    h, w = p.H, p.W
    u = np.zeros((h, w), np.uint8)
    v = u.copy()
    u[302:416, 451:569] = 10
    v[315:443, 470:601] = 10
    u[300:360, 602:711] = v[300:360, 602:711] = 21
    old = np.full((h, w, 3), 72, np.uint8)
    new = old.copy()
    old[u == 10] = 225
    new[v == 10] = 225
    new[410:441, 431:471] = 31  # connected shadow
    new[291:295, 424:430] = 22  # isolated speckle above the intervention
    keep, edit = np.full_like(old, 60), np.full_like(new, 240)
    previous = None
    for case, tag in p.CASES.items():
        a, b = u.copy(), v.copy()
        if case == "a7_delete":
            a[u == 10] = tag
            b[v == 10] = 0
            b[320:365, 457:523] = 14
        rgb, alpha, report = p.evaluate(119, tag, keep, edit, a, b, old, new, new, True, previous)
        assert np.array_equal(rgb[alpha == 0], keep[alpha == 0])
        assert np.array_equal(rgb[alpha == 255], edit[alpha == 255])
        assert (alpha[(a == tag) | (b == tag)] == 255).all()
        assert (alpha[a == 21] == 0).all() and alpha[436, 456] == 255 and alpha[291, 424] == 0
        assert report["pedestrian"]["protected_changed"] == report["core_mismatch"] == 0
        assert 0 < report["soft_pixels"] < report["support_pixels"]
        assert report["previous_footprint"]["keep_pixel_leak"] == 0
        assert report["new_footprint"]["keep_pixel_leak"] == 0
        # A different generated background must not grow any support.
        other, mask, _ = p.evaluate(119, tag, keep, 255-edit, a, b, old, new, new, True)
        assert np.array_equal(mask, alpha) and np.array_equal(other[mask == 0], keep[mask == 0])
        previous = (alpha, rgb, keep, edit)
    assert report["transition"]["support_xor"] > 0
    rgb, alpha, _ = p.evaluate(0, 10, keep, edit, u, u, old, old, old, False)
    assert np.array_equal(rgb, keep) and not alpha.any()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "mock.png"
        h = p.save(target, rgb)
        assert p.save(target, rgb) == h
        target.write_bytes(b"interrupted PNG")
        try:
            p.load(target, h)
        except ValueError:
            pass
        else:
            raise AssertionError("Corrupt output accepted")
        try:
            p.run(Path(tmp), "ego_right_1")
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong experimental branch accepted")


def evidence(base):
    def load(folder, field, mask=False, small=True):
        path = folder / (field + ".png")
        return p.load(path, p.sha(path), mask, small)
    ref = load(base, "peek_a9_speed_base_recam_119", small=False)
    fresh = load(base, "peek_a9_speed_recam_119", small=False)
    folder = base / "owner_a9/raw119"
    before, after = (load(folder, name, True) for name in ("base_owner", "owner"))
    old, new = (load(folder, name) for name in ("base", "native"))
    out, alpha, report = p.evaluate(119, 10, ref, fresh, before, after, old, new, new, True)
    assert report["pedestrian"]["recam_changed"] > 0 and report["pedestrian"]["protected_changed"] == 0
    assert np.array_equal(out[alpha == 0], ref[alpha == 0])
    controls = []
    for folder in sorted((base / "owner").glob("raw???")):
        before, after = (load(folder, name, True) for name in ("base_owner", "owner"))
        old, new, condition = (load(base / "evidence", f"{folder.name}_{name}")
                               for name in ("base", "native", "candidate"))
        weight, core, stable, shadow, _ = p.field(8, before, after, old, new, condition, True)
        assert np.all(weight[core] == 255) and not np.any(weight[stable])
        controls.append([folder.name, int(core.sum()), int((weight>0).sum()), int(shadow.sum())])
    print(json.dumps(dict(a9_raw119=report, a7_support_only=controls)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    synthetic()
    if args.evidence:
        evidence(args.evidence)
    print("PASS")
