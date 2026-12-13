"""Offline image-level diagnostics on the remote CPU. No new images are produced."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from scene import read, sha, save, SHA

ROOT = HERE / "sequence"
CHECKS = HERE / "checks"


def group(names):
    path = ROOT / "_".join(names) / "complete.json"
    receipt = read(path)
    assert receipt["checkpoint"]==SHA and not receipt["probe"]
    assert [r["raw"] for r in receipt["rows"]]==list(range(199))
    rows = {}
    for key in names:
        previous = None
        temporal = []
        center = {}
        counts = []
        signatures = []
        for i, row in enumerate(receipt["rows"]):
            item = row["outputs"][key]
            png = ROOT / key / ("raw%03d.png"%i)
            assert sha(png)==item["sha256"]
            with Image.open(png) as im:
                arr = np.array(im,dtype=np.int16)
            assert arr.shape==(320,480,3)
            if i:
                step = abs(arr-previous)
                temporal.append(float(step.mean()))
                if 99 <= i <= 108:
                    center[str(i)] = float(step[178:313,170:310].mean())
            previous = arr
            counts.append(item["a9_pixels"])
            signatures.append(item["sha256"])
        rows[key] = dict(owner=counts,temporal=temporal,signatures=signatures,center=center)
    return rows


def check():
    a = group(["log","slow4","fast4"])
    b = group(["replay_brake","idm_base","idm_brake"])
    all_cases = dict(a,**b)
    report = {}
    for name, data in all_cases.items():
        temporal = np.array(data["temporal"])
        assert len(temporal)==198 and np.isfinite(temporal).all()
        # Use the exact pre-encoding native RGB, excluding title bars or videos.
        report[name] = dict(a9_owner_pixels=data["owner"], center_mae=data["center"], step_mae=temporal.round(5).tolist(),
                            largest_step_raw=int(temporal.argmax())+1,
                            largest_step_mae=float(temporal.max()),
                            raw103_mae=float(temporal[102]))
    same = []
    for i in range(199):
        if i<=10 or i>=108:
            assert len({v["signatures"][i] for v in a.values()})==1
            same.append(i)
        if i<=10:
            assert len({v["signatures"][i] for v in all_cases.values()})==1
    intervals = [i for i in range(11,108) if
                 a["slow4"]["owner"][i] < a["log"]["owner"][i] < a["fast4"]["owner"][i]]
    assert all(i in intervals for i in (62,70,80,85))
    probes = read(HERE / "probe/log_slow4_fast4/complete.json")
    assert probes["probe"] and probes["checkpoint"] == SHA and len(probes["rows"])==12
    repeats = []
    for r in probes["rows"]:
        i=r["raw"]
        if 10<i<108:
            for name in ("slow4","fast4"):
                # Compression may differ. Compare decoded RGB after a cold reload.
                filename = "raw%03d.png" % i
                first, second = [p/name/filename for p in (HERE / "probe", ROOT)]
                assert sha(first)==r["outputs"][name]["sha256"]
                with Image.open(first) as x, Image.open(second) as y:
                    assert np.array_equal(np.asarray(x), np.asarray(y)),(i,name)
                repeats.append((i,name))
    out = dict(checkpoint=SHA, verified=True, cases=report, source=sha(__file__),
               native_samples=6*199, center_xyxy_exclusive=[170,178,310,313], identical_speed_frames=len(same), common_prefix=[0,10],
               ordered_area_raw=intervals, changed_range=[11,107], cold_rgb_equal=repeats,
               unedited_probe_raw=[r["raw"] for r in probes["rows"]],
               probe_max_mae=max(r["calibration"]["mae"] for r in probes["rows"]),
               probe_maximum=max(r["calibration"]["maximum"] for r in probes["rows"]))
    save(CHECKS/"replay.json",out)
    print("standalone replay",len(intervals),"/97 ordered",len(repeats),"identical repeats")
    for key, data in report.items():
        print(key,data["a9_owner_pixels"][80],data["largest_step_raw"],data["largest_step_mae"],data["raw103_mae"])


if __name__=="__main__":
    assert __debug__
    check()
