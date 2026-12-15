"""R04 motion-compensated checks on the signed 17-frame segment, CPU only."""
import sys
from pathlib import Path

import cv2
import numpy as np

from lateral_assess import tracks, morphology, ROI
from tri_audit import processed
from tri_observation import read, require, digest, png, sha, MODEL, NATIVE
from tri_run import HERE, CAM, immutable


def channel(d, i):
    result = png(d["path"], d["sha256"])
    require(d["rgb_sha256"] == digest(result.tobytes()), "RGB mismatch at raw%03d" % i)
    return result


def motion(prior, current):
    # Estimate both directions on the unmodified target only. The same
    # correspondence and independent validity tests apply to every variant.
    def gray(f):
        return cv2.cvtColor(f["condition"], cv2.COLOR_RGB2GRAY)
    def flow(a, b):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return dis.calc(gray(a), gray(b), None)
    bw = flow(current, prior)
    fb = flow(prior, current)
    xy = np.indices(bw.shape[:2], dtype=np.float32)[::-1].transpose(1, 2, 0) + bw
    def warp(a):
        return cv2.remap(a, xy, None, cv2.INTER_LINEAR)
    mask = current["static"] & (warp(prior["static"].astype(np.float32)) > .999)
    mask &= np.linalg.norm(bw + warp(fb), axis=2) <= 1.
    # No photometric exclusion. In particular don't drop a difficult edge
    # because its measured residual would be large.
    require(int(mask.sum()) > 10000, "Little static support")
    row = dict(valid=int(mask.sum()))
    for key in current:
        if key == "static":
            continue
        diff = np.abs(current[key].astype(np.float32) - warp(prior[key].astype(np.float32)))
        residual = diff.mean(axis=2)[mask]
        row[key] = dict(mean=round(float(residual.mean()), 5),
                        p95=round(float(np.percentile(residual, 95)), 5))
    return row


def check(case, cam, phase):
    require(case in ("right10", "right025") and cam in CAM and phase in ("clip", "release"), "Protocol")
    root = HERE / ("full_" + case + "_01")
    native = root / "native" / case / cam
    tri = root / "tri" / cam
    src = root / "source" / case / cam / "clip.json"
    top = read(root / "complete.json")
    require(top["verified"] and top["case"] == case and top["checkpoint"] == MODEL, "Native identity")
    original = read(native / "complete.json", top["receipts"][cam])["rows"]
    cond = read(tri / "conditions.json")
    packet = read(src)
    require(packet["verified"] and packet["case"] == cond["case"] == case and
            packet["checkpoint"] == cond["checkpoint"] == MODEL and packet["camera"] == cond["camera"] == cam
            and cond["native"] == top["receipts"][cam] and packet["stage"] == "clip" and
            [r["raw"] for r in packet["rows"]] == list(range(48, 65)), "Camera/time mismatch")
    variants = {}
    evidence = dict(native=top["receipts"][cam], condition=sha(tri / "conditions.json"), clip=sha(src))
    if phase == "release":
        require(read(root / "turbo/clip.json")["cameras"][cam]["sha256"] == sha(src), "Released clip changed")
        output = root / "outputs" / case / (cam + ".json")
        stream = read(tri / "stream.json")
        variants["raw"] = read(output, stream["joined_sha256"])["rows"]
        evidence["raw"] = sha(output)
        corrected = root / "tri/align04"
        if (corrected / "audit.json").exists():
            evidence["aligned"] = read(corrected / "audit.json")["aligned"][cam]
            variants["aligned"] = read(corrected / cam / "frames.json", evidence["aligned"])["rows"]
    cv2.setNumThreads(1)
    table, poles = {}, {}
    protected = 0
    last = None
    for r in packet["rows"]:
        i = r["raw"]
        folder = native / ("raw%03d" % i)
        receipt = read(folder / "receipt.json", r["receipt_sha256"])
        require(receipt == original[i] and r["prediction"] and not r["same_pose"], "Wrong native binding")
        q = r["quality"]
        require(q["protected_changed"] == q["zero_weight_changed"] == 0 and
                q["condition_rgb_sha256"] == cond["frames"][i]["rgb_sha256"], "Layer drift")
        protected += q["protected"]
        owner = png(folder / "owner.png", receipt["files"]["owner.png"], True, NATIVE)
        require(np.count_nonzero(owner) == q["protected"], "Object mask changed")
        static = cv2.erode((processed(owner, True) == 0).astype("uint8"), np.ones((9, 9), "uint8"))
        static[:4] = static[-4:] = static[:, :4] = static[:, -4:] = 0
        frame = dict(static=static.astype(bool), source=channel(r["source"], i),
                     condition=channel(cond["frames"][i], i))
        for k, rows in variants.items():
            frame[k] = png(rows[i]["path"], rows[i]["sha256"])
        if cam == "front_left" and 54 <= i <= 58:
            prior = ROI[i] + (-61 if case == "right10" else -10)
            stats = {}
            for k, picture in frame.items():
                if k == "static":
                    continue
                data = morphology(tracks(picture, max(65, prior)))
                stats[k] = {v:data[v] for v in ("x_px", "step_px", "coverage", "reliable", "gap_px")}
            poles[str(i)] = stats
        if last is not None:
            table[str(i)] = motion(last, frame)
        last = frame
    summaries = {}
    for k in ["source", "condition", *variants]:
        values = {i:v[k]["mean"] for i,v in table.items()}
        errors = [abs(d[k]["x_px"] - d["condition"]["x_px"]) for d in poles.values()
                  if d[k]["reliable"] and d["condition"]["reliable"]]
        summaries[k] = dict(median_mae=round(float(np.median(list(values.values()))), 4),
                            peak_mae=max(values.values()), peak_raw=int(max(values, key=values.get)),
                            pole_pairs=len(errors), pole_max_px=round(max(errors), 4) if errors else None)
    result = dict(case=case, camera=cam, phase=phase, checkpoint=MODEL, proof=evidence, code=sha(__file__),
        raws=[48, 64], protected=protected, protected_changed=0, pairs=table, poles=poles, summary=summaries,
        verified=True, visual_acceptance=None,
        scope="Static interior. Correspondences use DIS on native 35K RGB and forward-backward error <=1 px. "
              "RGB MAE in 8-bit levels. Native warp bias and added detail can both raise the residual.")
    immutable(root / "display" / ("motion_" + phase + "_" + cam + ".json"), result)
    print(case, cam, phase, protected, summaries, flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:])
