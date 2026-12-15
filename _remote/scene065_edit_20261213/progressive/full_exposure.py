"""Offline, non-destructive Qwen brightness probe. No files are read by the sampler."""
import sys
import cv2
import numpy as np
from full_clip_audit import channel, motion, processed, tracks, morphology, ROI
from tri_observation import read, png, sha, require, MODEL, NATIVE
from tri_run import HERE, CAM, immutable
from lateral_eval import baseline, rgb


def measure(case, cam):
    require(case in ("right10","right025") and cam in CAM, "Bad stream")
    root = HERE / ("full_" + case + "_01")
    src = root / "source" / case / cam / "clip.json"
    top = read(src)
    require(top["stage"]=="clip" and top["verified"] and top["checkpoint"]==MODEL
            and top["case"]==case and top["camera"]==cam, "Clip binding")
    table = read(root / "tri" / cam / "conditions.json")
    original = read(root/"native"/case/cam/"complete.json", table["native"])
    truth, _, proof = baseline(cam, 0)
    cv2.setNumThreads(1)
    frames, masks, means, offsets = {}, {}, {}, {}
    for row in top["rows"]:
        i = row["raw"]
        ref = truth["rows"][i]
        require(i==ref["raw"] and not row["same_pose"], "Clock")
        folder = root/"native"/case/cam/("raw%03d"%i)
        receipt = read(folder/"receipt.json",row["receipt_sha256"])
        require(receipt==original["rows"][i], "Owner record")
        owner = png(folder/"owner.png",receipt["files"]["owner.png"],True,NATIVE)
        static = (processed(owner,True)==0).astype("uint8")
        inner = cv2.erode(static, np.ones((9,9),"uint8"))
        inner[:4] = inner[-4:] = inner[:, :4] = inner[:, -4:] = 0
        dist = cv2.distanceTransform(static,cv2.DIST_L2,5)
        masks[i] = np.clip((dist-3)/5, 0., 1.)
        source = channel(row["source"],i)
        cond = channel(table["frames"][i],i)
        frames[i] = dict(source=source, condition=cond, static=inner.astype(bool))
        # Discard all spatial information in the real exposure.
        reference = float(rgb(ref["source"]).mean())
        offsets[i] = float(source.mean())-reference
        means[i] = dict(source=round(float(source.mean()),4), photo=round(reference,4),
                        condition=round(float(cond.mean()),4))
    require(list(frames)==list(range(48,65)), "Not a complete clip")
    diffs = np.array(list(offsets.values()))
    residuals = diffs - np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(diffs,(2,2),mode="edge"),5),axis=1)
    sigma = float(np.median(np.abs(residuals-np.median(residuals)))*1.4826)
    limit = max(4.,4.*sigma)
    changed, pairs, poles = [], {}, {}
    for (i, frame), delta in zip(frames.items(), residuals):
        value = float(delta) if abs(delta)>limit else 0.
        src_rgb = frame["source"]
        applied = value * masks[i][:,:,None]
        test = np.rint(np.clip(src_rgb.astype(np.float32) - applied,0,255)).astype("uint8")
        diff = np.any(test != src_rgb,axis=-1)
        require(not diff[masks[i]==0].any(), "Foreground changed")
        if value:changed.append(i)
        frame["candidate"] = test
        means[i].update(delta=round(value,4), candidate=round(float(test.mean()),4),
                        changed=int(diff.sum()))
        if cam=="front_left" and 54<=i<=58:
            expected = ROI[i]+(-61 if case=="right10" else -10)
            poles[i] = {}
            for k in ("condition","source","candidate"):
                stat=morphology(tracks(frame[k], max(65,expected)))
                poles[i][k]={z:stat[z] for z in ("reliable","x_px","step_px")}
        if i>48:pairs[i] = motion(frames[i-1],frame)
    score = {}
    for key in ("condition","source","candidate"):
        errors=[x[key]["mean"] for x in pairs.values()]
        score[key]=dict(median_mae=round(float(np.median(errors)),4),
                        peak_mae=max(errors),peak_raw=49+int(np.argmax(errors)))
    result=dict(verified=True, case=case, camera=cam, checkpoint=MODEL,
        code=sha(__file__), motion_code=sha(HERE/"full_clip_audit.py"),
        native=table["native"],clip=sha(src),exposure_reference=proof,
        method="Five-frame median of mean RGB offset to logged exposure. Change only residuals above max(4, 4 robust sigma). Scalar static-only correction, with 3 to 8 px object guard.",
        phase="CPU probe only, not applied to the official ReCam inputs", visual_acceptance=None,
        seconds_lookahead=.2, segment_for_MAD=[48,64], limit=round(limit,5),
        changed_raw=changed, means=means, pairs=pairs, summary=score, poles=poles)
    immutable(root/"display"/("exposure_"+cam+".json"), result)
    print(case,cam,changed,score,flush=True)


if __name__=="__main__":
    measure(*sys.argv[1:])
