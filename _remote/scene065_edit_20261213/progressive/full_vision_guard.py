"""Alternative RGB-only target association. Does not consume poses or object masks.

Replay mode only measures observed image associations on frozen input. It cannot
establish the effect of different actions on future observations.
"""
import math
import statistics
import json
import sys
from pathlib import Path


class Nearest:
    def __init__(self):
        self.misses = 0
        self.ranges = []

    def act(self, detections):
        cx, fx = 238.2396659686761, 520.4241797641531
        extents = {1:(0,0,480,320), 3:(144,108,336,236), 4:(192,144,288,208), 5:(208,152,272,200)}
        nearby = set()
        usable = []
        for k, _, score, x, y, right, b in detections:
            width, height = right-x, b-y
            if k in (0, 2):
                if width >= 192 and b >= 246 and y > 110:
                    nearby.add(k)
                continue
            x0, y0, x1, y1 = extents[k]
            if min(x-x0, y-y0, x1-right) < 2 or (k != 1 and y1-b < 2):
                continue
            if (abs(.5*(x+right)-cx) > .43*width or width < 10 or not .82 < width/height < 2.4
                    or b < 169 or y < 115 or height < 6):
                continue
            usable.append((b, score, width, [x, y, right, b]))
        # Lower tyre contact on a common lane is evidence of proximity. Repeated
        # detections of a more distant car must not outweigh that observation.
        pick = None
        if usable:
            bottom = max(q[0] for q in usable)
            pick = max((q for q in usable if q[0] >= bottom-3.), key=lambda q:q[1])
        self.misses = 0 if pick else self.misses+1
        if pick:
            self.ranges = (self.ranges+[fx*1.90/pick[2]-2.48])[-3:]
        gap = statistics.median(self.ranges) if self.ranges and self.misses <= 2 else None
        room = max(0., gap-3.6-(.40 if nearby else 0.)) if gap is not None else 0.
        same_law = min(10., .62*room, math.sqrt(2*1.35*room))
        return dict(target_mps=same_law, reason="degraded_stop" if gap is None else
                    "short_memory" if self.misses else "follow",
                    monocular_gap_m=gap, width_px=pick[2] if pick else None,
                    detected_box=pick[3] if pick else None,
                    misses=self.misses, nearby_side_views=sorted(nearby))


class TimeBuffer(Nearest):
    def act(self, detections):
        row = super().act(detections)
        gap = row["monocular_gap_m"]
        room = max(0., gap-3.6-(.40 if row["nearby_side_views"] else 0.)) if gap is not None else 0.
        # One second for acquisition and actuation. Same envelope for all delays.
        a, tau = 1.25, 1.
        row["target_mps"] = min(10., .62*room, math.sqrt(2*a*room+(a*tau)**2)-a*tau)
        return row


def compare(root, n):
    from full_vision_assess import overlap, stats, cpu, digest, read, sha, first
    out = dict(method="nearby bottom before repeated crop consensus", samples=n,
        decisions="frozen RGB replay up to first-contact-safe prefix; no changed dynamics",
        script=sha(__file__), streams={})
    for d in (0, 3, 6):
        rows = [read(root/"brake"/str(d)/f"raw{i:03}.json") for i in range(n)]
        nearest = Nearest()
        result = dict(summary_sha=digest(rows))
        methods = {"original": [], "nearest": []}
        for i in range(d, n):
            rec = rows[i]["received"]
            ref = rows[i-d]["observation"]
            assert rec["input_raw"] == i-d and rec["rgb"] == ref["rgb"]
            for key, action in (("original", rec["policy"]), ("nearest", nearest.act(rec["detections"]))):
                post = overlap(action["detected_box"], ref["audit_only_a9_front_bbox"])
                methods[key].append((i-d, post, action["target_mps"]))
        for key, a in methods.items():
            result[key] = dict(n=len(a), iou=stats([z[1] for z in a]),
                failed_image_raw=[z[0] for z in a if z[1]<.18])
        result["first_target_difference_command_raw"] = first(
            [False]*d+[abs(a[2]-b[2])>1e-9 for a,b in zip(*methods.values())])
        out["streams"][str(d)] = result
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    compare(Path(__file__).resolve().parent, 75)
