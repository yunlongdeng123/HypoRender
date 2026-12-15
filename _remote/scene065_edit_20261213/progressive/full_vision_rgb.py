"""Isolated CPU SSDLite perception. Stdin is three concatenated RGB8 arrays.

The process accepts no scenario labels, poses, commands, odometry, or clocks.
COCO weights are required locally and are never downloaded by this program.
"""
import hashlib
import json
import math
import os
from statistics import median
import sys
from pathlib import Path
import numpy as np

MODEL_SHA = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def reply(**kwargs):
    print(json.dumps(kwargs, allow_nan=False, separators=(",", ":")), flush=True)


class Follow:
    """Image-only target speed. No feedback of measured speed or simulator state."""
    def __init__(self):
        self.ranges = []
        self.missing = 0

    def act(self, detections):
        # Fixed 35K front K, metric width and bumper prior from StreetWorld's
        # monocular queue driver. No identity, depth or dynamic extrinsics.
        cx, fx = 238.2396659686761, 520.4241797641531
        extents = {1:(0,0,480,320), 3:(144,108,336,236), 4:(192,144,288,208), 5:(208,152,272,200)}
        nearby = set()
        candidates = {}
        for k, _, score, x, y, right, b in detections:
            w, h = right-x, b-y
            if k in (0, 2):
                if w >= 192 and b >= 246 and y > 110:
                    nearby.add(k)
                continue
            x0,y0,x1,y1 = extents[k]
            if min(x-x0,y-y0,x1-right,y1-b) < 2.0:
                continue
            if (abs(.5*(x+right)-cx) > .43*w or w < 10 or not .82 < w/h < 2.4
                    or b < 169 or y < 115 or h < 6):
                continue
            if k not in candidates or score > candidates[k][0]:
                candidates[k] = (score, w, [x,y,right,b])
        width = median([v[1] for v in candidates.values()]) if candidates else None
        pick = min(candidates.values(), key=lambda a: abs(a[1]-width)) if candidates else None
        self.missing = 0 if width is not None else self.missing+1
        if width is not None:
            self.ranges.append(fx*1.90/width-2.48)
            self.ranges = self.ranges[-3:]
        gap = median(self.ranges) if self.ranges and self.missing <= 2 else None
        room = max(0., gap-3.6-(.40 if nearby else 0.)) if gap is not None else 0.
        speed = min(10., .62*room, math.sqrt(2*1.35*room))
        return dict(target_mps=speed, reason="degraded_stop" if gap is None else
                    "short_memory" if self.missing else "follow",
                    monocular_gap_m=gap, width_px=width, detected_box=pick[2] if pick else None,
                    misses=self.missing, nearby_side_views=sorted(nearby))


def server():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    import torch
    import torchvision
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = Path(torch.hub.get_dir())/"checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    assert digest(path.read_bytes()) == MODEL_SHA
    net = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=91)
    net.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True), strict=True)
    net.eval()
    reply(weights=MODEL_SHA, torch=torch.__version__, torchvision=torchvision.__version__,
          script=digest(Path(__file__).read_bytes()))
    agent = Follow()
    with torch.inference_mode():
        while True:
            data = sys.stdin.buffer.read(3*320*480*3)
            if not data:
                return
            images = np.frombuffer(data, np.uint8).reshape(3, 320, 480, 3)
            rectangles = [(144, 108, 336, 236), (192, 144, 288, 208), (208, 152, 272, 200)]
            crops = [*images, *(images[1, t:b, l:r] for l,t,r,b in rectangles)]
            inputs = [torch.from_numpy(a.copy()).permute(2, 0, 1).float()/255. for a in crops]
            output = net(inputs)
            found = []
            for k, result in enumerate(output):
                for label, score, box in zip(result["labels"].numpy(), result["scores"].numpy(), result["boxes"].numpy()):
                    if score < .30 or label not in (3, 6, 8):
                        continue
                    if k >= 3:
                        l,t,_,_ = rectangles[k-3]
                        box = box+np.array([l,t,l,t])
                    found.append([k, int(label), float(score), *box.tolist()])
            reply(rgb=[digest(im.tobytes()) for im in images], detections=found, policy=agent.act(found))


if __name__ == "__main__":
    server()
