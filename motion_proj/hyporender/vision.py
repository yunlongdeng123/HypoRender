"""Straight-road scene-065 control using native RGB and ego speed only.

Reuse the StreetWorld downstream SSDLite checkpoint and vehicle filters.
Each view is processed separately. Only the front view controls longitudinal
motion. Side detections are reported for inspection. No trajectory, render
labels, world state, or future observations are passed to the detector.
"""

import hashlib
import math
from numbers import Real
from pathlib import Path

import numpy as np


_MODEL_SHA = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
_CAMERAS = ("front_left", "front", "front_right")
_H, _W = 320, 480
# Native front calibration, in the edge coordinates of torchvision boxes.
_FX, _CX, _CY = 520.4241797641531, 238.7396659686761, 164.7820733626279
_WIDTH_PRIOR_M = 1.9
_STOP_RANGE_M = 5.5
_HEADWAY_S = 2.1
_CRUISE_MPS = 28.0 / 3.6


def _load_detector(weights):
    # Check before importing torch or allocating the network. Both weight
    # arguments must be None to disable downloading a pretrained backbone.
    with Path(weights).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != _MODEL_SHA:
            raise ValueError("Unexpected SSDLite checkpoint SHA-256")
        stream.seek(0)
        import torch
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large

        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            net = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        state = torch.load(stream, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        net.eval()

    @torch.inference_mode()
    def detect(rgb):
        # The native renderer already returns RGB. Copy even for read-only
        # arrays so torch never acquires a writable alias to a shared frame.
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
        result = net([image])[0]
        return zip(result["labels"].tolist(), result["scores"].tolist(), result["boxes"].tolist())

    return detect


class VisualFollower:
    """Stateless proportional speed control for a straight simulated lane.

    The range proxy assumes a nominal car width. It is optical range, not
    bumper clearance. With no qualifying detection the controller cruises.
    """

    def __init__(self, weights: Path):
        self._detect = _load_detector(weights)
        self.model_hash = _MODEL_SHA

    def act(self, images, speed_mps):
        if isinstance(speed_mps, bool) or not isinstance(speed_mps, Real):
            raise ValueError("Expected scalar speed in m/s")
        speed = float(speed_mps)
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("Expected finite nonnegative speed")
        if set(images) != set(_CAMERAS):
            raise ValueError("Expected only the three native RGB cameras")
        for camera in _CAMERAS:
            image = images[camera]
            if not (isinstance(image, np.ndarray) and image.dtype == np.uint8
                    and image.shape == (_H, _W, 3)):
                raise ValueError(f"Expected {_H}x{_W}x3 uint8 RGB for {camera}")

        counts = dict.fromkeys(_CAMERAS, 0)
        candidates = []
        for camera in _CAMERAS:
            for label, score, box in self._detect(images[camera]):
                if not all(map(math.isfinite, [score, *box])):
                    raise ValueError("Non-finite SSD output")
                if label not in (3, 6, 8) or score < .30:
                    continue
                x1, y1, x2, y2 = box
                if not (0 <= x1 < x2 <= _W and 0 <= y1 < y2 <= _H):
                    continue
                counts[camera] += 1
                if camera == "front" and x1 <= _CX <= x2 and y2 > _CY:
                    candidates.append(dict(xyxy=box, score=score, class_id=label))

        # Prefer the lowest visible vehicle crossing the front optical axis.
        lead = max(candidates, default=None, key=lambda d: (d["xyxy"][3], d["score"]))
        target, distance = _CRUISE_MPS, None
        if lead is not None:
            left, _, right, _ = lead["xyxy"]
            distance = _FX * _WIDTH_PRIOR_M / (right - left)
            target = min(target, max(0., (distance - _STOP_RANGE_M) / _HEADWAY_S))
        # Unit proportional gain (1/s), limited by the external controller.
        acceleration = max(-4.5, min(2.5, target - speed))
        return dict(acceleration=acceleration, steering=0.,
                    diagnostics=dict(camera_counts=counts, lead=lead,
                                     range_proxy_m=distance, target_speed_mps=target))
