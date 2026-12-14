"""Validate a single camera without loading models or other cameras."""
import hashlib
import json
import resource
import sys
import time

import cv2
import numpy as np
from cpu_backend import Backend, SOURCE
from scene import NAMES


def check(k):
    cv2.setNumThreads(1)
    t = time.monotonic()
    cam = Backend(k)
    loaded = time.monotonic()
    identity = np.eye(4)
    ref = cam.render(identity, {}, set())
    h = hashlib.sha256(ref["rgb"].tobytes()).hexdigest()
    shadow = cam.last_shadow.copy()
    target = cv2.imread(str(SOURCE))[:, k*480:(k+1)*480, ::-1]
    error = np.abs(ref["rgb"].astype("i") - target)
    p999 = np.percentile(error, 99.9)
    assert error.mean() < .01 and p999 <= 1, (error.mean(), p999)
    tag = NAMES['a9' if k == 1 else 'a3']
    motion = np.eye(4)
    motion[0, 3] = 1
    moved = cam.render(identity, {tag: motion}, set())
    shadow_delta = float(abs(cam.last_shadow-shadow).max())
    removed = cam.render(identity, {}, {tag})
    restored = cam.render(identity, {}, set())
    assert np.array_equal(cam.last_shadow, shadow)
    assert all(np.array_equal(v, restored[key]) for key,v in ref.items())
    assert h == hashlib.sha256(restored["rgb"].tobytes()).hexdigest()
    if k == 1:
        assert (ref["owner"] == tag).any() and not (removed["owner"] == tag).any()
        assert not np.array_equal(ref["rgb"], moved["rgb"]) and shadow_delta > 0
    return dict(camera=k, load_s=loaded-t, four_renders_s=time.monotonic()-loaded,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mae=float(error.mean()), p999=float(p999), maximum=int(error.max()),
                test_owner=tag, owner_pixels=[int((frame["owner"]==tag).sum()) for frame in (ref,moved,removed)],
                max_receiver_delta=shadow_delta, rgb_sha=h, restored=True)


if __name__ == "__main__":
    print(json.dumps(check(int(sys.argv[1]))))
