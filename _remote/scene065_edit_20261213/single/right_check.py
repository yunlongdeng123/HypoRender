"""CPU synthetic regression for cross-sensor support and native-only frames."""
import json
import cv2
import numpy as np

import right as r


def test():
    shape = (320,480)
    K = np.array([[485.,0.,239.5],[0.,485.,159.5],[0.,0.,1.]])
    front = np.array([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,1.8],[0.,0.,0.,1.]])
    a = np.deg2rad(-50.)
    turn = np.eye(4)
    turn[:2,:2] = [[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
    right = turn@front
    right[1,3] -= .10
    road = dict(origin=np.array([4.,-10.]),step=.04,height=np.zeros((350,410),"f"))
    allow = np.ones(shape,"f")
    allow[222:229,:] = 0.
    anchors = {i:dict(K=K,T=front,exposure=i*.02,clean=np.full((*shape,3),85.,"f"),
                      safe=allow) for i in (80,103,119,150,198)}
    assert dict(r.clock_pairs(119*.02,anchors)) == {119:1.}
    assert len(r.clock_pairs(119*.02+.001,anchors)) == 2
    was = np.zeros(shape,bool)
    was[184:262,:40] = True
    owner = np.zeros(shape,"uint8")
    owner[212:222,:8] = 10
    w = np.ones(shape,"f")
    w[owner == 10] = .14
    w[243:251,10:17] = .79
    native = np.full((*shape,3),84,"uint8")
    native[was] = [19,16,17]
    layers = dict(alpha=np.ones(shape,"f"),static_visible=w,static_alpha=np.ones(shape,"f"),
                  rgb_linear=native.astype("f")/255)
    previous, reports = None,[]
    for i in range(199):
        base = native.copy()
        if 88 <= i < 91:
            base[205,0] = 18
        if i >= 91:
            base[was] = 205
            base[211:214] = native[211:214]
        changed = np.any(base != native,axis=2)
        use = i >= 91
        row = dict(raw=i,K=K,camera=right,exposure=i*.02+.001,
                   changed=int(changed.sum()),source={"8":{"n":int(was.sum()) if use else 0}})
        previous,stats = r.repair(row,base,native,was if use else np.zeros_like(was),owner,
                                    layers if use else None,native,road,anchors,previous)
        actual = np.any(previous["candidate"] != native,axis=-1)
        if use:
            assert not (actual & ((owner != 0) | (w < .99) | ~was | ~changed)).any()
            assert 0 < stats["changed_pixels"] <= stats["front_visible"] < stats["front_projected"]
            assert stats["front_projected"] < stats["in_road_tile"] < stats["target_safe"]
            assert not actual[:,37:].any()
        else:
            assert not actual.any()
        reports.append(dict(raw=i,**stats))
    doc = r.report(reports)
    assert doc["native_changed_frames"] == 111 and doc["candidate_changed_frames"] == 108
    assert doc["no_dominant_changed_raw"] == [88,89,90] and doc["temporal"]["pairs"] == 107
    assert doc["outside_projection_changes"] == doc["unchanged_input_edits"] == 0
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cv2.setNumThreads(1)
    print(json.dumps(dict(synthetic=True,frames=199,qwen_calls=0,summary=test())))
