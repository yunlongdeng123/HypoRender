"""CPU regression checks for the optional A7 anchor transfer. No real Qwen calls."""
import json

import cv2
import numpy as np

import transfer as t


def camera(x):
    K = np.array([[485.,0.,239.5],[0.,485.,159.5],[0.,0.,1.]])
    T = np.array([[0.,0.,1.,x],[-1.,0.,0.,0.],[0.,-1.,0.,1.8],[0.,0.,0.,1.]])
    return K, T


def geometry():
    K, T = camera(3.)
    road = dict(height=np.zeros((240,350),"f"),origin=np.array([8.,-8.]),step=.05)
    y, x = np.mgrid[150:280,240:425]
    xyz, valid, measured = t.ground(K,T,road,x,y)
    assert not valid[y < 160].any() and (measured & valid).any() and (~measured & valid).any()
    uv, inside = t.project(xyz,K,T)
    assert inside[valid].all()
    np.testing.assert_allclose(uv[valid],np.dstack((x,y))[valid],atol=1e-5,rtol=0)
    _, earlier = camera(1.)
    uv, _ = t.project(xyz,K,earlier)
    r = valid & (y > 187)
    expected = K[0,2] + (x-K[0,2])*(xyz[...,0]-T[0,3]) / np.maximum(1.e-6, xyz[...,0]-earlier[0,3])
    np.testing.assert_allclose(uv[...,0][r], expected[r], atol=2e-5,rtol=0)
    assert t.neighbors(10,[0,20]) == [(0,.5),(20,.5)]
    assert t.neighbors(20,[0,20]) == [(20,1.)]
    assert t.neighbors(0,[7]) == [(7,1.)]
    return road


def sequence(road):
    ids = [0,20,40,50,60,70,80,103,119,150,198]
    anchors = {}
    for i in ids:
        K, T = camera(i*.021)
        anchors[i] = dict(K=K,T=T,clean=np.full((320,480,3),[84.,80.,83.],"f"))
    was = np.zeros((320,480),bool)
    was[190:270,322:449] = True
    owner = np.zeros(was.shape,"uint8")
    owner[185:224,356:388] = 10
    w = np.ones(was.shape,"f")
    w[owner == 10] = .08
    w[221:224,331:352] = .63
    w[243:247,391:412] = 0.
    protected = w < .99
    previous, rows = None, []
    for i in range(199):
        K, T = camera(i*.021)
        row = dict(raw=i,K=K,camera=T,source={"8":{"n":int(was.sum())}})
        static = np.full((320,480,3), [84,80,83], "uint8")
        static[was] = [18+10*(i%2),20,23]
        static[241:267,305:322] = 20  # linked contact shadow to the left
        static[249:251,435:461] = 188  # lane paint
        static[282:287,300:312] = 15  # detached dark surface
        native = static.copy()
        native[owner == 10] = [23,27,35]
        native[221:224,331:352] = [21,26,32]
        layers = dict(static_alpha=np.ones_like(w), static_visible=w,
                      rgb_linear=native.astype("f")/255, alpha=np.ones_like(w))
        previous, stats = t.transfer(row,native,was,owner,layers,static,road,anchors,previous)
        result = previous["candidate"]
        assert np.array_equal(result[protected],native[protected])
        assert np.array_equal(result[:180],native[:180])
        assert np.all(result[249:251,435:461] == 188)
        assert np.all(result[282:287,300:312] == 15)
        assert np.min(result[247:261,312:321]) > 65
        assert stats["core_uncovered"] < .02*stats["core_pixels"]
        assert stats["candidate_dark"] < .01*stats["native_dark"]
        assert stats["route"] == ("anchor" if i in ids else "reprojected")
        assert not stats["protected_changes"] and not stats["outside_support_changes"]
        assert np.isclose(sum(p["weight"] for p in stats["anchors"]),1.)
        rows.append(dict(raw=i,**stats))
    summary = t.summarize(rows)
    assert summary["temporal"]["pairs"] == 198
    assert summary["temporal"]["native_mae"] > summary["temporal"]["candidate_mae"]
    row["source"]["8"]["n"] = 0
    same, stats = t.transfer(row,native,was,owner,None,None,road,anchors,None)
    assert np.array_equal(same["candidate"],native) and not stats["anchors"]
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cv2.setNumThreads(1)
    print(json.dumps(dict(synthetic=True,frames=199,qwen_calls=0,summary=sequence(geometry()))))
