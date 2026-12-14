"""Extend the original 35K dominant-owner probe to the two image boundaries."""

import numpy as np
from PIL import Image

import tri_a3_audit as check
from tri_a3_audit import (CASE, CAMERAS, adapter, c, q, ref, capture, pixels, prep,
                          require, rgb8, s, surface)


def edge_support(cam, raw):
    """The owner disappears earlier than the front bumper in the static layer.

    In the 35K capture the last dark changed pixel inside the front ReCam crop
    occurs at raw112. Retain three additional samples for the fade. The right
    view first differs along the left edge at raw064, two exposures before the
    first dominant owner. Never change a physical roster based on pixel values.
    """
    return ((cam=="front" and 102<=raw<=115) or
            (cam=="front_right" and 64<=raw<=65))


def requested(cam, row):
    return bool(row["source"][str(adapter._catalog()["a3"])]["n"] or
                (row["changed"] and edge_support(cam,row["raw"])))


def ramp(cam, raw):
    if cam=="front":
        return float(surface.smooth((116.-raw)/5.))
    return float(surface.smooth((raw-63.)/5.))


def validated(entry,row,cam):
    """Audit the independent layer even when the renderer has zero dominant a3 pixels."""
    tag = adapter._catalog()["a3"]
    native,layers = ref.validate_layers(entry,row,tag)
    if layers is not None or not requested(cam,row):
        return native,layers
    require(row["source"][str(tag)]["n"]==0 and 0<=row["closure"]<1.e-5,
            "Unexpected boundary render")
    with np.load(entry/"layers.npz",allow_pickle=False) as data:
        layers = {key:data[key] for key in capture.STATIC if key!="depth"}
    for key,plane in layers.items():
        shape = (320,480) if key in ("alpha","static_alpha","static_visible") else (320,480,3)
        require(plane.dtype==np.float32 and plane.shape==shape and np.isfinite(plane).all(),
                "Invalid boundary layer "+key)
    total = layers["static_contribution"]+layers["other"]+layers["environment"]
    require(np.max(abs(total-layers["rgb_linear"]))<1.e-5 and
            np.array_equal(rgb8(layers["rgb_linear"]),native) and
            np.array_equal(rgb8(layers["static_rgb"]),pixels(entry/"static.png","RGB")) and
            0<=layers["alpha"].min()<=layers["alpha"].max()<1.0002 and
            layers["static_alpha"].max()<1.0002 and
            (layers["static_visible"]-layers["alpha"]).max()<1.e-5,"Broken boundary layer")
    c.visible_transfer(layers,np.zeros_like(total))
    return native,layers


def counts(table):
    tag = str(adapter._catalog()["a3"])
    counts = {}
    for cam, rows in table.items():
        active = [r for r in rows if requested(cam,r)]
        require(all(r["changed"] for r in active), "Unexpected no-op in visible frames")
        counts[cam] = dict(qwen=len(active), native=len(rows)-len(active),
            supplement=sum("layers.npz" not in r["files"] for r in active),
            edge_calls=sum(not r["source"][tag]["n"] for r in active),
            native_with_changed_rgb=sum(bool(r["changed"] and not requested(cam,r)) for r in rows))
    return counts


def composite(entry,row,cam,out,job):
    raw = row["raw"]
    if not edge_support(cam,raw) and ramp(cam,raw)==1.:
        return check.composite(entry,row,cam,out,job)
    tag = adapter._catalog()["a3"]
    native,layers = validated(entry,row,cam)
    require(layers is not None and job["raw"]==raw, "Ineligible edge prediction")
    binding = job["new_source_binding"]
    require(binding["camera"]==cam and binding["raw"]==raw and binding["timestamp"]==row["exposure"]
            and binding["static_rgb_sha256"]==q.pixel_sha(rgb8(layers["static_rgb"])),
            "Foreign edge prediction")
    full = check.proposal(out,job,layers)
    base,owner,old = [pixels(entry/k,mode) for k,mode in
                       (("base.png","RGB"),("owner.png","L"),("base_owner.png","L"))]
    static = layers["static_visible"]
    dynamic = (owner!=0) | (layers["alpha"]-static>.01) | (static<=0)
    blocked,radius = surface.support_geometry(raw,cam)
    edited,stats = surface.refine(base,native,full,blocked,radius,was=old==tag,dynamic=dynamic,
                                   edge=edge_support(cam,raw),confidence=ramp(cam,raw))
    changed = (edited!=native).any(axis=-1)
    require(not (changed & (dynamic | blocked)).any() and not stats["added_bright_pixels"]
            and np.array_equal(full[static<=0],native[static<=0]),"Edge correction leaked")
    target = prep.processed(Image.fromarray(edited))
    require(target.mode=="RGB" and target.size==(832,480),"Invalid ReCam input")
    return edited,dict(stats,peer_changed=int((changed & blocked).sum()),
                       dynamic_changed=int((changed & dynamic).sum()),
                       peers_in_full=int(((full!=native).any(axis=-1)&blocked).sum()),
                       target_a3_pixels=int((owner==tag).sum()),visible_a3_before=row["source"][str(tag)]["n"],
                       recam_input_rgb=prep.rgb_sha(target),visible_c_rgb=q.pixel_sha(full),
                       refined_rgb=q.pixel_sha(edited))
