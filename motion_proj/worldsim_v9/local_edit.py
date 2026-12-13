"""Local writeback and nonrecursive correspondence consensus for existing edits.

This module is an explicit CPU postprocessor, not diffusion guidance. RGB units
are 8-bit levels. Native visibility and vehicle RGBA are inputs, never fitted.
No camera observation RGB is consumed by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates, gaussian_filter


@dataclass(frozen=True)
class LocalEditConfig:
    core_margin_px: int = 8
    transition_px: int = 8
    strong_edit_levels: float = 24.0
    strong_edit_margin_px: int = 3
    first_road_row: int = 176
    depth_abs_m: float = 0.3
    depth_relative: float = 0.03
    native_match_max_levels: float = 16.0
    max_adjustment_levels: float = 3.0
    neighbor_agreement_levels: float = 6.0
    minimum_donors: int = 2
    fidelity_weight: float = 0.5

    def document(self):
        return asdict(self)


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def sample(image, xy):
    coordinates = [xy[..., 1], xy[..., 0]]
    if image.ndim == 2:
        return map_coordinates(image, coordinates, order=1, mode="constant", cval=0, prefilter=False)
    return np.stack([sample(image[..., channel], xy) for channel in range(image.shape[-1])], axis=-1)


def regions(native, edited, vehicle_support, source_vehicle_regions, config=LocalEditConfig()):
    """Conservative protected repair core plus a compact, smoothly ending ring.

    Strong approved road edits protect long ghost streaks outside source boxes.
    This is a preservation prior, not an assertion that an RGB difference is a
    semantic edit mask. The diagnostic footprint-only variant is kept separate.
    """
    height, width = native.shape[:2]
    yy = np.arange(height)[:, None]
    footprint = np.asarray(vehicle_support, bool) | np.asarray(source_vehicle_regions, bool)
    expanded = binary_dilation(footprint, iterations=config.core_margin_px) if config.core_margin_px else footprint.copy()
    strong = (np.max(np.abs(edited.astype(np.float32) - native), axis=-1) >= config.strong_edit_levels)
    strong &= yy >= config.first_road_row
    if config.strong_edit_margin_px:
        strong = binary_dilation(strong, iterations=config.strong_edit_margin_px)
    core = expanded | strong
    distance = distance_transform_edt(~core)
    weight = 1 - smooth(distance / max(config.transition_px, 1))
    weight[core] = 1
    weight[distance >= config.transition_px] = 0
    assert weight.shape == (height, width)
    assert np.all(weight[core] == 1) and np.all((weight >= 0) & (weight <= 1))
    return {"weight": weight.astype(np.float32), "core": core, "footprint": footprint,
            "strong": strong, "transition": (weight > 0) & ~core, "keep": weight == 0}


def local_static(native, edited, weight):
    result = np.rint(native.astype(np.float32) + weight[..., None] * (edited.astype(np.float32) - native))
    result = result.clip(0, 255).astype(np.uint8)
    result[weight == 0] = native[weight == 0]
    result[weight == 1] = edited[weight == 1]
    return result


def correspondence(current, other, poses, config=LocalEditConfig()):
    height, width = current["native"].shape[:2]
    yy, xx = np.indices((height, width))
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    i, j = current["raw"], other["raw"]
    rays = pixels @ np.linalg.inv(poses["K_raster"][i]).T
    camera = rays * current["geometry"]["static_depth_m"][..., None]
    transform = poses["T_camera_from_world"][j] @ np.linalg.inv(poses["T_camera_from_world"][i])
    camera = camera @ transform[:3, :3].T + transform[:3, 3]
    projected = camera @ poses["K_raster"][j].T
    xy = projected[..., :2] / np.maximum(projected[..., 2:], 1e-8)
    valid = ((xy[..., 0] >= 0) & (xy[..., 0] < width - 1) &
             (xy[..., 1] >= 0) & (xy[..., 1] < height - 1) & (camera[..., 2] > .5))
    depth = sample(other["geometry"]["static_depth_m"], xy)
    valid &= np.abs(depth - camera[..., 2]) < np.maximum(config.depth_abs_m, config.depth_relative * camera[..., 2])
    return xy, valid


def temporal_adjustment(current, donors, poses, config=LocalEditConfig()):
    """One simultaneous update from frozen neighbors; no recursive frame drift.

    Native matching removes correspondences at depth/texture discontinuities.
    At least two donors must agree. Updates cannot reverse a substantial edit;
    all vehicle supports and high-magnitude repairs remain exactly unchanged.
    """
    zero = np.zeros_like(current["native"], dtype=np.float32)
    if current["raw"] == 119 or len(donors) < config.minimum_donors:
        return zero, {"eligible_pixels": 0, "changed_pixels": 0, "donors": [], "locked_or_insufficient": True}
    values, validities, rows = [], [], []
    for other in donors:
        xy, valid = correspondence(current, other, poses, config)
        valid &= current["eligible"] & (sample(other["eligible"].astype(np.float32), xy) > .999)
        valid &= np.max(np.abs(sample(other["native"].astype(np.float32), xy) - current["native"]), axis=-1) <= config.native_match_max_levels
        valid &= current["regions"]["weight"] > 0
        valid &= sample(other["regions"]["weight"], xy) > .01
        values.append(sample(other["delta"], xy))
        validities.append(valid)
        rows.append({"raw": other["raw"], "matches": int(valid.sum())})
    validities = np.stack(validities)
    values = np.stack(values)
    count = validities.sum(axis=0)
    # Avoid all-NaN reductions, then ignore invalid positions explicitly.
    lower = np.min(np.where(validities[..., None], values, np.inf), axis=0)
    upper = np.max(np.where(validities[..., None], values, -np.inf), axis=0)
    total = np.sum(np.where(validities[..., None], values, 0), axis=0)
    consensus = np.divide(total, count[..., None], out=np.zeros_like(total), where=count[..., None] > 0)
    agree = np.max(upper - lower, axis=-1) <= config.neighbor_agreement_levels
    valid = (count >= config.minimum_donors) & agree & current["eligible"]
    delta = current["delta"]
    desired = (consensus - delta) * config.fidelity_weight
    desired = np.clip(desired, -config.max_adjustment_levels, config.max_adjustment_levels)
    # Preserve exactly the core and strong repairs in this first offline probe.
    valid &= ~current["regions"]["core"]
    # A zero correction must not acquire an edit solely from its neighbors.
    desired[(np.abs(delta) < 1) | ((desired * delta < 0) & (np.abs(delta) >= 8))] = 0
    desired = np.where(valid[..., None], desired * current["regions"]["weight"][..., None], 0)
    assert np.isfinite(desired).all()
    return desired.astype(np.float32), {"eligible_pixels": int(valid.sum()),
            "changed_pixels": int(np.any(np.abs(desired) >= .5, axis=-1).sum()),
            "donors": rows, "max_adjustment_levels": float(np.abs(desired).max(initial=0))}


def compose_static_delta(baseline_joint, baseline_static, candidate_static, static_weight, static_alpha, actor_guard):
    """Apply only safe static rays, preserving the published A20 composition.

    The 57-frame offline inputs contain quantized RGB. Thus this operation is
    a PNG-level signed correction through measured native W/alpha, rather than
    a claim of full float32 renderer replay. Never alter reshaped actor rays.
    """
    adjustment = candidate_static.astype(np.float32) - baseline_static
    assert not np.any(adjustment[actor_guard]), "A20/vehicle guard must be preserved before composition"
    factor = np.divide(static_weight, static_alpha, out=np.zeros_like(static_weight), where=static_alpha > 0)
    assert np.isfinite(factor).all() and factor.max(initial=0) < 1.0001
    result = np.rint(baseline_joint.astype(np.float32) + factor[..., None] * adjustment).clip(0, 255).astype(np.uint8)
    result[~np.any(adjustment != 0, axis=-1)] = baseline_joint[~np.any(adjustment != 0, axis=-1)]
    assert np.array_equal(result[actor_guard], baseline_joint[actor_guard])
    return result


def source_priority(raw, provenance):
    """Preserve a fixed approved anchor and previously observation-backed edits.

    This decision consumes source provenance only, never reference RGB values
    or per-frame ground-truth error scores. It prevents a low-priority native
    reconstruction from replacing a higher-priority observed-road selection.
    """
    if raw == 119:
        return "approved_anchor"
    if provenance.get("baseline_contains_observed_rgb") is True:
        return "existing_observation_backed_selection"
    return None


def protect_chroma_halo(native, edited, original_regions, config=LocalEditConfig()):
    """Extend a repair core to weak magenta contamination outside silhouettes.

    This conservative, source-derived guard preserves an already cleaned halo;
    it does not insert observed colors or claim general semantic segmentation.
    The difference in chroma is taken in RGB levels against the existing edit.
    """
    native = native.astype(np.float32)
    edited = edited.astype(np.float32)
    source_chroma = .5 * (native[..., 0] + native[..., 2]) - native[..., 1]
    edited_chroma = .5 * (edited[..., 0] + edited[..., 2]) - edited[..., 1]
    yy = np.arange(native.shape[0])[:, None]
    cue = ((source_chroma >= 3) & (source_chroma - edited_chroma >= 2) &
           (np.max(np.abs(edited - native), axis=-1) >= 4) & (yy >= config.first_road_row))
    halo = binary_dilation(cue, iterations=4)
    core = original_regions["core"] | halo
    distance = distance_transform_edt(~core)
    # A wider transition avoids drawing a visible low-frequency color border.
    weight = (1 - smooth(distance / 12)).astype(np.float32)
    weight[core] = 1
    weight[distance >= 12] = 0
    return {**original_regions, "core": core, "weight": weight,
            "transition": (weight > 0) & ~core, "keep": weight == 0,
            "chroma_halo": halo, "chroma_cue": cue}


def luminance_consensus(current, donors, poses, config=LocalEditConfig()):
    """Bounded neutral-RGB exposure correction on reliable visible repair pixels.

    The integer correction is identical in all RGB channels, so chroma is
    exactly preserved without clipping. Vehicle rays, lane edges, source-backed
    frames, and uncertain geometry are excluded. Frozen donors avoid drift.
    """
    shape = current["native"].shape[:2]
    zero = np.zeros(shape, dtype=np.int16)
    if current.get("priority") or len(donors) < 2:
        return zero, {"changed_pixels": 0, "priority_or_insufficient": True}
    values, masks, used = [], [], []
    for other in donors:
        xy, valid = correspondence(current, other, poses, config)
        valid &= current["luma_eligible"] & (sample(other["luma_eligible"].astype("f4"), xy) > .999)
        valid &= np.max(np.abs(sample(other["native"].astype("f4"), xy) - current["native"]), -1) <= 16
        values.append(sample(other["luma_delta"], xy))
        masks.append(valid)
        used.append({"raw": other["raw"], "matches": int(valid.sum())})
    values, masks = np.stack(values), np.stack(masks)
    count = masks.sum(0)
    lower = np.min(np.where(masks, values, np.inf), 0)
    upper = np.max(np.where(masks, values, -np.inf), 0)
    total = np.sum(np.where(masks, values, 0), 0)
    consensus = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    valid = (count >= 2) & (upper-lower <= 8) & current["luma_eligible"]
    weight = smooth(distance_transform_edt(valid) / 3)
    offset = np.clip(.5*(consensus-current["luma_delta"]), -3, 3)
    offset = np.rint(offset*weight).astype(np.int16)
    offset[~valid] = 0
    return offset, {"changed_pixels": int((offset != 0).sum()), "eligible_pixels": int(valid.sum()),
                    "max_offset_levels": int(np.abs(offset).max(initial=0)), "donors": used}
