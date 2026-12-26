"""Read-only split adapter for a frozen SH 5K renderer.

The native editable_raster_state computes the posed centers, SH directions, optical
depth and visibility.  Only local position, activated scale and activated opacity
may change. Child 0 occupies its parent's slot, child 1 is appended in plan order.
The original dynamic model and its optimizer remain intact for detach().
"""
import hashlib
import io
from pathlib import Path

import numpy as np
import torch


class _SplitView:
    def __init__(self, src, parents, xyz, sigma, opacity):
        self._original = src
        self.bank = src.bank
        self.active_sh_degree = src.active_sh_degree
        n = len(src._actor_id)
        rows = torch.cat((torch.arange(n, device=parents.device), parents))

        def inherit(t):
            if t.shape[0] != n:
                raise ValueError("Native dynamic tensor has an inconsistent row count")
            return t.detach().index_select(0, rows)

        def replace(t, pair):
            out = inherit(t)
            out.index_copy_(0, parents, pair[:, 0].contiguous())
            out[n:].copy_(pair[:, 1])
            return out

        self._actor_id = inherit(src._actor_id)
        self._xyz = self.get_xyz = replace(src.get_xyz, xyz)
        self.get_scaling = replace(src.get_scaling, sigma)
        # Work in the activated domain so exact zero opacity remains representable.
        self.get_opacity = replace(src.get_opacity, opacity.unsqueeze(-1))
        self.get_rotation = inherit(src.get_rotation)
        self.get_features = inherit(src.get_features)
        self._t = inherit(src._t)
        self._scaling_t = inherit(src._scaling_t)
        self._velocity = inherit(src._velocity)
        self.get_scaling_t = inherit(src.get_scaling_t)
        self.get_inst_velocity = inherit(src.get_inst_velocity)

    def editable_raster_state(self, cam, pipe, other, mask, time_shift):
        if torch.is_grad_enabled():
            raise RuntimeError("Split preview is restricted to no-grad rendering")
        return type(self._original).editable_raster_state(self, cam, pipe, other, mask, time_shift)


@torch.no_grad()
def attach(b, plan: Path):
    """Verify a3 parent rows and install the preview only after all checks succeed."""
    src = b.dynamic
    if isinstance(src, _SplitView):
        raise ValueError("Split already installed")
    if b.step != 5000 or b.method != "SH" or b.handoff is not None or src.bank is not b.bank:
        raise ValueError("Expected the frozen 5K SH road model without handoff")
    raw = Path(plan).read_bytes()
    n = len(src._actor_id)
    device = src._xyz.device
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        idx = z["parent"]
        if idx.dtype != np.int64 or idx.ndim != 1 or not 0 < len(idx) <= n:
            raise ValueError("Expected nonempty int64 global parent rows")
        if idx.min() < 0 or idx.max() >= n or len(np.unique(idx)) != len(idx):
            raise ValueError("Parent rows must be unique and in range")
        k = len(idx)
        parents = torch.as_tensor(idx, device=device)
        if not (src._actor_id[parents] == 4).all():
            raise ValueError("Cannot split a row outside a3")

        def field(name, shape):
            a = z[name]
            if a.shape != (k,) + shape or a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError("Invalid split field " + name)
            if name == "opacity" and (a.min() < 0 or a.max() > 1):
                raise ValueError("Opacity outside [0, 1]")
            t = torch.as_tensor(a, device=device, dtype=src._xyz.dtype)
            if not torch.isfinite(t).all():
                raise ValueError("Out of range after conversion: " + name)
            return t

        deviations = {}
        for key, native in (("parent_xyz", src.get_xyz),
                            ("parent_sigma", src.get_scaling),
                            ("parent_opacity", src.get_opacity[:, 0])):
            actual = native.index_select(0, parents)
            ref = field(key, tuple(actual.shape[1:]))
            # CPU exp/sigmoid and native CUDA activations can differ by a few ulps.
            if not torch.allclose(actual, ref, rtol=1e-6, atol=1e-9):
                raise ValueError("Plan does not match frozen rows: " + key)
            deviations[key] = float((actual - ref).abs().max())

        xyz = field("xyz", (2, 3))
        sigma = field("sigma", (2, 3))
        opacity = field("opacity", (2,))
        if not (sigma > 0).all():
            raise ValueError("Nonpositive child scale")

    split = _SplitView(src, parents, xyz, sigma, opacity)
    if not (torch.equal(split._actor_id[:n], src._actor_id)
            and torch.equal(split._actor_id[n:], src._actor_id[parents])):
        raise RuntimeError("Actor labels changed")
    count = int((src._actor_id == 4).sum())
    receipt = dict(actor="a3", internal_id=4, parents=k, children=2*k,
                   dynamic_before=n, dynamic_after=n+k, a3_before=count, a3_after=count+k,
                   zero_opacity_children=int((opacity == 0).sum()),
                   parent_max_abs=deviations, updates=0,
                   plan_sha256=hashlib.sha256(raw).hexdigest(),
                   adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    b.dynamic = split
    return receipt


def detach(b):
    """Restore the same native object, including all original parameter references."""
    if not isinstance(b.dynamic, _SplitView):
        raise ValueError("No split installed")
    b.dynamic = b.dynamic._original
