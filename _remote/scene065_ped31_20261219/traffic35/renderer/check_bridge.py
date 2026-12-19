"""CPU-side registration, body/vehicle state binding and projection regression checks."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from geometry import BRANCHES, CAMS, STEPS, Geometry, check, sha
from render_pair import check_sequence, save, state_record
from sensor import bind, cpu


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    ap.add_argument("--states", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    job = args.job.resolve(strict=True)
    out = args.out.resolve()
    check(not out.exists() and job not in out.parents, "Use a new audit file outside training")
    g = Geometry(job, args.states)
    sys.path[:0] = [str(job), str(job / "runtime/engine"), str(job / "runtime/base_code")]
    import torch
    from core.person import Person
    from utils.graphics_utils import getWorld2View2, getProjectionMatrixCenterShift
    torch.set_num_threads(1)
    # Bind a CPU-only bank facade with the actual roster. The GPU bank and
    # checkpoint are exercised separately through render_pair.py.
    n = len(g.ids)
    bank = SimpleNamespace(actor_ids=list(g.ids), index={a: i for i, a in enumerate(g.ids)},
                           available=torch.zeros(n, dtype=torch.bool), base_positions=torch.zeros((n, 3)),
                           base_quaternions=torch.zeros((n, 4)), pose=lambda _: "original")
    ped = Person(g.norm, "cpu")
    bundle = SimpleNamespace(person=ped, bank=bank)
    projections, roots = [], []
    doc = dict(mode="projection_only", stage="full", cameras=[*CAMS, "observer"], rows=[])
    selected = [0, 42, 60, 68, 75, 80]
    for step in STEPS["full"]:
        for branch in BRANCHES:
            row = state_record(g, branch, step)
            for name in doc["cameras"]:
                actors, T, K, meta = g.exposure(branch, step, name)
                row["views"][name] = meta
                inv = np.linalg.inv(g.model_pose(T))
                view = torch.tensor(getWorld2View2(inv[:3, :3].T.copy(), inv[:3, 3].copy())).T
                for scale in (1, 2):
                    k = K.copy()
                    k[:2] *= scale
                    w, h = g.width * scale, g.height * scale
                    proj = getProjectionMatrixCenterShift(.01, 1000, k[0, 2], k[1, 2],
                                                          k[0, 0], k[1, 1], w, h).T
                    for a in meta["actors"].values():
                        if a["center_uv"] is None:
                            continue
                        point = g.norm @ np.asarray(a["world_box"])[:, 3]
                        clip = point @ cpu(view @ proj)
                        uv = (.5 + .5 * clip[:2] / clip[3]) * [w, h] - .5
                        golden = (np.array(a["center_uv"]) + .5) * scale - .5
                        projections.append(float(np.linalg.norm(uv - golden)))
                if step not in selected:
                    continue
                raw = row["raw"]
                with torch.no_grad(), bind(bundle, g, branch, raw, actors, meta):
                    p, q, present = bank.pose(meta["model_timestamp"])
                    x, c, _ = ped.world(raw)
                    check(torch.isfinite(x).all() and torch.isfinite(c).all() and c.shape[1] == 14,
                          "Invalid body packet")
                    check(int(present.sum()) == 13 and torch.isfinite(q).all(), "Roster mismatch")
                    local = np.linalg.inv(g.norm @ actors["ped31"]) @ np.c_[cpu(x), np.ones(len(x))].T
                    roots.extend(np.linalg.norm(local[:3].T - cpu(c)[:, :3], axis=1))
                    with ped.edited(active=False):
                        check(ped.world(raw) is None, "Body remained active")
                    check(ped.world(raw) is not None, "Body not restored")
                check(bank.pose(None) == "original" and "world" not in vars(ped)
                      and "affine" not in vars(ped), "Leaked edit")
            doc["rows"].append(row)
    check(max(projections) < .05 and max(roots) < 1e-4, "Registration error")
    report = dict(scope="CPU, actual rig initialization, bank facade, no checkpoint or RGB",
                  inputs=g.bindings, code={s: sha(Path(__file__).with_name(s)) for s in
                                         ("geometry.py", "sensor.py", "render_pair.py", "check_bridge.py")},
                  states=len(doc["rows"]), steps_checked=selected, max_local_m=float(max(roots)),
                  local_points=len(roots), max_projection_px=max(projections), projections=len(projections),
                  interpolated_rig={k: v for k, v in g.poses.items() if k != v},
                  controls=check_sequence(doc, g))
    save(out, report)
    print("CPU_OK", out, report["local_points"], report["max_local_m"], report["max_projection_px"])


if __name__ == "__main__":
    main()
