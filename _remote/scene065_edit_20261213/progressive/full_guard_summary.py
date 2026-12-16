"""Re-measure identical landmarks after both full ReCam windows, without changing releases."""
import os

from full_geom_check import frames_from
from full_geometry_probe import CAM, CASE, RAWS
from tri_run import HERE, MODEL, immutable, read, require, sha


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    root = HERE / "full_guard01"
    tri = root / "tri"
    dst = root / "inspection"
    audit = read(tri / "audit.json")
    release = read(tri / "readback.json")
    require(audit["verified"] and audit["checkpoint"] == MODEL and audit["case"] == CASE
            and audit["images"] == 597 and audit["run"] == root.name
            and release["frames"] == 199 and release["offline_only"], "Unexpected readback")
    stream = tri/CAM/"stream.json"
    require(sha(stream) == audit["streams"][CAM], "Window hash")
    path = root/"outputs"/CASE/(CAM+".json")
    require(sha(path) == read(stream)["joined_sha256"], "Joined frames hash")
    results = {"guard": frames_from(read(path)["rows"],sha(path),dst/"raw")}
    bindings = {"raw": sha(tri/"audit.json")}
    aligned = tri/"align04"
    if (aligned/"audit.json").is_file():
        alt = read(aligned/"audit.json")
        path = aligned/CAM/"frames.json"
        require(alt["verified"] and alt["raw_audit_sha256"] == bindings["raw"]
                and alt["aligned"][CAM] == sha(path), "Alignment changed")
        results["guardAligned"] = frames_from(read(path)["rows"],sha(path),dst/"aligned")
        bindings["align04"] = sha(aligned/"audit.json")
    require(release["audit_sha256"] == bindings[release["version"]], "Readback mismatch")
    out = dst/"result.json"
    immutable(out, dict(camera=CAM, case=CASE, checkpoint=MODEL, verified=True, raws=RAWS, results=results,
                        audits=bindings, readback=sha(tri/"readback.json"), visual_acceptance=None,
                        code={p:sha(HERE/p) for p in ("full_geometry_probe.py","full_geom_check.py",
                                                      "full_guard_summary.py")}))
    print(sha(out), {k:r["events"] for k,r in results.items()})


if __name__=="__main__":
    main()
