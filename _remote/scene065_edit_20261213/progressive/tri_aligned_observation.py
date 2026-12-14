"""Read audited, overlap-corrected ReCam triplets offline.

    python -B tri_aligned_observation.py gpu_runs/creep05_full01 \
        gpu_runs/creep05_full01/tri/align04/audit.json

Only RGB changes. Exposure, ownership and world state still come from the
target capture. Like raw ReCam, these observations use future context.
"""
import argparse
import json
from pathlib import Path
import re

from tri_observation import (CAM, COUNT, Observations as RawObservations,
                             digest, proof, read, require, sha)


def checked_sha(value):
    require(isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value), "Missing SHA-256")
    return value


class AlignedObservations(RawObservations):
    """Expose only a passing aligned triplet. No uncorrected fallback."""

    def __init__(self, root, audit_path):
        root=Path(root).resolve(strict=True)
        folder=root/"tri"/"align04"
        path=Path(audit_path).resolve(strict=True)
        require(path==folder/"audit.json", "Expected this run's align04 audit")
        self.audit_sha256=sha(path)
        audit=read(path,self.audit_sha256)
        raw=read(root/"tri"/"audit.json",checked_sha(audit["raw_audit_sha256"]))
        import tri_cut
        require(raw["verified"] is True and tri_cut.valid(raw,audit)
                and type(raw["cross_view_pass"]) is bool and raw["offline_only"] is True
                and raw.get("causal",False) is False and audit.get("causal",False) is False
                and all(raw[k]==audit[k] for k in ("case","run","schema","cameras","frames","checkpoint",
                                                   "scene_binding","states_sha256","streams")),
                "Incompatible raw audit or invalid synchronization")
        require(set(audit["streams"])==set(audit["aligned"])==set(CAM)
                and audit["sync_pass"] is True and audit["cross_view_pass"] is True
                and audit.get("accepted",True) is True, "Aligned triplet has not passed")
        for h in audit["streams"].values():
            checked_sha(h)
        # Validate the corrected audit against the actual original streams,
        # native receipts, world and calibration using the ordinary reader.
        super().__init__(root,path)
        require(self.audit==audit, "Aligned audit changed during initialization")
        self.raw_audit=raw
        corrected={}
        for cam in CAM:
            index=folder/cam/"frames.json"
            require(index.resolve(strict=True)==index, "Wrong camera directory")
            doc=read(index,checked_sha(audit["aligned"][cam]))
            rows=doc["rows"]
            require(doc["case"]==self.case and doc["camera"]==cam and len(rows)==COUNT,
                    "Wrong aligned stream "+cam)
            for i,r in enumerate(rows):
                expected=folder/cam/f"raw{i:03d}.png"
                require(type(r["raw"]) is int and r["raw"]==i and Path(r["path"])==expected
                        and expected.resolve(strict=True)==expected, f"Wrong aligned image {cam}/{i}")
                checked_sha(r["sha256"])
            corrected[cam]=rows
        # The inherited per-frame reader verifies each PNG byte hash and
        # canvas alongside the original camera pose and native owner map.
        self.output=corrected


Observations=AlignedObservations


def receipt(data):
    checks=[]
    for i in range(len(data)):
        f=data[i]
        checks.append([i,f["frame_timestamp_us"],proof(f["world_state"]),
                       *[digest(f["views"][k]["rgb"].tobytes()) for k in CAM]])
    return dict(offline_only=True,case=data.case,count=len(checks),audit_pass=data.accepted,
                frames_sha256=proof(checks),audit_sha256=data.audit_sha256)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("audit",type=Path)
    args=p.parse_args()
    print(json.dumps(receipt(AlignedObservations(args.root,args.audit))))
