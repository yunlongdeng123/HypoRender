"""Build the file:// data module for index.html. No images are embedded."""
import json
from itertools import product
import numpy as np

from audit import HERE, SCALE, inputs


def project(box, camera, delta):
    pose = np.asarray(camera["T_source_world_from_camera"])
    xyz = np.asarray(box["xyz"]) - pose[:3,3] - np.asarray(delta)
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    offsets = np.array(list(product((-.5,.5), repeat=3))) * box["dimensions"]
    rays = (xyz+offsets @ rotation.T) @ pose[:3,:3] @ (SCALE @ camera["K"]).T
    if rays[:,2].min() <= .2:
        raise ValueError("Selected object crosses near plane")
    points = rays[:,:2] / rays[:,2:]
    return np.r_[points.min(0),points.max(0)].round(2).tolist()


def main():
    src = inputs(HERE.parents[2])
    stats = json.loads((HERE/"coverage.json").read_bytes())
    cases = []
    for name,i,cam in (("a27",184,"front_left"), ("pedestrian_31",51,"front"), ("pedestrian_31",58,"front")):
        track = stats["catalog"][name]
        frame = src["tracks"]["frames"][i]
        item = next(b for b in frame["boxes"] if b["track_id"]==track["track_id"])
        camera = next(v for v in src["views"] if v["raw"]==i and v["camera"]=="CAM_"+cam.upper())
        depth = next(r[2:] for r in src["static"]["samples"][name] if r[:2]==[i,cam])
        shift = src["shift"]["rows"][i]
        row = dict(name=name,raw=i,cam=cam,shift=round(shift["right"],3),track=track["track_id"],
                   timestamp_us=frame["timestamp_us"],exposure_ms=round(camera["exposure_offset_ms"],3),
                   rays=depth[0],near=depth[1],native_owner=track["owner"],views=[])
        for case,delta in (("log",[0,0,0]),("right10",shift["d"])):
            sample = next(x for x in stats["results"][case]["examples"][f"raw{i:03d}"] if x["name"]==name)
            x,y = sample["centres"][cam]
            rect = project(item,camera,delta)
            if not (rect[0]<x<rect[2] and rect[1]<y<rect[3]):
                raise ValueError("Projection centre outside 3D box")
            row["views"].append(dict(case=case,centre=[x,y],rect=rect,
                                     distance=sample["distance_m"],blockers=sample["blocked_by"].get(cam,[])))
        cases.append(row)
    (HERE/"projections.js").write_text("window.projections="+json.dumps(cases,indent=1,allow_nan=False)+";\n",encoding="utf8")


if __name__=="__main__":
    main()
