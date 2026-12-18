"""Read-only audit of the completed observations. Writes a small audit JSON only."""
from build import HERE, D, CAM, V, STAGES, check, digest, dump
from collections import Counter
import json
import resource
import numpy as np
from PIL import Image

def package(folder, name, pin):
    file=folder/(name+".npz")
    check(digest(file.read_bytes())==pin,"Digest "+name)
    with np.load(file,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def block(q,j,prefix=""):
    return slice(*q[prefix+"offsets"][j:j+2])

def compare(q,pilot,pose_keys):
    check(set(q)==set(pilot),"Arrays")
    for j,i in enumerate(pilot["raw"]):
        ix,=np.flatnonzero(q["raw"]==i)
        for key in q:
            if key in ("offsets","sup_offsets"):
                continue
            p="sup_" if key.startswith("sup_") else ""
            a,b=(ix,j) if key in pose_keys else (block(q,ix,p),block(pilot,j,p))
            check(np.array_equal(q[key][a],pilot[key][b]),f"Pilot {i} {key}")
    return len(pilot["raw"])

def audit():
    manifest=json.loads((HERE/"metrics.json").read_bytes())
    views=json.loads(V.read_bytes())
    view={(r["raw"],r["camera"]):r for r in views}
    poses=package(HERE,"poses",manifest["poses_sha256"])
    check(set(poses)=={"T_world_actor","T_source_actor","camera_delta","size","present","raw"},"Pose package fields")
    check(poses["raw"].tolist()==list(range(199)),"Raw coverage")
    check(digest(V.read_bytes())==manifest["views"],"Physical views")
    check(digest((HERE/"build.py").read_bytes())==manifest["code"],"Generator")
    report={"metrics_sha256":digest((HERE/"metrics.json").read_bytes()),
            "audit_code_sha256":digest((HERE/"verify.py").read_bytes()),
            "splits":{},"pilot_replays":{},"pose_fields":sorted(poses)}
    for split in ("train","val"):
        q=package(HERE,split,manifest["packages"][split]["sha256"])
        expected=[i for i in range(199) if (i%5==4)==(split=="val")]
        check(q["raw"].tolist()==expected,"Split times")
        for key in poses:
            check(np.array_equal(q[key],poses[key][expected]),"Pose agreement "+key)
        check(set(q["sup_raw"])<=set(expected),"Label split")
        for stage in ("four","clip"):
            folder=HERE/stage
            small=json.loads((folder/"metrics.json").read_bytes())
            sub=[i for i in STAGES[stage] if i in expected]
            if not sub:
                continue
            p=package(folder,split,small["packages"][split]["sha256"])
            check(p["raw"].tolist()==sub,"Pilot times")
            report["pilot_replays"][stage+"_"+split]=compare(q,p,poses)
        bands=np.clip(((q["local"][:,2]/np.repeat(q["size"][:,2],np.diff(q["offsets"]))+.5)*6).astype(int),0,5)
        trusted=q["confidence"]>=.5
        by_view=Counter()
        counts=Counter()
        err_xyz=err_uv=err_z=0.
        for j,i in enumerate(expected):
            r=manifest["frames"][i]
            a,b=block(q,j),block(q,j,"sup_")
            check(a.stop-a.start==r["seeds"] and b.stop-b.start==r["supervision"],"Counts")
            if not r["present"]:
                counts["no_track"]+=1
                continue
            if not r["within_box"]:
                counts["no_strict_box_lidar"]+=1
                continue
            m=r["views"]["front"]
            if not r["seeds"]:
                if m["in_frame"]==m["blocked_by_actor"]:
                    counts["entirely_blocked_by_other_boxes"]+=1
                else:
                    counts["no_other_support"]+=1
                continue
            counts["supported"]+=1
            counts["strong_frames"]+=int(trusted[a].any())
            counts["person11_frames"]+=int((q["semantic"][a]==11).any())
            ids=q["lidar_index"][a]
            check(len(ids)==len(set(ids.tolist())),"Duplicate point")
            scan=D/f"lidar/{i:03d}.bin"
            check(digest(scan.read_bytes())==r["lidar_sha256"],"Sweep hash")
            points=np.memmap(scan,mode="r",dtype=np.float32).reshape(-1,14)[ids,3:6].astype(float)
            E=np.loadtxt(D/f"ego_pose/{i:03d}.txt")
            # Recompute independently from the raw returns using column transforms.
            world=E@np.c_[points,np.ones(len(ids))].T
            local=np.linalg.solve(q["T_source_actor"][j],world)[:3].T
            err_xyz=max(err_xyz,float(abs(q["local"][a]-local).max()))
            check((abs(local)<=.5*q["size"][j]).all(),"Outside actor")
            for cam in np.unique(q["camera"][a]):
                v=view[i,"CAM_"+CAM[cam].upper()]
                which=q["camera"][a]==cam
                by_view[CAM[cam]]+=int(which.sum())
                point=np.linalg.solve(np.asarray(v["T_source_world_from_camera"]),world[:,which])
                h=np.asarray(v["K"])@point[:3]
                uv=(h[:2]/h[2]).T
                x,y=np.floor(uv).astype(int).T
                err_uv=max(err_uv,float(abs(uv-.5-q["uv"][a][which]).max()))
                err_z=max(err_z,float(abs(point[2]-q["depth"][a][which]).max()))
                with Image.open(v["image"]) as im:
                    rgb=np.asarray(im)[y,x,:3]
                check(np.array_equal(rgb,q["rgb"][a][which]),"Real camera RGB")
                check(np.array_equal(np.load(v["semantic"],allow_pickle=False)[y,x],
                                     q["semantic"][a][which]),"Semantic agreement")
                labels={(int(c),int(idx)):k for k,(c,idx) in enumerate(
                    zip(q["sup_camera"][b],q["sup_lidar_index"][b]),b.start)}
                match=np.asarray([labels[cam,idx] for idx in ids[which]])
                check(np.array_equal(q["sup_x"][match],x) and np.array_equal(q["sup_y"][match],y),"Label pixel")
                check(np.array_equal(q["sup_rgb"][match],rgb),"Label RGB")
                for k,s in [("confidence","weight"),("semantic","semantic"),("instance","instance"),("depth","depth")]:
                    check(np.array_equal(q[k][a][which],q["sup_"+s][match]),"Label "+s)
        check(err_xyz<1.e-5 and err_uv<.001 and err_z<.001,"Projection mismatch")
        report["splits"][split]=dict(frames=dict(counts),actual_rgb_points={c:by_view[c] for c in CAM},
             strong_by_height_bottom_to_top=np.bincount(bands[trusted],minlength=6).tolist(),
             semantic_counts={str(k):v for k,v in Counter(q["semantic"].tolist()).items()},
             max_local_m=err_xyz,max_uv_px=err_uv,max_depth_m=err_z)
    report.update(verified=True,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(HERE/"audit.json",report)
    print(json.dumps(report))

if __name__=="__main__":
    audit()
