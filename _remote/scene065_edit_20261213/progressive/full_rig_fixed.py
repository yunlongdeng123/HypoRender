"""R04 fixed 1 m log-time control. Verify all archived poses and files before reuse.

The legacy camera pose is relative to raw070's map offset. Normalise only
metadata. No new pixels, no model execution, no change to the original path.
"""
from pathlib import Path
import os
import numpy as np
import full_rig as rig
from full_rig import HERE, CAM, MODEL, NATIVE, require, read, sha, save, png, digest, lr, Scene

ROOT=HERE/"full_fixed10_01"
OLD=HERE.parent/"single"
SOURCE=OLD/"r1/native/ego_right_1"
CASE="fixed10"


def verify():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=2,"CPU only")
    scene=Scene("right05")
    route=lr.Route(HERE/"lane_render01/tri_lane_change.json")
    src,actors=rig.physical(route,scene)
    speed=read(OLD/"speed.json",rig.lat.geo.OLD_SHA)
    right=-route.ego[:,:3,1]
    require(np.array_equal(right,[r["ego_right_map_m"] for r in speed["rows"]])
            and np.max(abs(np.linalg.norm(right,axis=1)-1))<1e-8,"Not a full right-axis metre")
    horizontal=right.copy()
    horizontal[:,2]=0
    summary,_,front,rear,gaps=rig.lat.audit(src,horizontal,False)
    xy,err=rig.lat.geo.project(src,src["boxes"][:,src["names"].index("a9")],right)
    summary.update(height_abs_max_m=float(abs(right[:,2]).max()),rig_3d_error_m=err,
                   swept_basis="XY projections of the recorded rigid 3D right axis")
    rows=[]
    for i in range(199):
        rows.append(dict(raw=i,ego_delta_map_m=right[i].tolist(),ego_right_m=1.,a3_active=True,
                         a9_delta_map_m=[0.,0.,0.],timestamp_us=scene.timestamps[i],actors_sha256=actors[i],
                         a9_front_xyxy_px=rig.lat.geo.rounded(xy[i]),min_margin_m=float(np.nanmin(gaps[i])),
                         nearest=src["names"][np.nanargmin(gaps[i])],gap_m=float(front[i]),
                         rear_gap_m=float(rear[i]) if np.isfinite(rear[i]) else None))
    plan=dict(case=CASE,operation="R04 fixed control",frames=199,fps=10,checkpoint=MODEL,
              kind="full body 3D local right vector, original attitude",summary=summary,rows=rows)
    pin=save(ROOT/"plan.json",plan)
    binding=save(ROOT/"binding.json",dict(source=str(SOURCE),plan_sha256=pin,case=CASE,checkpoint=MODEL,
        matrix_operations_csv_sha256="e716d7d941b33608115606bff5c7c2ac304568f50a4fa68872ec3c1d9c88b621",
        code={Path(p).name:sha(p) for p in (__file__,rig.__file__,rig.lat.geo.__file__)}))
    receipts={}
    counts={}
    gold=read(rig.GOLD/"complete.json")
    for k,cam in enumerate(CAM):
        folder=SOURCE/cam
        meta=read(folder/"complete.json")
        prior=read(rig.GOLD/"native/right05"/cam/"complete.json",gold["receipts"][cam])["rows"]
        require(meta["case"]=="ego_right_1" and meta["camera"]==cam and meta["checkpoint"]==MODEL
                and not meta["probe"] and meta["training"]==0 and len(meta["rows"])==199
                and all(sha(OLD/f)==h for f,h in meta["pins"].items()),"Source provenance")
        out=ROOT/"native"/CASE/cam
        canonical=[]
        for i,r in enumerate(meta["rows"]):
            old=folder/f"raw{i:03d}"
            dest=out/old.name
            require(r==read(old/"receipt.json") and r["raw"]==i and not r["gold_error"]
                    and r["edit"]==dict(shift=right[i].tolist()) and r["changed"]>0 and not r["shadow_effect"]
                    and r["exposure"]==route.exposures[i][k] and np.array_equal(r["K"],route.K[i][k])
                    and r["base"]==prior[i]["base"] and
                    set(r["files"])=={"base.png","base_owner.png","native.png","owner.png"},"Pose or edit")
            pose=np.array(r["camera"])
            pose[:3,3]+=route.offsets[i]-route.offsets[70]
            expected=lr.translation(right[i])@route.original[i][k]
            error=float(abs(pose-expected).max())
            require(error<1e-8,"Legacy origin mismatch")
            images={name:png(old/name,h,"owner" in name,NATIVE) for name,h in r["files"].items()}
            require(digest(images["base.png"].tobytes())==r["base"] and
                    digest(images["native.png"].tobytes())==r["rgb"] and
                    int(np.any(images["base.png"]!=images["native.png"],axis=2).sum())==r["changed"]
                    and np.isin(images["owner.png"],[0,*scene.owner_ids.values()]).all()
                    and np.array_equal(images["base_owner.png"],png(
                        rig.GOLD/"native/right05"/cam/old.name/"base_owner.png",
                        prior[i]["files"]["base_owner.png"],True,NATIVE)),"Legacy pixels or owners")
            for name,h in r["files"].items():
                rig.link(old/name,dest/name,h)
            item=dict(r,edit=dict(ego_delta=right[i].tolist(),delete=None,a9_delta=[0.,0.,0.]),
                      camera=expected.tolist(),camera_timestamp_s=scene.photos[i,cam]["timestamp_s"],
                      timestamp_us=scene.timestamps[i],world_actors_sha256=actors[i],pose_error=error,
                      original_receipt_sha256=sha(old/"receipt.json"),static=False,
                      render_basis="verified_existing_35k_gpu_ego_right_1")
            save(dest/"receipt.json",item)
            canonical.append(item)
        counts[cam]=dict(verified=len(canonical),max_pose_error=max(r["pose_error"] for r in canonical),
                        min_changed_pixels=min(r["changed"] for r in canonical))
        receipts[cam]=save(out/"complete.json",dict(case=CASE,camera=cam,checkpoint=MODEL,verified=True,
            pins=binding,frames=199,fps=10,probe=False,training=0,source_sha256=sha(folder/"complete.json"),
            rows=canonical))
        print(cam,counts[cam],flush=True)
    final=dict(verified=True,case=CASE,checkpoint=MODEL,frames=199,images=597,receipts=receipts,
        cameras=list(CAM),binding=binding,probe=False,source=str(SOURCE),diagnostics=counts,geometry=summary,
        plan_sha256=pin,training=0,recam=False,new_renders=0,reused=597,visual_verdict=None)
    print(save(ROOT/"complete.json",final),flush=True)


if __name__=="__main__":
    verify()
