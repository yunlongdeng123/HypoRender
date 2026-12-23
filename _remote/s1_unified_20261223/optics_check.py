"""Independent CP and dense inverse-map audit of S1 scene-065 training optics, CPU only."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""

import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import prepare065 as p
from clock_check import records, SOURCES
from capture import calibration, optical, readout, pose

g = p.g
B = g.W/"S1_front3_vehicle_box_only_20261210"
sys.path.insert(0,str(B/"engine/scene"))
from waymo_calibration import read_named_camera_calibration
cv2.setNumThreads(1)
A = Path(__file__).resolve().parent
OUT = p.D/"optics_check.json"
HEADER = Path("/root/autodl-tmp/drivingeditor_repro/deps/diff-gaussian-rasterization/cuda_rasterizer/auxiliary.h")
W,H = p.W,p.H
SIZE = np.array([W,H])
OPT = np.array([[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
METHODS = ["legacy","rectified_legacy_pose","aligned_no_readout","aligned_readout"]
DENSE = ["legacy","aligned_no_readout","aligned_readout","inverse_to_cp","inverse_to_solved"]


def norm(v):
    return np.linalg.norm(v,axis=1)


def project(x, K):
    q = x @ K.T
    return q[:,:2]/q[:,2:]


def old_ndc(x, K):
    # getProjectionMatrixCenterShift followed by ndc2Pix. Work in doubles:
    # normalization of the world frame cancels before perspective division.
    f = np.diag(K)[:2]
    c = K[:2,2]
    ndc = x[:,:2]/x[:,2:] * (2*f/SIZE) + (2*c-SIZE)/SIZE
    y = ((ndc+1)*SIZE-1)*.5
    g.require(np.max(abs(y-(project(x,K)-.5))) < 1e-8,"legacy raster offset")
    return y


def archived(raw,f,hashes):
    stem = f"0065{raw:03}.txt"
    paths = [B/"inputs"/k/stem for k in ("pose","calib")]
    for a in paths:
        hashes.update(a.read_bytes())
    E = np.loadtxt(paths[0])
    K,C = read_named_camera_calibration(paths[1],[0])
    g.require(np.allclose(E,pose(f.pose),atol=1e-8,rtol=0),"old pose")
    return np.diag([.25,.25,1.]) @ K[0], C[0] @ np.linalg.inv(E)


def brown(q,cal):
    return cv2.projectPoints(q,np.zeros(3),np.zeros(3),cal["native"],cal["dist"])[0][:,0]


def direct_static(q,c,im):
    # Independent stationary-point forward solve in native distorted coordinates.
    # Rotate the entire ego rig; capture.optical uses a first-order lever-arm velocity.
    E = pose(im.pose)
    C = OPT @ np.linalg.inv(pose(c.extrinsic))
    m = im.velocity
    v = np.array([m.v_x,m.v_y,m.v_z])
    w = np.array([m.w_x,m.w_y,m.w_z])
    k = calibration(c,im,W,H)
    wait = im.camera_trigger_time-im.pose_timestamp+im.shutter/2
    duration = im.camera_readout_done_time-im.camera_trigger_time-im.shutter
    g.require(c.rolling_shutter_direction==g.pb.CameraCalibration.RIGHT_TO_LEFT,"065 shutter")
    dt=np.zeros(len(q))
    for _ in range(5):
        local = (q-E[:3,3]-v*dt[:,None])@E[:3,:3]
        x = Rotation.from_rotvec(-dt[:,None]*w).apply(local)@C[:3,:3].T+C[:3,3]
        uv = brown(x,k)
        t = wait + duration*(1-(uv[:,0]+.5)/c.width)
        residual = np.max(abs(t-dt))
        dt = t
    return uv, float(residual)


def camera(raw,f,c,im,xyz,cp,ids,sweep,old,record):
    name = c.name
    legacy = g.V[raw,g.CAM[name]]
    k = calibration(c,im,W,H)
    T,K = k["c2w"],k["K"]
    ix,slots = np.nonzero(cp[:,:,0]==name)
    obs = cp[ix,slots,1:].astype("d")
    raw_uv = (obs+.5)/4-.5
    uv = cv2.undistortPoints(obs[:,None],k["native"],k["dist"],P=K)[:,0]
    x = (xyz[ix]-T[:3,3])@T[:3,:3]
    sid = ids[ix]
    if name==1:
        prevK,view = old
        prev_target = raw_uv
    else:
        prevK = np.array(legacy["K"])
        view = np.linalg.inv(legacy["T_source_world_from_camera"])
        prev_target = cv2.undistortPoints(obs[:,None],k["native"],k["dist"],P=prevK)[:,0]
    prev = xyz[ix]@view[:3,:3].T+view[:3,3]
    g.require(np.max(abs(prevK-np.array(legacy["K"])))<1e-7,"archived intrinsics")
    historical = old_ndc(prev,prevK)
    central = project(x,K)
    moved = np.stack(optical(k,*x.T,readout(k,*obs.T)),1)
    sample = (x[:,2]>1)&(uv>=0).all(1)&(uv<SIZE).all(1)
    g.require(sample.sum()==record["cp_n"],"all CP match")
    common = sample&(prev[:,2]>1)&(moved[:,2]>1)&(prev_target>=0).all(1)&(prev_target<SIZE).all(1)
    err = np.column_stack([norm(historical-prev_target), norm(project(prev,K)-uv),
                           norm(central-uv),norm(project(moved,K)-uv)])
    g.require(np.isfinite(err[common]).all(),"finite CP")
    g.require(np.max(abs(np.percentile(err[sample,3],[50,95])-record["readout"]))<1e-6,"CP drift")
    edge = ((uv[:,0]<W*.15)|(uv[:,0]>=W*.85))
    # Recompute the full metric depth input to the inverse mapping, before semantic filtering.
    mask,_,velocity = p.boxes(f,k)
    vel = velocity@T[:3,:3]
    good = sample&(err[:,3]<1.25)&(sid>=0)
    v3 = vel[np.where(np.isin(sid,p.ACTORS),sid,0)]
    speed = norm(v3)
    dt = k["t"]-f.timestamp_micros*1e-6-sweep[ix]
    centre = x+v3*dt[:,None]
    depth,j = p.zbuf(p.pixel(centre[good],K),centre[good,2])
    j = np.flatnonzero(good)[j]
    us,vs,*_ = p.inverse(k,depth,mask,vel)
    obs_path = p.OUT/f"{raw:03d}_{name}.npz"
    with np.load(io.BytesIO(g.check(obs_path,record["sha256"])),allow_pickle=False) as a:
        z,labels,support = a["depth"],a["labels"],a["support"]
        g.require((depth[z>0]==z[z>0]).all(),"depth replay")
        bgr = cv2.imdecode(np.frombuffer(im.image,np.uint8),cv2.IMREAD_COLOR)
        small = cv2.resize(bgr,(W,H),interpolation=cv2.INTER_AREA)
        image = cv2.remap(small,((us+.5)/4-.5).astype("f"),((vs+.5)/4-.5).astype("f"),cv2.INTER_LINEAR)
        g.require(np.array_equal(image[:,:,::-1][support],a["rgb"][support]),"RGB replay")
    px,py = np.rint(p.pixel(centre[j],K)).astype(int).T
    keep = common[j]&(sid[j]==0)&(labels[py,px]==0)&(z[py,px]>0)&(mask[py,px]==0)
    i = j[keep]
    g.require(len(i)>300,"insufficient static CP")
    a,b = px[keep],py[keep]
    # At a known z-buffer point the inverse map lives at the nearest target site.
    # Compare *displacements* in native distorted coordinates to remove target rounding.
    target = np.column_stack([a,b,np.ones(len(i))])@np.linalg.inv(K).T
    predicted = np.column_stack([us[b,a],vs[b,a]]) + brown(x[i],k)-brown(target,k)
    solved,residual = direct_static(xyz[ix[i]],c,im)
    dense = np.column_stack([err[i,0],err[i,2],err[i,3],norm(predicted-obs[i])/4,norm(predicted-solved)/4])
    g.require(np.isfinite(dense).all(),"finite inverse")
    groups = np.column_stack([edge, sid==0, (sid>0)&(speed>1.)])
    stats = dict(raw=raw, camera=name, cp=len(ix), common=int(common.sum()), out_of_overlap=int((~common).sum()),
                 stationary=len(i), replayed_pixels=int(support.sum()), last_dt_us=residual*1e6)
    return err[common].astype("f"),groups[common],dense.astype("f"),stats


def summary(x,names):
    if not len(x):
        return {"n":0}
    out = dict(n=len(x))
    for key, v in zip(names,x.T):
        stats = [v.mean(dtype=np.float64),*np.percentile(v,[50,95,99])]
        out[key] = {k:round(float(u),6) for k,u in zip(["mean","p50","p95","p99"],stats)}
    return out


def aggregate(rows):
    x = np.concatenate([r[0] for r in rows])
    edge, unowned, moving = np.concatenate([r[1] for r in rows]).T
    z = np.concatenate([r[2] for r in rows])
    stats = [r[3] for r in rows]
    sums = {k:sum(s[k] for s in stats) for k in ["cp","common","out_of_overlap","stationary","replayed_pixels"]}
    means = np.stack([s[0].mean(axis=0,dtype="d") for s in rows])
    return dict(views=len(rows), coverage=sums, max_solver_last_dt_us=max(s["last_dt_us"] for s in stats),
                full=summary(x,METHODS), edge=summary(x[edge],METHODS), middle=summary(x[~edge],METHODS),
                unowned=summary(x[unowned],METHODS), moving_box=summary(x[moving],METHODS),
                dense_static=summary(z,DENSE), view_mean=summary(means,METHODS),
                views_better=int((means[:,3]<means[:,0]).sum()))


def main():
    index = p.D/"obs/all.json"
    meta = g.read(index)
    g.require(meta["inputs"]==g.SOURCE and meta["views"]==597,"input index")
    for name,digest in meta["files"].items():
        g.check(A/name,digest)
    rows = {(r["raw"],r["camera"]):r for r in meta["rows"]}
    g.require("((v + 1.0) * S - 1.0) * 0.5" in HEADER.read_text(),"ndc2Pix source")
    sources = [Path(__file__),A/"capture.py",A/"prepare065.py",A/"clock_check.py",Path(g.__file__),index,
               g.VIEWS,g.S/"code/prepare_views.py",B/"base_code/front3_data.py",B/"engine/scene/waymo_loader2.py",
               B/"engine/scene/waymo_calibration.py",B/"engine/scene/cameras.py",B/"engine/utils/camera_utils.py",
               B/"engine/utils/graphics_utils.py",HEADER]
    hashes = hashlib.sha256()
    obs = {1:[],2:[],3:[]}
    for raw,f in records(*SOURCES["065"]):
        old = archived(raw,f,hashes)
        xyz,cp,_,sweep = g.returns(f, raw==0)
        ids,_ = g.moving(f,xyz)
        imgs = {im.name:im for im in f.images}
        for c in f.context.camera_calibrations:
            if c.name in obs:
                item = camera(raw,f,c,imgs[c.name],xyz,cp,ids,sweep,old,rows[raw,c.name])
                obs[c.name].append(item)
        if raw%40==0:
            print(raw,[item[-1]["common"] for item in [obs[i][-1] for i in obs]],flush=True)
            if raw==0:
                print(aggregate(obs[1]),flush=True)
    data = [r for seq in obs.values() for r in seq]
    g.require(all(len(seq)==199 for seq in obs.values()),"camera coverage")
    result = dict(scene="065", frames=199, views=597, canvas=[W,H], gpu_used=False,
        source=str(p.SRC), source_digest=g.SOURCE, legacy_inputs=str(B/"inputs"),
        digest_pose_then_calib_by_raw=hashes.hexdigest(),
        sha256={str(q):g.sha(q.read_bytes()) for q in sources},
        protocol=[
            "Official TOP first-return CP slots, positive non-NLZ range. Count point-camera observations, not unique LiDAR beams. Nominal 480x320 Euclidean pixels. Pooled statistics over identical samples. view_mean summarizes per-view means.",
            "Common is depth >1m in old, aligned and line projections, target CP inside [0,W)x[0,H) in old and new coordinates. No residual gate, z-buffer or RGB test on the main comparison. No removal by predicted image coordinates.",
            "Legacy optical model reconstructed in double precision before world similarity normalization. Front Tr_velo_to_cam_0 @ inverse(inputs/pose), P0 scaled by 1/4 vs distorted CP target (obs+.5)/4-.5. Sides exposure pose and historical views.K vs CP undistorted to that K. Center-shift projection followed by ndc2Pix subtracts .5 on both axes.",
            "rectified_legacy_pose uses centered rectified K with old pose. aligned_no_readout additionally uses image pose. aligned_readout adds ego motion and lever arm at the observed distorted column. CP encodes a world-fixed point, never move it with box velocity.",
            "Edge is the outer 15% on each horizontal side using the aligned undistorted CP. Unowned is outside tracked vehicle boxes, not a guarantee of static background. Moving box is a unique tracked box, XY norm above 1m/s. This split only labels CP rows.",
            "Dense static subset additionally requires prepared depth retained after CP error <1.25, target z-buffer, valid semantic background and no tracked owner. Rebuild the full inverse map with all actors and verify the preprocessed RGB bytes on every saved support pixel.",
            "Compare inverse-map displacement at the depth winner to the native distorted CP and an independently solved rolling projection with full rotating camera lever arm. Remove target rounding using the difference of distorted central coordinates, then divide errors by 4. This subset is conditioned on the CP gate, separate from full.",
            "Geometric consistency of camera wiring only. World-fixed CP cannot validate object timing, rendered image quality or perception."
        ], cameras={g.CAM[k]:aggregate(v) for k,v in obs.items()},all=aggregate(data),
        fit=aggregate([r for r in data if r[3]["raw"]%5!=4]),
        heldout=aggregate([r for r in data if r[3]["raw"]%5==4]))
    buf = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
    if OUT.exists():
        g.require(OUT.read_bytes()==buf,"changed output")
    else:
        with OUT.open("xb") as f:
            f.write(buf)
    print(g.sha(buf),len(buf),result["all"])


if __name__=="__main__":
    main()
