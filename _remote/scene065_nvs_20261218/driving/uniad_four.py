"""Original pose UniAD_SIM diagnostic. Default is preflight only.

Each GPU prediction starts a separate clean client. A four-frame probe cannot
measure tracking through time. No rollout, actor information or edits enter the
client. Use the drivingeditor Python, not the model client for the outer loop.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import queue
import signal
import subprocess
import threading

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from keep_probe import WS, ROOT, BRANCHES, CAMS, FOUR, AFFINE, book, digest, read, require, sha

JOB = WS/"hugsim_control_alignment_20261207/gpu_job"
DATA = WS/"hugsim_alignment_20261206/data"
CLIENT = WS/"closed_loop_hugsim_20261203"
TRACE = ("experiments/formal_aligned_gyro_lidar_s1_retain_easy_1796584578771500977/"
         "out_uniad/scene-065_native/trace/step_0000.json")
WEIGHT = "3525040811bf284b25f2cc361dc29efca6176a4bc2f35b3af841725852228732"
REAR = ("CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT")
PINS = {
    "control/uniad_launch.sh": "98a9add8283548edaa9b62402675c773ad0542199d3010e03bfc07a464a6ccb5",
    "native_client_entry.py": "20fa3e70cce7ef26095cbc13f595a129131f48e6ef07ebb554ffa958a691e284",
    "input_contract.py": "9a8a5c417627167e6dad4c221a2d1752cf2a6656a421f00a33a465b666653961",
    "alignment.py": "478071d21111cfe0962ab6c93d84442e116ddfbed0df3fb0288c9265f88d740f",
    "head_probe.py": "9d3095c2c5d35099e1a6357bc3e4b4673ecefd2dd2ff847b1c0ff92380ad01c2",
    "scene065_adapter_contract.json":"6a0500be46b814ee1ae5c30a3160289d33c878632975a1b68b45b282a87f54e5",
    TRACE:"1339aff5060dcc5cf744da675fd55fad0cf4cedeedeacb14a76d1afe37fed240",
}
MAP_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
VIEW_SHA = "bbebabefee31bd2de35cc56b8a76bfdca64e5725324d95ef2a12aa1e9d84a8fe"


def read_geometry(data,job,prior):
    path = data/"physics/map_tracks.json.gz"
    views = data/"geometry/views.json"
    require(sha(path)==MAP_SHA and sha(views)==VIEW_SHA, "scene identity")
    require(all(sha(job/rel)==key for rel,key in PINS.items() if rel!=TRACE)
            and sha(prior)==PINS[TRACE],"adapter identity")
    cams = read(prior)["input_info"]["cam_params"]
    return (json.loads(gzip.decompress(path.read_bytes()))["frames"],
            {(v["raw"],v["camera"]):v for v in read(views)},
            np.array(read(job/"scene065_adapter_contract.json")["T_hugsim_from_world"]),
            {name:cams[name] for name in REAR})


def packet(geometry,i):
    frames,cal,M,rear = geometry
    f,prev = frames[i],frames[i-1]
    dt = (f["timestamp_us"]-prev["timestamp_us"])*1e-6
    require(f["raw"]==i and .099<dt<.101, "wrong clock")
    def pose(row):
        E = np.array(row["ego"])
        E[:3,3] += row["map_offset"]
        return E
    def camera(cam):
        v = cal[i,cam]
        require(v["frame_timestamp_us"]==f["timestamp_us"] and
                abs(v["timestamp_s"]-f["timestamp_us"]/1e6)<.1,"exposure")
        C = np.array(v["T_source_world_from_camera"])
        C[:3,3] += f["map_offset"]
        return C
    E = pose(f)
    R = np.linalg.solve(pose(prev),E)
    speed = max(float(R[0,3])/dt,0.)
    gyro = math.atan2(R[1,0],R[0,0])/dt
    # Inverse of the adapter's gyro_z = -v*tan(steer)/2.7. Straight command
    # is fixed for this segment. No future waypoints enter the policy.
    steer = math.atan(-2.7*gyro/speed) if speed>.05 else 0.
    front = camera("CAM_FRONT")
    F = M @ front
    # Same virtual LiDAR axes and lever arm as the scene-065 HUGSIM bridge.
    L = E @ np.array([[0.,1,0,0],[-1,0,0,0],[0,0,1,2],[0,0,0,1]])
    params = dict(rear)
    checks = []
    for cam in CAMS:
        C = camera(cam)
        l2c = np.linalg.solve(C,L)
        # Official parser resizes directly to 1600x900 and doubles K. Incoming
        # 832x480 RGB is not cropped again. Rescale pixel-centre coordinates.
        K = np.array(cal[i,cam]["K"])
        K[:2,2] -= .5
        sx,sy = 1600/832,900/480
        target = np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]]) @ AFFINE @ K
        intr = dict(W=800,H=450,cx=target[0,2]/2,cy=target[1,2]/2,
                    fovx=2*math.atan(800/target[0,0]),fovy=2*math.atan(450/target[1,1]))
        params[cam] = dict(intrinsic=intr,l2c=l2c.tolist(),v2c=np.linalg.solve(C,front).tolist())
        recovered = np.array([[800/math.tan(intr["fovx"]/2),0,2*intr["cx"]],
                              [0,450/math.tan(intr["fovy"]/2),2*intr["cy"]],[0,0,1]])
        pose_error = float(np.max(abs(M@C@l2c-M@L)))
        k_error = float(np.max(abs(recovered-target)))
        require(pose_error<1e-8 and k_error<1e-8, "parser geometry")
        checks.append(dict(camera=cam,pose_error=pose_error,intrinsic_error=k_error))
    info = dict(ego_pos=F[:3,3].tolist(),ego_rot=Rotation.from_matrix(F[:3,:3]).as_euler("XYZ").tolist(),
                ego_velo=speed,ego_steer=steer,accelerate=0.,steer_rate=0.,timestamp=0.,command=2,cam_params=params)
    return info,checks


def rgb(pairs,views,i,branch):
    obs = {c:np.zeros((450,800,3),np.uint8) for c in REAR}
    for c in CAMS:
        v,m,_ = pairs[i,c]
        cal = views[i,c]
        require(v["timestamp_s"]==cal["timestamp_s"] and v["K_native"]==cal["K"] and
                v["T_source_world_from_camera"]==cal["T_source_world_from_camera"], "different exposure")
        if branch=="recam":
            path,enc,pix = m["frame_path"],m["frame_sha256"],m["frame_rgb_sha256"]
        else:
            record = v[{"native":"condition","real":"source"}[branch]]
            path,enc,pix = record["path"],record["sha256"],record["rgb_sha256"]
        require(sha(path)==enc, "image file")
        with Image.open(path) as im:
            require(im.mode=="RGB" and im.size==(832,480) and digest(im.tobytes())==pix,"image pixels")
            obs[c] = np.array(im)
    return obs


def score(left,right):
    for row in (left,right):
        require(row["fabricated"] is False and row["input_fields"]["mode"]=="gyro_lidar_pose", "invalid trace")
    require(left["input_timestamp"]==right["input_timestamp"] and left["input_fields"]==right["input_fields"],
            "different motion inputs")
    x,y = [np.asarray(t["trajectory_lidar_right_forward_m"]) for t in (left,right)]
    require(x.shape == y.shape == (6,2) and np.isfinite([x,y]).all(),"plan")
    distance = np.linalg.norm(x-y,axis=1)
    return dict(ade_m=float(distance.mean()),fde_m=float(distance[-1]),max_m=float(distance.max()))


def cold(dest,gpu,payload):
    """One FIFO, one independent neural history. The transient pipe is private."""
    dest.mkdir(mode=0o700)
    obs,plan = dest/"obs_pipe",dest/"plan_pipe"
    os.mkfifo(obs,0o600)
    os.mkfifo(plan,0o600)
    env = dict(os.environ,HUGSIM_INPUT_MODE="gyro_lidar_pose",HUGSIM_INPUT_RECT_Y="0",
               HUGSIM_NATIVE_DISABLE_TAP="0",HUGSIM_NATIVE_POLICY_CAP_MIB="4096",PYTHONDONTWRITEBYTECODE="1")
    replies = queue.Queue()
    def talk():
        try:
            with obs.open("wb") as stream:
                pickle.dump(payload,stream)
            with plan.open("rb") as stream:
                y = pickle.load(stream)
            with obs.open("wb") as stream:
                pickle.dump("Done",stream)
            replies.put(y)
        except Exception as err:
            replies.put(err)
    with (dest/"stdout.log").open("x") as log:
        child = subprocess.Popen(["/bin/bash",str(JOB/"control/uniad_launch.sh"),str(gpu),str(dest)],
                                 env=env,cwd=dest,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            threading.Thread(target=talk,daemon=True).start()
            y = replies.get(timeout=180)
            if isinstance(y,Exception):
                raise y
            require(child.wait(timeout=60)==0, "client exited")
            row = read(dest/"policy/0000.json")
            require(row["step"]==0 and np.array_equal(y,row["trajectory_lidar_right_forward_m"]), "FIFO plan")
            return row
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()


def preflight():
    weight = CLIENT/"weights/uniad_base_e2e_inference.pt"
    h = hashlib.sha256()
    with weight.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    require(h.hexdigest()==WEIGHT,"UniAD checkpoint")
    src = CLIENT/"runtime_sources/UniAD_SIM/tools/closeloop"
    require(sha(src/"e2e.py")=="44a7bd614b5a8b953048e734a0cbc625ccb9cb31087ad16e2689d9cbf1187a30"
            and sha(src/"dataparser.py")=="c30c9c231c08bfa1c321e277a39406715a0411950d0cbeafe4a93c7620e3c7c7"
            and (CLIENT/"mmlab_env/bin/python").is_file(),"UniAD source or runtime")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--gpu-four",type=int,default=None,help="Explicit GPU index. Omit for metadata and RGB preflight")
    args = ap.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    pins,pairs = book(ROOT)
    geometry = read_geometry(DATA,JOB,JOB/TRACE)
    preflight()
    rows = []
    for i in FOUR:
        info,checks = packet(geometry,i)
        row = dict(raw=i,geometry=checks,input_sha256=digest(json.dumps(info,sort_keys=True).encode()),rgb={})
        results = {}
        for branch in BRANCHES:
            images = rgb(pairs,geometry[1],i,branch)
            row["rgb"][branch] = {k:digest(a.tobytes()) for k,a in images.items()}
            if args.gpu_four is not None:
                results[branch] = cold(dest/f"raw{i:03d}_{branch}",args.gpu_four,({"rgb":images},info))
        if results:
            row["plans"] = {k:score(results["real"],results[k]) for k in ("native","recam")}
        rows.append(row)
    result = dict(rows=rows,pins=pins,script_sha256=sha(__file__),checkpoint_sha256=WEIGHT,
                  actual_forwards=0 if args.gpu_four is None else 12,
                  mode="preflight" if args.gpu_four is None else "independent cold four",
                  clocks="separate cold starts at t=0, real exposure extrinsics per view",
                  rear="three identical zero images",assignment="straight",release=False)
    report = dest/"summary.json"
    report.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n",encoding="utf8")
    print(result["mode"],sha(report))


if __name__=="__main__":
    main()
