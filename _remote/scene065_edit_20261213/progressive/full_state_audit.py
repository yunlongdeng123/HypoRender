"""Local CPU checks. Rebuild the state/geometry receipt without an image model.

python -B full_state_tests.py PATH/tri_full_state_tests.json
python -B full_state_audit.py
python -B full_state_audit.py --summary       # after the two remote receipts
"""
import argparse
from pathlib import Path
import numpy as np
import full_state as f
from full_state import sha,read,require,digest
from full_state_cases import Plans,PINS,footprints
from scene import overlap
import schedule
import causal

g=f.na.g
CHECKS=schedule.CHECKS.parent/"gpu/checks"


def emit(name,x):
    path=CHECKS/("tri_full_state"+name+".json")
    path.write_bytes(f.pack(x))
    print(path.name,path.stat().st_size,sha(path))


def first(mask):
    indices=np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def val(x):
    return float(np.round(x,6)) if np.isfinite(x) else None


def extrema(x):
    i=int(np.nanargmin(x))
    return dict(low_m=val(x[i]),raw=i)


def pairs(x,names,actors,base):
    """SAT covers observed footprints. Unknown ends are excluded from sweeps."""
    k=sorted({tuple(sorted([names.index(a),j])) for a in actors
              for j,b in enumerate(names) if a!=b})
    i,j=np.asarray(k).T
    a,b=x[:,i],x[:,j]
    gap=g.sat(a,b)
    original=g.sat(base[:,i],base[:,j])
    bound,mid=g.swept(a,b,bins=10)
    raw,col=np.unravel_index(np.nanargmin(gap),gap.shape)
    def event(r,c,d):return [int(r),names[i[c]],names[j[c]],val(d[r,c])]
    return dict(observed_pairs=int(np.isfinite(gap).sum()),
        nearest_sat=event(raw,col,gap),new_contacts=[event(t,c,gap) for t,c in zip(*np.where(
            (gap<=0)&(original>0)))],contacts=int((gap<=0).sum()),
        swept_pairs=int(np.isfinite(bound).sum()),swept_min_bound_m=val(np.nanmin(bound)),
        swept_unresolved=int((bound<=0).sum()),swept_mid_contacts=int((mid<=0).sum()))


def motion(x,ref):
    theta=ref[:,2]
    delta=x[:,:2]-ref[:,:2]
    fwd,side=np.cos(theta),np.sin(theta)
    dx=delta[:,0]*fwd+delta[:,1]*side
    dy=delta[:,1]*fwd-delta[:,0]*side
    rot=np.rad2deg(np.angle(np.exp(1j*(x[:,2]-theta))))
    return np.stack([dx,dy,rot],axis=-1)


def queue_receipt(p,key,x,names):
    rows=p.queue[key]
    report={}
    for actor in rows[132]:
        selected=[r[actor] for r in rows[132:]]
        v=np.array([r["speed_mps"] for r in selected])
        d=np.array([r["advance_m"] for r in selected])
        a=np.array([r["accel_mps2"] for r in selected])
        dt=1e-6*np.diff(np.asarray(p.s.stamps[132:]))
        require(np.max(abs(np.diff(d)-.5*(v[:-1]+v[1:])*dt))<1e-9 and
                np.max(abs(np.diff(v)-a[1:]*dt))<1e-9,"Non-atomic queue integration")
        world=x[132:,names.index(actor),:2]
        require(np.max(abs(np.linalg.norm(world-world[0],axis=1)-d))<1e-8,"Physical progress mismatch")
        start=first((v>.05)&(d>.02))
        if start is not None:start+=132
        stop=None if not np.any(v>0) else 133+int(np.flatnonzero(v>0)[-1])
        report[actor]=dict(first_motion=start,stop=stop,source=selected[0]["source"],
            leader=selected[0].get("leader"),advance_m=val(d[-1]),peak_mps=val(v.max()),
            final_mps=val(v[-1]),min_accel_mps2=val(a.min()),max_accel_mps2=val(a.max()))
        require(v[-1]==0,"End state is moving")
        if actor!="a20":
            for i in range(133,199):
                r=rows[i][actor]
                prev=rows[i-1]
                lead=prev[r["leader"]]
                require(r["source"]=="physical_gap_feedback" and r["observed_raw"]==i-1 and
                        r["relative_advance_m"]==lead["advance_m"]-prev[actor]["advance_m"] and
                        r["leader_mps"]==lead["speed_mps"],"Future or unrelated leader")
    starts=[r["first_motion"] for r in report.values()]
    if key.endswith("_rest"):require(all(s is None for s in starts),"False start")
    else:require(all(a<b for a,b in zip(starts,starts[1:])),"Wrong departure order")
    return report


def causal_receipt(p):
    samples,_=causal.load()
    result={}
    for prefix,policy,delay,_ in causal.PAIRS:
        base,brake=[causal.run(samples,policy=policy,brake=b,delay=delay) for b in (False,True)]
        for suffix,rows in (("_base",base),("_brake",brake)):
            require(rows==p.presets[prefix+suffix],"Prior controller output mismatch")
            if policy!="replay":
                require(all(row["observed_raw"]==(None if i<10 else i-delay)
                            for i,row in enumerate(rows)),"Observation delay")
        diff=np.array([a["ego_longitudinal_delta_m"]-b["ego_longitudinal_delta_m"] for a,b in zip(base,brake)])
        ctrl=np.array([(a["command_mps2"] or 0.)-(b["command_mps2"] or 0.) for a,b in zip(base,brake)])
        t0=first(np.abs(ctrl)>1e-9)
        t1=first(np.abs(diff)>1e-9)
        if policy!="replay":require(t0>=11+delay and t1==t0+1,"Physical response timing")
        result[prefix]=dict(policy=policy,delay=delay,first_command_difference=t0,first_pose_difference=t1,
                            peak_m=val(np.max(abs(diff))),rows_reproduced=398)
    return result


def landmark_checks(s,state):
    """Project the same logged map sign centres by two independent transform chains."""
    i=state["raw"]
    landmarks=[np.asarray(T)[:,3] for a,T in s.base[i].items() if a.startswith("sign_")]
    P=np.asarray(landmarks).T
    based=np.asarray(s.base[i]["ego"])@np.linalg.solve(state["actors"]["ego"]["pose"],P)
    result={}
    for cam,v in state["views"].items():
        ref=s.camera[i][cam]
        require(v["K"]==ref["K"] and v["timestamp_s"]==ref["timestamp_s"],"Drifting calibration")
        uv=np.asarray(v["K"])@np.linalg.solve(v["T_map_camera"],P)[:3]
        base_uv=np.asarray(ref["K"])@np.linalg.solve(ref["T_map_camera"],based)[:3]
        valid=uv[2]>.5
        uv=uv[:2,valid]/uv[2,valid]
        b=base_uv[:2,valid]/base_uv[2,valid]
        visible=(uv[0]>=0)&(uv[0]<480)&(uv[1]>=0)&(uv[1]<320)
        result[cam]=[int(visible.sum()),float(np.max(np.abs(uv[:,visible]-b[:,visible]),initial=0))]
    return result


def inspect(p,key,names,base):
    s=p.s
    spec=p.cases[key]
    actors=spec["actors"]
    trace=[]
    geometry=[]
    rig=0.
    landmarks=[]
    x=np.full_like(base,np.nan)
    xyz={a:np.full((199,4),np.nan) for a in actors or ["ego"]}
    modified=[]
    removed=[]
    for i in range(199):
        packet=p.commit(key,i)
        state=packet.read()
        boxes=footprints(state)
        trace.append(packet.sha256)
        geometry.append(digest(boxes))
        rig=max(rig,state["rig_error"])
        require("a20" in state["unknown"] if i==0 else "a20" in state["actors"],"a20 missing")
        require(not set(state["deleted"])&set(boxes) and set(boxes)==set(s.base[i])-set(state["deleted"]),
                "Physical occupancy")
        for a in set(s.base[i])-set(actors):
            row=state["actors"][a]
            require(row["pose"]==s.base[i][a] and row["source"]=="log","Unrelated motion "+a)
        for a,box in boxes.items():x[i,names.index(a)]=box
        for a,records in xyz.items():
            if a in boxes:
                T=np.asarray(state["actors"][a]["pose"])
                records[i]=[*T[:3,3],boxes[a][2]]
        if state["anchor_edits"] or state["deleted"]:modified.append(i)
        if state["deleted"]:removed.append(i)
        if not state["anchor_edits"].get("ego"):
            require(state["views"]==s.camera[i],"Unexpected camera change")
        if spec["id"]=="R05":landmarks.append(landmark_checks(s,state))
    # Keep ego in deletion checks, so the result also covers the newly exposed front target.
    covered=sorted(set(actors)|{"ego"})
    stat=pairs(x,names,covered,base)
    k=lambda a:x[:,names.index(a)]
    front=g.axis_test(k("ego"),k("a9"))[0]
    pickup=g.axis_test(k("ego"),k("a20"))[0]
    nearest=np.where(np.isfinite(front),front,pickup)
    rear=g.axis_test(k("a0"),k("ego"))[0]
    ahead=g.axis_test(k("a9"),k("a20"))[0]
    gaps=dict(ego_front=extrema(nearest),ego_rear=extrema(rear),a9_front=extrema(ahead)
              if np.isfinite(ahead).any() else None)
    entry=dict(id=spec["id"],actors=actors,frames=len(trace),state_sha256=digest(trace),occupancy_sha256=digest(geometry),
               rig_max_abs=rig,modified_frames=len(modified),first_change=modified[0] if modified else None,
               last_change=modified[-1] if modified else None,removed=len(removed),geometry=stat,gaps=gaps,motion={})
    timestamps=(np.asarray(s.stamps)-s.stamps[0])*1e-6
    if removed:
        entry["removal_window"]=[removed[0],removed[-1]]
        entry["active_footprints_during_removal"]=int(np.isfinite(k(actors[0])[removed,0]).sum())
        require(entry["active_footprints_during_removal"]==0,"Collision residue")
    if landmarks:
        entry["map_sign_projection"]={cam:dict(count=sum(v[cam][0] for v in landmarks),
            max_abs_px=max(v[cam][1] for v in landmarks)) for cam in f.CAM}
        require(all(z["max_abs_px"]<1e-5 for z in entry["map_sign_projection"].values()),
                "Static projection failed")
    curves={}
    for a,records in xyz.items():
        if not np.isfinite(records).any():continue
        old=np.full((199,3),np.nan)
        for i,b in enumerate(s.base):
            if a in b:old[i]=[*np.asarray(b[a])[:2,3],base[i,names.index(a),2]]
        z=motion(records[:,[0,1,3]],old)
        trans=np.linalg.norm(z[:,:2],axis=1)
        speed=np.full(199,np.nan)
        speed[1:]=np.sum(np.diff(records[:,:2],axis=0)*g.unit(records[:-1,3]),axis=1)/np.diff(timestamps)
        peak=int(np.nanargmax(trans))
        vals=dict(pose_sha256=digest(np.nan_to_num(records).tolist()),peak_planar_m=val(trans[peak]),
            peak_raw=peak,peak_yaw_deg=val(np.nanmax(abs(z[:,2]))),max_mps=val(np.nanmax(speed)),
            min_mps=val(np.nanmin(speed)),offset_end=[val(w) for w in z[-1]],
            offset_raw070=[val(w) for w in z[70]],offset_raw050=[val(w) for w in z[50]])
        entry["motion"][a]=vals
        if spec["id"] in ("R01","R03","R05","R07","R08","R09","R10","R12","R14"):
            front_gap,rear_gap={"ego":(nearest,rear),"a9":(ahead,nearest),
                                "a20":(np.full(199,np.nan),ahead)}.get(a,(None,None))
            cols=[records[:,0],records[:,1],records[:,3],speed]
            if front_gap is not None:cols.extend([front_gap,rear_gap])
            curves[a]=np.stack(cols,axis=1)
        if spec["id"]=="R03":
            if key.startswith("stop_"):
                target=(1. if key.endswith("10") else .5)*(-1. if "back" in key else 1.)
                require(np.max(abs(z[108:,0]-target))<1e-6,"Stop not held")
            else:
                require(abs(z[62,0]-int(key[-1])*(-1 if "slow" in key else 1))<1e-6
                        and not np.any(z[108:]),"Speed trajectory did not return")
        if spec["id"]=="R04" and key!="fixed_right10":
            target={"left05":.5,"right05":-.5,"right025":-.25}[key]
            require(abs(z[58,1]-target)<1e-6 and not np.any(z[96:]),"Lateral trajectory")
        if key in ("a9_slow","a9_fast"):
            require(np.max(abs(z[50:,0]-(-1.6 if key=="a9_slow" else 1.6)))<1e-6,"a9 hold")
        if key.startswith("creep"):
            require(modified[0]==131 and np.max(abs(z[160:,0]-(.5 if key=="creep05" else 1)))<1e-6,"Creep")
        if key in p.a3:
            require(np.max(abs(z[70]-p.a3[key]))<1e-7 and modified[-1]==104 and
                    np.max(abs(z[105:]))<1e-10,"a3 transform")
        if key in p.pickup:
            start,end,distance=p.pickup[key]
            require(np.max(abs(z[end:,0]-distance))<1e-7 and modified[0]==start+1,"a20 progress")
    if key in p.queue:entry["reaction"]=queue_receipt(p,key,x,names)
    if key=="a9_hard_stop":
        v=p.brake[-1]["a9"]
        entry["stop"]=dict(approach_mps=v["approach_mps"],stop_time_s=v["stop_time_s"],
            advance_m=v["forward"],peak_deceleration_mps2=3.,peak_jerk_mps3=v["ramp_jerk_mps3"],
            first_stopped_raw=next(i for i,r in enumerate(p.brake) if r and r["a9"]["speed_mps"]==0))
    if key=="log":
        np.testing.assert_allclose(x,base,atol=1e-12,rtol=0,equal_nan=True)
    return entry,curves


def audit():
    p=Plans()
    src=g.source()
    names=["ego"]+src["names"]
    base=np.concatenate([src["ego"][:,None,:],src["boxes"]],axis=1)
    fixed={}
    for d in (1,3,5):
        state=p.fixed_a9(d).read()
        pair=state["actors"]
        penetration=overlap(pair["a9"],pair["a20"])
        require((d==5)==(penetration>0) and (d!=5 or abs(penetration-1.35)<.005),"Static negative")
        fixed[str(d)]=dict(raw=70,signed_penetration_m=penetration,negative_only=penetration>0)
    policy=causal_receipt(p)
    curves={}
    results={}
    for key in p.cases:
        v,data=inspect(p,key,names,base)
        results[key]=v
        if data:
            curves[key]={a:[[None if not np.isfinite(q) else q for q in row]
                            for row in np.round(z,6).tolist()] for a,z in data.items()}
        print(key,v["first_change"],v["geometry"]["swept_min_bound_m"],flush=True)
    for prefix in ("pair","three"):
        for mode in ("normal","slow","rest","brake"):
            v=results[prefix+"_"+mode]
            require(not v["geometry"]["contacts"] and v["geometry"]["swept_min_bound_m"]>0,
                    "Queue geometry")
    stamps=p.s.stamps
    emit("_curves",dict(schema="scene065.full_state_curves.v1",timestamp_us=stamps,
        fields=["map_x_m","map_y_m","heading_rad","backward_longitudinal_mps","lead_gap_m","rear_gap_m"],
        reference="ego rear axle, other box centers; a3 has only 4 fields; missing means unknown",
        following="a0 -> ego -> a9 -> a20, projected bumper gaps",cases=curves))
    doc=dict(schema="scene065.full_state_cases.v1",verified=True,
        scope="State, occupancy, clock and geometry only. No pixel acceptance or driving policy inference.",
        scene=p.s.pin,inputs=PINS,frames=199,exposures=597,case_count=len(results),cases=results,
        total_states=sum(v["frames"] for v in results.values()),a20_missing_raw=[0],static_a9=fixed,
        code={name:sha(f.HERE/name) for name in ("full_state.py","full_state_cases.py","full_state_audit.py")},
        queue=dict(rest_raw=132,threshold_m=.02,threshold_mps=.05,leader_only=True,
                   follower="previous relative advance and speed",other_traffic="log",policy_rgb=False),
        tracks="All annotated physical boxes, including pedestrians and signs. Missing measurements masked.",
        sweep="SAT in ground plane, linear XY and shortest arc, 10 intervals per adjacent valid pair.",
        gaps="signed projected bumper distances a0 -> ego -> a9 -> a20; log position jitter retained",
        landmarks="reprojection chain agreement on in-view annotated signs, without an occlusion test",
        curves_sha256=sha(CHECKS/"tri_full_state_curves.json"),causal=policy,
        visual_acceptance=None,recam=False,gpu_queries=0)
    emit("_cases",doc)


def summary():
    """Bind the native-readout, state and geometry runs without promoting image quality."""
    paths={k:CHECKS/("tri_full_state_"+k+".json") for k in
           ("tests","cpu","cases","render","readout","portable","curves")}
    docs={k:read(v) for k,v in paths.items() if k!="curves"}
    require(all(d["verified"] for d in docs.values()),"Missing experiment")
    audit=docs["cases"]
    tests=docs["tests"]
    native=docs["cpu"]
    render=docs["render"]
    io=docs["readout"]
    require(audit["scene"]==native["source"]==render["source"]==tests["scene"]==io["source"] and
            audit["inputs"]==render["inputs"]==PINS and docs["portable"]["source"]==digest(audit["scene"])
            and audit["curves_sha256"]==sha(paths["curves"]) and
            io["binding"]==render["binding"]==sha(paths["cpu"]),"Mixed input receipts")
    for pin in (tests["code"],audit["code"],native["binding"]["code"],render["code"],
                {"full_state_observation.py":io["code"],"full_state_portable.py":docs["portable"]["code"]}):
        require(all(sha(f.HERE/k)==v for k,v in pin.items()),"Unverified code change")
    require(native["compared_cpu_frames"]==native["reversed_order_queries"]==597
            and native["restored_query_pairs"]==594 and not native["cpu_pixel_mismatches"]
            and len(tests["rejected_and_exact_retry"])==18 and not native["probe"],"Replay coverage")
    require(len(io["records"])==12 and io["exact_retry"] and io["received_queries"]==39,
            "Missing observations")
    cases=audit["cases"]
    records=render["cases"]
    require(len(cases)==51 and set(cases)-{"log"}==set(records)
            and all(v["frames"]==199 for v in cases.values()),"State coverage")
    require(all(v["geometry"]["swept_min_bound_m"]>0 and not v["geometry"]["contacts"]
                for v in cases.values()),"Geometry violation")
    require(all(3==len(v["cameras"]) and v["id"]==cases[k]["id"] for k,v in records.items())
            and render["queries"]==sum(3*v["frames_per_camera"] for v in records.values()),"Camera count")
    for k in ("delete_a9","delete_a7","delete_a3"):
        require(all(not v["target_after_px"] for v in records[k]["cameras"].values()),"Hidden owner")
    require(all(records[k]["frames_per_camera"]==199 for k in ("delete_a9","delete_a7"))
            and {101,198}<=set(records["restore_a9"]["equal_log_raw"]),"Incomplete removal")
    a20=records["delete_a9"]["cameras"]["front"]["a20"]
    a7=records["delete_a7"]["cameras"]
    require(a20["visible"]==199 and records["delete_a3"]["cameras"]["front_left"]["rgb_changed"]==0,
            "Visibility changed")
    motion=cases["three_normal"]["reaction"]
    start=[motion[k]["first_motion"] for k in ("a20","a9","ego")]
    stop=[motion[k]["stop"] for k in ("a20","a9","ego")]
    require(start==[134,140,148] and stop==[165,184,196],"Queue timing")
    require(render["archived_E4"]["first_step"]=={"a20":31,"a9":37},"Archived timing")
    hard=cases["a9_hard_stop"]
    signs=max(m["max_abs_px"] for c in cases.values() for m in c.get("map_sign_projection",{}).values())
    matrix={}
    def row(rid,done,gap,scope):
        keys=[k for k,r in cases.items() if r["id"]==rid]
        matrix[rid]=dict(done=done,gap=gap,scope=scope,cases=keys,
            state_count=199 if rid=="R02" else 199*len(keys),
            native_views=597 if rid in ("R01","R02") else sum(3*records[k]["frames_per_camera"] for k in keys))
    row("R01","同一 CPU 基准三目 597 张逐像素一致。原轨和干预各从 raw099 恢复，594 次重渲染的五项摘要一致。",
        "跨后端保留数值差。CPU 与归档 GPU 图的最大单图平均绝对误差为 0.0018 灰阶。","原生回放与状态恢复")
    row("R02","自车、a9、a20、a3 和其余在场名单一次提交。逆序 597 路一致，18 类非法请求均拒绝并精确重试。",
        "已读回 39 路原生图层，策略模型的闭环评分另验。","原子提交与下游读回")
    row("R03","提前或落后 2、4 米均在 raw108 归位。停车四档保持目标偏移，已记录逐步位姿、速度与前后净距。",
        "新接口只抽查三目关键帧，变速归位后的逐帧像素尚未全查。","八条轨迹与原生抽查")
    row("R04","三档平滑横移在 raw058 达峰、raw096 归位。另测全程右移 1 米，保留车身朝向。",
        "新接口抽查回正时刻。全段横移图像验收另列。","四条轨迹与原生抽查")
    row("R05",f"验证 4° 偏航、前移 1 米加 2° 偏航、0.6 米连续转向。标志中心两种投影算法最大相差 {signs:.2g} 像素。",
        "投影计算自洽。实拍地标、贴地效果和整段转向画质仍需复核。","三条轨迹与原生抽查")
    row("R06",f"删除 a9 后三目 597 张归属为零，物理框同步移除。正前 a20 归属最多增加 {a20['peak_gain_px']} 像素，raw101、198 恢复五项摘要一致。",
        "a20 在 raw000 有原生视觉贡献，物理标注仍为未知。新前车的视觉跟踪另验。","全段原生删除与恢复抽查")
    row("R07",f"a9 加减速于 raw050 达到 ±1.6 米。急停从 raw028 制动，raw041 停稳，自车到 a9 最小净距 {hard['gaps']['ego_front']['low_m']:.3f} 米。",
        "急停使用纵向限幅轨迹。车尾、车底和新显露区的时序画质待验。","三条轨迹与原生抽查")
    row("R08","两档缓起在 raw131 分叉，raw160 后保持 0.5、1 米。单移 5 米检出与 a20 穿透 1.350 米，列为负例。",
        "旧车位残影与投影阴影仍需画面复核。","两条轨迹与三种静态距离")
    row("R09","a20 单独改变起步时刻、时长及停车位置，a9 保持同帧日志。四档在原时钟下核对正前可见归属。",
        "raw000 缺少 a20 物理标注。连续遮挡交接和原生外观尚未逐帧复核。","四条轨迹与原生抽查")
    row("R10","原 raw070 双车 121 步再现 3.1、3.7 秒先后起步。新原时钟四支仅指令 a20，a9 读取前一步物理状态，静止无误起步。",
        "跟车依据物理状态，其他车沿日志。视觉反馈与跨车遮挡仍需验证。","双车物理跟车与原生抽查")
    row("R11","重放与跟车共十支复算一致。物理 IDM 延迟 0、3、6 帧时，位置分别从 raw012、015、018 开始分叉。",
        "此处仅计物理策略。基于三目图像的策略测试独立记录。","物理模型与原生抽查")
    row("R12","三车正常组按 a20、a9、自车顺序在 raw134、140、148 起步，raw165、184、196 停稳。四支均无新增接触。",
        "采用前一步相对位移与速度反馈。其他交通沿日志，视觉策略未纳入。","三级物理跟车与原生抽查")
    row("R13","a3 连续 199 步从物理名单移除。新接口抽查 7 个时刻，三路归属均为零，左前 RGB 保持一致。",
        "路面白线和 a7 阴影仍由独立外观实验复核。","物理删除与原生抽查")
    row("R14","a3 前移 2 米、左移 0.8 米、偏航 8° 及组合均验证。raw105 三路恢复。组合运动的扫掠间隙下界为 0.250 米。",
        "间隙较小。双路交接、车底阴影与残影仍需连续画面复核。","四条轨迹与原生抽查")
    row("R16",f"删除 a7 后三目 597 张归属为零。正前 a13、a2 归属分别在 {a7['front']['a13']['gained']}、{a7['front']['a2']['gained']} 帧增加，右前 a2 在 {a7['front_right']['a2']['gained']} 帧增加。",
        "行人的物理轨迹保留。独立视觉资产、标线与截断边界仍需核查。","全段原生删除与归属")
    emit("",dict(schema="scene065.full_state_summary.v1",verified=True,matrix=matrix,
        scope="原始时钟物理状态、CPU 原生图层与下游接口",scene=audit["scene"]["scene"],
        checkpoint=f.MODEL,clock=[0,198],profiles=len(cases),profile_states=audit["total_states"],
        native_baseline_views=597,native_reverse_views=597,restore_queries=594,
        additional_native_views=render["queries"],io_views=io["received_queries"],
        evidence={p.name:sha(p) for p in paths.values()},
        same_host_exact=True,cross_host_exact=False,cross_host_float_round_decimals=6,
        recam=False,visual_acceptance=None,policy_inference=False,gpu_queries=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary",action="store_true")
    args=parser.parse_args()
    if args.summary:summary()
    else:audit()
