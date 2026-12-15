"""Render measured data for the left-camera four independent shots only."""
import json
from quick_qpage import GPU
from schedule import sha,require
base=GPU/"checks"
def load(key):return json.loads((base/("tri_quick"+key+".json")).read_bytes())
def build():
    m=load("_measurement")
    tests=load("06_patches")
    comp=load("_composite")
    require(m["composite"]==sha(base/"tri_quick_composite.json") and comp["verified"] and
            len(tests["rows"])==20 and tests["verified"] and tests["unique_frames_per_call"]==1,"Missing probe evidence")
    roi={r["raw"]:r["box"] for r in tests["rows"]}
    for i in (39,58,77,145):
        rows=[r for r in tests["rows"] if r["raw"]==i]
        ref,=[r for r in rows if r["role"]=="reference"]
        require(len(rows)==5 and ref["mae_photo"]<17 and ref["correlation"]>.78,"Failed original control")
        for r in rows:
            require(roi[i]==r["box"] and r["sha256"]==sha(GPU/"media/quick/qwen/recam"/
                    ("real" if r["role"]=="actual" else r["role"])/f"raw{i:03d}.png"),"Patch drift")
    s=m["shaft"]
    a=m["actor"]
    summary=[dict(raw=58,title="灯杆 · 目标向左 %.2f px"%abs(m["target_dx_px"]),
      body="实拍直注只移动 %.2f px。相对目标轴线的中位误差，原生 %.2f px、重投影 %.2f px、Qwen %.2f px。Qwen 偏左。"%(
        abs(s["actual"]["dx"]),s["native"]["axis_error"],s["warp"]["axis_error"],s["qwen"]["axis_error"])),
      dict(raw=145,title="a10 · 车身颜色与细节",body="对同帧实拍的车身平均绝对误差，原生 %.2f → Qwen %.2f。青色占比 %.2f%% → %.2f%%。已回到原机位，实拍与重投影共用同一输入。"%(
        a["native"]["mae"],a["qwen"]["mae"],a["native"]["cyan"],a["qwen"]["cyan"]))]
    record=dict(roi=roi,summary=summary,recam=True,recam_raw=sorted(roi),
        status="右移 0.25 m · 4 个独立时刻 · 同一 35K 条件 · 12 步 ReCam 局部对照",
        verdict="17 帧对照异常 · 暂停全量" if (base/"tri_quick_sequence.json").exists() else "选择 Qwen 进入 17 帧短测",note="灯杆按同一裁块逐行定位。车辆用 35K 可见归属取样。raw145 只检验回正后的外观。",
        qwen=dict(camera="front_left",steps=40,seed=42,static_reference=70,a10_reference=146,
          protected_vehicle_pixels=sum(r["static"]["vehicle_pixels"] for r in comp["rows"]),
          protected_changed=sum(r["static"]["protected_changed"] for r in comp["rows"])),
        measurements=m,files={p.name:sha(p) for p in [base/("tri_quick"+k+".json") for k in
            ("_composite","06_patches","_measurement","_originals","_invalid_controls")]},
        formal=False,training=0,full_run=False)
    (base/"tri_quick_qwen.json").write_text(json.dumps(record,indent=1,ensure_ascii=False),encoding="utf8")
if __name__=="__main__":build()
