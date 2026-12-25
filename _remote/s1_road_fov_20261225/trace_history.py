"""Run from the local WorldSim workspace root. Read archived text and manifests only."""
import hashlib
import json
from pathlib import Path


D = Path("deliverables")
R = D / "research"
W = Path("_remote")
A = W / "editable_abc_20261128"
M = W / "s1_multiview_a9_20261204/code"
E = R / "S1_multiview_A9_20261204/evidence/data"
F = R / "S1_full_scene_retrain_20261206"
B = W / "S1_front3_10k_20261209"
V = W / "S1_front3_vehicle_box_only_20261210"
J = R / V.name
sources = {}


def record(key, path, lines, phrase=None):
    data = path.read_bytes()
    text = data.decode("utf-8-sig")
    if phrase and phrase not in text:
        raise ValueError(f"Missing source anchor in {path}: {phrase}")
    sources[key] = dict(path=path.as_posix(), lines=lines, sha256=hashlib.sha256(data).hexdigest())
    return json.loads(text) if path.suffix == ".json" else text.splitlines()


def verify(condition, key):
    if not condition:
        raise ValueError(f"Lineage check failed: {key}")


record("plan27", D / "editable_gaussian_research_plan_20261127/index.html", "83-89,111-118,128",
       "降权或忽略身份损失；保留RGB重建")
record("protocol28", A / "experiment_protocol.json", "30-34,48", "Fractional GT-background RGB")
record("loss28", A / "code/pair_losses.py", "49-52,67-75,85-106", "photo(pkg['render'],gt)")
record("train28", A / "code/train_pair.py", "254-266,302", "backward_with_rgb_routing")
record("box04", M / "prepare_masks.py", "32-41,54", "cv2.fillConvexPoly")
policy = record("policy04", E / "masks/receipt.json", "3-5")
record("train04", M / "multiview.py", "85-88,128-135", "valid&=known")
original = record("views04", E / "views.json", "all")
record("plan06", F / "plan.json", "71-78")
record("input06", F / "ops/fs_prepare_remote.py", "36-45", "data/masks/")
record("data06", F / "ops/fs_data.py", "31-38", "np.isin(instance, ACTOR_IDS)")
record("loss06", F / "ops/fs_losses.py", "18-21", "ssim(rgb*valid")
prepared = record("views06", W / F.name / "raw/prepared/views.json", "all")
audit = record("audit09", B / "stage/front3_cpu_inputs.json", "209-212,282-347")
c9 = record("contract09", B / "receipts/front3_contract.json", "9-14,40-49,192")
c10 = record("contract10", J / "front3_contract.json", "9-16,42-51,194-195,236")
record("rationale09", B / "stage/ops/verify_front3_inputs.py", "109-119,243-248")
record("report10", J / "index.html", "10,39-42", "只给静态背景增加一道筛选")
record("capture10", V / "stage/code/capture_box_init.py", "29-53", "model.prune_points")
t9 = record("train09", B / "stage/code/train.py", "140-145,179-180")
t10 = record("train10", V / "stage/code/train.py", "25,37-39,60-69,144-149,183-184")

verify(policy["box_padding_m"] == .25 and "unrepresented actors" in policy["unsupported_mask_policy"], "04")
verify(len(original) == len(prepared) == 597, "view count")
for x, y in zip(original, prepared):
    verify(all(x[k] == y[k] for k in ("raw", "camera", "sha256")), "view identity")
    verify(y["instance"].endswith(f"/s1_multiview_a9_20261204/data/masks/{x['raw']:03}_{x['camera']}.png"),
           "instance path")
verify(audit["underlying_exposure_views_sha256"] == sources["views04"]["sha256"], "04 exposure list")
verify(audit["source_views_sha256"] == sources["views06"]["sha256"], "06 view list")
verify(c10["control_contract_sha256"] == sources["contract09"]["sha256"], "10 control")
common = {"checks/front3_cpu_inputs.json": "audit09"}
for name, lines, anchor in [
    ("front3_data", "69-91,106-110,122-132", "valid &= tracked_vehicle | static_background"),
    ("pair_losses", "39-60,71-74,78-85", "gt=gt*valid"),
    ("ablation_models", "141-151", "(info['labels'] == 0)"),
    ("confidence", "53-60,145-148", "observed &= camera.valid_pixels"),
]:
    rel = f"base_code/{name}.py"
    record(name, B / "stage" / rel, lines, anchor)
    common[rel] = name
for contract, entry in [(c9, "train09"), (c10, "train10")]:
    verify(contract["configuration_changes"]["front3_views_sha256"] == sources["views06"]["sha256"], entry)
    for rel, key in {**common, "code/train.py": entry}.items():
        verify(contract["source_sha256"][rel] == sources[key]["sha256"], (entry, rel))
verify(c10["source_sha256"]["code/capture_box_init.py"] == sources["capture10"]["sha256"], "capture")
added = [25, 37, 38, 39]
verify([line for n, line in enumerate(t10, 1) if n not in added] == t9, "train.py line comparison")
verify(all("capture" in t10[n - 1] for n in added), "capture only")

out = {
    "scope": "scene-065 可见像素的身份约束与 RGB 梯度。日期按归档项目标记，行号从 1 开始。",
    "design": {
        "2026-11-27": "边界、反光、细轮胎及标签冲突时降低或忽略身份损失，保留可见像素的 RGB 重建。从未观测的遮挡区单列。静态分支避免吸收车身。",
        "2026-11-28": "全图联合 RGB，身份损失取腐蚀两像素的车辆核心。单独限制静态和环境的 RGB 梯度。",
    },
    "parallel_experiments": {
        "2026-12-04": "曝光插值的三维框每侧扩张 0.25 米后投影填充。训练剔除未建模实例覆盖的区域，光度项与 SSIM 共用掩码。",
        "2026-12-06": "独立的 420 图全景训练剔除实例或语义为 255 的区域，再保留静态语义或已建模车辆实例，光度项与 SSIM 共用掩码。",
        "link": "核对了 597 条时刻、相机、RGB 摘要和实例路径，以及两份视图清单摘要。后续复用了输入，未据此推定训练实现直接继承。",
    },
    "baseline": {
        "2026-12-09": "侧摄只接受已建模车辆与车辆语义吻合，或背景标签与静态语义吻合的像素。冲突处标签置 255，预测与实拍同时乘掩码，直接 RGB 梯度消失。正前沿用原路径。",
        "2026-12-10": "车辆框版沿用侧摄监督。训练入口新增的四行只引入采集时车辆框对静态种子的筛选。",
        "routing": "静态和环境梯度另行覆盖。只恢复联合 RGB，仍不能恢复被背景路由排除的静态颜色梯度。",
        "evidence": "源码注释说明投影框需要独立语义支持才能作为车辆轮廓。所查记录没有给出将身份冲突扩展至联合 RGB 屏蔽的独立消融依据。",
    },
    "verified": {"matched_manifest_rows": len(prepared), "control_contract_sha256_matches": True,
                 "identical_in_both_contracts": common, "train_sha256_matches_each_contract": True,
                 "train10_added_lines_only": added, "capture_sha256_matches": True},
    "sources": sources,
}
target = Path(__file__).parent / "records/lineage.json"
target.parent.mkdir(exist_ok=True)
target.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
