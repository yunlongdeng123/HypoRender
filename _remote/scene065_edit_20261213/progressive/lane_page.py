"""Generate the local scene-065 comparison from the pinned steering and CPU render audits."""
import argparse
import json
import math

import numpy as np
from PIL import Image

from lane_change import OUT, Map
from schedule import sha, CAM, require


ROOT = OUT.parents[1]
HTML = ROOT / "lane.html"
SOFT = "right_merge_soft"
FOCUS = ("a28", "a0", "a4", "a9", "a17", "a20", "a3")


def actor_checks(run):
    """Cross-check all missing intervals and keep per-frame ray counts for local review."""
    intervals = {}
    samples = []
    for actor in FOCUS:
        asset = run["catalog"][actor]["independent_asset"]
        require(asset == (actor not in FOCUS[:3]), "Changed independent vehicle identities")
        by_cam = []
        for k, camera in enumerate(CAM):
            flags = {"missing":[], "asset_blocker":[], "absent_depth":[]}
            for row in run["rows"]:
                r = row["views"][k]["actors"][actor]
                blocked = r["in_view"] - r["visible"]
                require(blocked >= 0 and blocked == r.get("blocked",blocked) and
                        r["visible"] >= r["core"] >= r["hit"] + r["beyond"] + r.get("weak",0) and
                        asset == (r["owner_px"] is not None) and
                        r.get("asset_blocker",False) == (not asset and r["core"]>=20), "Changed vehicle evidence")
                if not asset:
                    strong = r["core"]-r["weak"]
                    require(r["absent_depth"] == (strong>=20 and r["beyond"]>=.7*strong
                                                  and r["hit"]<=.1*strong), "Depth evidence mismatch")
                for kflag, values in flags.items():
                    values.append(r.get(kflag,False))
            spans = {}
            for kflag, values in flags.items():
                indices = np.flatnonzero(np.diff([0] + list(map(int, values)) + [0])).tolist()
                spans[kflag] = [[a,b-1] for a,b in zip(indices[::2],indices[1::2])]
                require(spans[kflag] == run["summary"]["actor_ranges"][actor][camera][kflag],
                        "Actor ranges do not match the three-camera replay")
            by_cam.append(spans)
        if actor in FOCUS[:3] or any(any(v.values()) for v in by_cam):
            intervals[actor] = by_cam
    for row in run["rows"]:
        cameras = []
        for view in row["views"]:
            cameras.append({a:[r["in_view"],r["in_view"]-r["visible"],r["core"],r["hit"],r["beyond"],
                               r["missing"],r.get("asset_blocker",False),r.get("absent_depth",False),r.get("weak")]
                            for a,r in view["actors"].items() if r["in_view"] and a in intervals})
        samples.append(cameras)
    blockers = {a for a,v in intervals.items() if any(c["asset_blocker"] for c in v)}
    require(blockers == set(run["summary"]["blocking_actors"]) and bool(blockers) == run["missing_actor_blocker"],
            "Inconsistent missing actor status")
    return dict(samples=samples, intervals=intervals, blocker=run["missing_actor_blocker"])


def soft_streams(route, checkpoint, stamps):
    """Only attach the full original and adjusted triplets as a complete set."""
    folder = ROOT/"checks"
    receipt = folder/"tri_lane_soft.json"
    if not receipt.is_file():
        return None
    run = json.loads(receipt.read_bytes())
    base = folder/"creep05_full01.json"
    original = json.loads(base.read_bytes())
    decoded = json.loads((folder/"decoded.json").read_bytes())
    proof = decoded["reviews"][base.name]
    require(run["case"] == SOFT and run["verified"] and run["cpu_replay_verified"] and
            run["closed_loop_approved"] is False and run["recam_queries"] == 0 and
            run["checkpoint"] == original["checkpoint"] == decoded["checkpoint"] == checkpoint and
            run["plan_sha256"] == sha(route) and
            run["frames"] == original["frames"] == 199 and run["fps"] == original["fps"] == 10 and
            run["cameras"] == list(CAM) and original["verified"] and original["baseline"] and
            proof["verified"] and proof["review_sha256"] == sha(base) and
            [r["raw"] for r in run["rows"]] == list(range(199)), "Unbound 35K triplet video")
    movies = {}
    for name, streams in (("edited",run["videos"]),("log",{v["camera"]:v for v in original["videos"]
                                                      if v["case"]=="log" and v["method"]=="native"})):
        movies[name] = []
        for camera in CAM:
            stream = streams[camera]
            filename = f"log_{camera}_native.mp4" if name=="log" else f"lane/soft_{camera}.mp4"
            require(stream["file"] == filename and stream["frames"] == 199 and stream["fps"] == 10 and
                    stream["width"] == 480 and stream["height"] == 320,
                    "Mismatched 35K video "+filename)
            if name == "log":
                require(all(proof["decoded"][filename][key] == stream[key] for key in
                            ("decoded_rgb_sha256","decoded_yuv_sha256")), "Original decode mismatch")
            path = ROOT/"media"/filename
            if not path.is_file():
                return None
            require(path.stat().st_size == stream["bytes"] and sha(path)==stream["sha256"],
                    "Replaced 35K video "+filename)
            movies[name].append(path.relative_to(ROOT).as_posix())
    depths = []
    for i,row in enumerate(run["rows"]):
        require([v["camera"] for v in row["views"]] == list(CAM)
                and row["timestamp_us"] == stamps[i], "Camera clock or ordering")
        record = []
        for view in row["views"]:
            a, b = (view["road"][phase] for phase in ("initial","corrected"))
            require(a["supported"] == b["supported"], "Changed common support")
            record.append([a["supported"],a["depth_abs_p50_p90_m"],b["depth_abs_p50_p90_m"]])
        depths.append(record)
    return dict(**movies,depths=depths,**actor_checks(run))


def payload():
    m = Map()
    plan = json.loads(OUT.read_bytes())
    report = ROOT/"checks/tri_lane_render.json"
    audit = json.loads(report.read_bytes())
    bev = json.loads((ROOT/"bev_data.js").read_text(encoding="utf8").removeprefix("window.SCENE_BEV=").strip().removesuffix(";"))
    require(audit["plan_sha256"] == sha(OUT) and audit["cpu_replay_verified"]
            and audit["checkpoint"] == plan["checkpoint"] == bev["checkpoint"] and not audit["recam_queries"]
            and audit["cameras"] == list(CAM) and plan["tracks_sha256"] == bev["sources"]["tracks"]
            and plan["catalog_sha256"] == bev["sources"]["catalog"] and plan["road_sha256"] == bev["sources"]["road"]
            and bev["timestamp_us"] == m.src["stamps"] and np.allclose(m.origin, bev["origin"], atol=1e-9,rtol=0)
            and abs(m.yaw-bev["yaw"]) < 1e-9 and not plan["removed_actors"] and not plan["other_actors_resimulated"],
            "Mixed steering sources")
    search_file = ROOT/"checks/tri_lane_search.json"
    search = json.loads(search_file.read_bytes())
    require(search["source_plan"]==sha(OUT) and search["selected"] is not None and
            search["map"]==plan["map"] and not search["removed_actors"] and
            not search["other_actors_resimulated"] and search["branches"][SOFT]["probe_pass"] and
            all(search[k]==plan[k] for k in ("scene","checkpoint","tracks_sha256","views_sha256","catalog_sha256")),
            "Unbound revised lane change")
    plan["branches"][SOFT]=search["branches"][SOFT]
    cases = {}
    for name, br in plan["branches"].items():
        rows = br["rows"]
        require([r["raw"] for r in rows] == list(range(199))
                and [r["timestamp_us"] for r in rows] == m.src["stamps"], "Clock drift")
        poses = []
        for r in rows:
            s, y = m.local(np.asarray(r["ego_center_xy_m"]))
            dx, dy = np.asarray(r["ego_delta_map_m"][:2]) @ m.axes
            poses.append([y, s, m.yaw-r["ego_yaw_rad"], dx, dy, -math.degrees(r["ego_delta_yaw_rad"]),
                          r["rear_speed_mps"], r["min_sat_m"]])
        cases[name] = dict(poses=np.round(poses, 6).tolist(), shots={}, computed=[], **{
            k: br[k] for k in ("collision","motion","road","comfort","review")})
    for row in audit["rows"]:
        key, raw = row["case"], row["raw"]
        case = cases[key]
        src = plan["branches"][key]["rows"][raw]
        require(row["timestamp_us"] == src["timestamp_us"] and row["delta_m"] == src["ego_delta_map_m"]
                and abs(row["yaw_deg"]-math.degrees(src["ego_delta_yaw_rad"])) < 1e-8
                and row["panel"] == f"{key}_{raw:03d}.png" and [v["camera"] for v in row["views"]] == list(CAM)
                and all(v["restored"] and v["shadows_equal"] for v in row["views"]), "Probe binding")
        case["computed"].append(raw)
        path = ROOT/"media/lane"/row["panel"]
        if not path.is_file():
            continue
        require(sha(path) == row["sha256"], "Different probe bytes")
        with Image.open(path) as im:
            require(im.size == (1440,640) and im.mode == "RGB" and im.format == "PNG", "Probe layout")
            im.verify()
        case["shots"][raw] = dict(file=path.relative_to(ROOT).as_posix(), road=[v["road"] for v in row["views"]])
    corrected = ROOT/"checks/tri_lane_anchor.json"
    if corrected.is_file():
        ref = json.loads(corrected.read_bytes())
        require(ref["plan_sha256"] == sha(OUT) and ref["control_sha256"] == sha(report)
                and ref["checkpoint"] == plan["checkpoint"] and ref["cpu_replay_verified"]
                and not ref["recam_queries"] and ref["cameras"] == list(CAM), "Changed station controls")
        for row in ref["rows"]:
            i = row["raw"]
            first = next(v for v in audit["rows"] if v["raw"] == i and v["case"] == "right_merge")
            require(row["case"] == "right_merge" and row["traffic_hash"] == first["traffic_hash"] and
                    row["panel"] == f"anchor_{i:03d}.png" and [v["camera"] for v in row["views"]] == list(CAM)
                    and all(v["restored"] and v["initial_sha256"] == src["rgb_sha256"] and
                            v["road"]["initial"]["supported"] == v["road"]["corrected"]["supported"]
                            for v, src in zip(row["views"], first["views"])), "Changed anchor triplets")
            target = cases["right_merge"]["shots"].get(i)
            path = ROOT/"media/lane"/row["panel"]
            if target is None or not path.is_file():
                continue
            require(sha(path) == row["sha256"], "Different anchor image")
            with Image.open(path) as im:
                require(im.size == (1440,640) and im.mode == "RGB" and im.format == "PNG", "Anchor panel")
                im.verify()
            target["anchor"] = dict(file=path.relative_to(ROOT).as_posix(), road=[v["road"] for v in row["views"]],
                                    station=row["station_raw"], shift=row["shift_m"])
    lanes = {k:p[(p[:,0] > -77) & (p[:,0] < 22),::-1].round(4).tolist()
             for k,p in m.xy.items() if k in ("182","186","46","35","34")}
    return dict(cases=cases, lanes=lanes, speed=np.linalg.norm(np.gradient(m.rear, m.t, axis=0,
                edge_order=2),axis=1).round(4).tolist(), time=m.t.round(6).tolist(),
                movies=soft_streams(search_file,plan["checkpoint"],m.src["stamps"]),
                search=dict(reference=search["reference"],chosen=search["trials"][search["selected"]]["metrics"],
                            eligible=search["eligible"],count=len(search["trials"])),
                sensitivity=plan["sensitivity"], gates=plan["limits"])


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>自车转向与右换道 · Scene 065</title>
<style>
:root{--bg:#091019;--card:#111c29;--line:#293b4f;--muted:#a4b8cb;--fg:#edf4fb;--teal:#64e3cc;--blue:#a8c3ff;--gold:#ffc07b;--mono:"Cascadia Mono",Consolas,monospace}
*{box-sizing:border-box}body{background:var(--bg);color:var(--fg);font:15px/1.52 "Segoe UI","Microsoft YaHei",sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1540px;margin:auto;padding:24px clamp(14px,3.1vw,46px) 36px}
button,a,summary,input{cursor:pointer;-webkit-tap-highlight-color:transparent}button{border:1px solid var(--line);background:#172535;color:inherit;padding:8px 13px;border-radius:8px;font:inherit;white-space:nowrap}
button:hover{background:#23384b}button[aria-pressed=true],button.active{color:var(--teal);border-color:#42978a;background:#163835}
a{color:var(--teal);text-decoration:none}a:hover{text-decoration:underline}
:focus-visible{outline:2px solid var(--teal);outline-offset:3px}[hidden]{display:none!important}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,2vw,32px);line-height:1.4}h2{font-size:18px}h3{font-size:16px}small,.muted,footer{color:var(--muted);font-size:13px}
.top,.wrap,.between,.controls,.time,.legend,.tags,.heading{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.top,.between,.heading{justify-content:space-between}.heading{margin-bottom:12px}.top{margin-bottom:17px}
.eyebrow{font:600 12px var(--mono);letter-spacing:.12em;color:var(--teal);margin-bottom:5px}.top nav{gap:22px;font-size:14px}
.tabs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.tabs button{font-size:16px;padding:11px 6px;font-weight:600}
.sheet,.track,details{background:var(--card);border:1px solid var(--line);border-radius:13px;overflow:hidden}
.track{margin:12px 0 14px;padding:14px 18px}.controls{flex-wrap:nowrap;gap:9px}
#play{color:var(--teal);min-width:84px}#seek{width:100%;min-width:0;flex:1;accent-color:var(--teal);height:24px}
.time{font:16px var(--mono);white-space:nowrap;flex-wrap:nowrap}#raw{color:var(--teal);font-weight:700}
.tags{gap:7px;margin-top:10px}.tags button{padding:4px 10px;font-size:13px}
.grid{display:grid;grid-template-columns:minmax(0,1.97fr) minmax(340px,1fr);gap:14px}
.sheet{min-width:0}.mapbar{padding:13px 17px}.legend{font-size:13px;gap:12px;color:var(--muted)}.key{display:flex;align-items:center;gap:6px}
.key:before{content:"";display:inline-block;width:10px;height:10px;background:var(--c);border-radius:3px}.key.divider:before{height:0;width:18px;background:none;border-top:2px dashed #f5f8ff}
#maps{display:grid;grid-template-columns:29% 71%;border-block:1px solid var(--line);background:#0c1723}
canvas{display:block;width:100%;min-width:0}#maps canvas{height:clamp(428px,34vw,514px)}#focus{border-left:1px solid #385069}
.mapfoot{font-size:13px;color:var(--muted);padding:10px 16px}
.stats{padding:15px 18px;display:flex;flex-direction:column;justify-content:space-between;gap:13px}
#phase{font-size:13px;color:var(--teal)}.values{display:grid;grid-template-columns:1fr 1fr;column-gap:15px;row-gap:12px}
.values>div{border-top:1px solid var(--line);padding-top:8px;min-width:0}.values span{display:block;color:var(--muted);font-size:13px}
.values strong{display:block;font:600 clamp(19px,1.6vw,25px)/1.5 var(--mono);margin-top:2px}.values small{font-size:12px;font-weight:400}
#plot{height:101px;cursor:crosshair;touch-action:none}.chart h3{font-size:14px}.chart .muted{font-family:var(--mono)}
.note{background:#30261f;color:#f3d6b0;padding:11px 13px;border-left:3px solid var(--gold);border-radius:6px;font-size:13px}
.note h3,.risk{color:var(--gold)}.note h3{font-size:14px;margin-bottom:4px}.note button{font-size:13px;padding:0;border:0;color:var(--gold);background:transparent;text-decoration:underline}
.block{margin-top:15px;padding:16px 18px}.mediahead{align-items:baseline}.frameopts{margin:8px 0 13px}.mediahead .muted{font-size:14px}
#photos{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.cam{background:#0b1520;border:1px solid var(--line);border-radius:9px;overflow:hidden}.cam h3,.cam .metric{padding:9px 12px}
.cam h3{font-size:15px}.cam h3 span{font:13px var(--mono);color:var(--muted)}.metric{font-size:13px;color:var(--muted)}
.crop{position:relative;aspect-ratio:3/2;overflow:hidden;border-top:1px solid var(--line);display:block}.crop img{display:block;position:absolute;width:300%;height:200%;left:var(--x);top:var(--y)}
.crop span{position:absolute;top:8px;left:8px;font-size:12px;font-weight:600;color:var(--c);background:#08121ce8;padding:3px 7px;border-radius:5px}
#noimg{text-align:center;background:#0c1621;padding:20px;border-radius:8px;color:var(--muted);font-size:14px}#noimg button{margin:5px 9px;padding:5px 11px;font-size:14px}
#photo-note{margin-top:10px;font-size:13px}.flow{display:flex;align-items:center;gap:12px}.flow div{flex:1;min-width:0;text-align:center;padding:10px 6px;background:#142738;border:1px solid #2c455a;border-radius:8px;font-size:14px}
.flow span{color:var(--teal);font-size:18px}.flow small{display:block;margin-top:2px}
details{margin-top:15px;padding:14px 18px}summary{font-size:16px;font-weight:600}table{width:100%;border-collapse:collapse;font-size:14px}
td,th{text-align:right;border-bottom:1px solid var(--line);padding:9px 8px}th,td:first-child{color:var(--muted);font-weight:400}td:first-child,th:first-child{text-align:left}
.review{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:15px}.review p{font-size:13px;margin-top:10px;color:var(--muted)}
footer{margin-top:17px}footer .wrap{gap:18px;margin-bottom:10px}.wide{display:block}
@media(max-width:980px){.grid{grid-template-columns:1fr}.stats{display:grid;grid-template-columns:1fr 1fr;gap:16px}.stats>.between,.note{grid-column:1/-1}#maps canvas{height:440px}.review{grid-template-columns:1fr}.flow{gap:6px}.flow div{font-size:13px}}
@media(max-width:680px){main{padding-top:16px}.top{gap:7px;margin-bottom:12px}.tabs{gap:5px}.tabs button{padding:9px 1px;font-size:13px}.tabs span{display:block}.track,.stats,.block,details{padding:12px}.controls{display:grid;grid-template-columns:auto auto auto 1fr;gap:8px}.controls button{padding:6px 10px}#play{min-width:65px}#seek{grid-column:1/-1;grid-row:2;margin:0}.time{justify-self:end;font-size:14px;gap:6px}
.tags button{font-size:12px;padding:4px 7px}.tags{margin-top:7px;gap:5px}.stats{display:flex;align-items:stretch;gap:12px}.legend{font-size:12px;gap:9px}.mapbar{padding:11px 12px;gap:6px}.mapfoot{padding:9px 11px}#maps{grid-template-columns:1fr}#all{display:none}#focus{border-left:0}#maps canvas{height:405px}
#photos{grid-template-columns:1fr;gap:12px}.cam{display:grid;grid-template-columns:1fr 1fr}.cam h3,.metric{grid-column:1/-1}.cam h3,.cam .metric{padding:7px 9px}.crop span{top:4px;left:4px}.flow{flex-direction:column;gap:3px}.flow div{width:100%}.flow span{line-height:1;transform:rotate(90deg)}.review{gap:14px}td,th{padding:8px 3px;font-size:12px}.heading h2,h2{font-size:16px}.heading{gap:5px}.top nav{gap:14px;font-size:13px}.wide{display:none}}
.tabs{grid-template-columns:repeat(4,minmax(0,1fr))}
#video-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
#video-grid figure{margin:0;min-width:0;border-radius:8px;border:1px solid var(--line);overflow:hidden;position:relative}
#video-grid figure[data-alert]::after{content:attr(data-alert);position:absolute;top:38px;left:5px;background:#261b10ed;color:#ffcc8f;border:1px solid #8f612d;padding:2px 6px;border-radius:5px;font-size:12px;text-wrap:balance;word-break:keep-all}
#actor-warning{margin-bottom:10px;padding-block:7px;display:flex;flex-wrap:wrap;align-items:center;gap:4px 14px}#actor-review{padding:10px 12px;background:#0f1926}
#actor-review summary{font-size:14px}#actor-review p{font-size:13px;color:var(--muted);margin:9px 0}
#actor-review button{font-size:13px;padding:2px 7px;margin-block:2px;color:var(--gold)}
#actor-review .review{gap:16px}
#video-grid figcaption{display:flex;align-items:center;justify-content:space-between;padding:6px 10px;font-size:14px}
#video-grid canvas{aspect-ratio:3/2;width:100%;height:auto;background:#0c1723}
#video-grid figcaption span{color:var(--c);font-size:13px}
#video-grid figcaption a{color:inherit}
#video-grid figcaption a:hover{color:var(--teal)}
#movies{margin:0 0 14px}#movie-state{color:var(--teal);font:14px var(--mono)}
#video-grid[aria-busy=true]:not([data-raw]){opacity:.35}
.depth{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;color:var(--muted);font-size:13px;padding-top:12px}
.depth b{font-weight:500;color:var(--fg)}
.depth span{display:block}.depth .risk b{color:var(--gold)}
#search-info{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 14px}
#search-info div{padding:11px 15px;color:var(--muted);font-size:13px}
#search-info strong{display:block;margin-top:2px;font:600 16px var(--mono);color:var(--teal)}
#search-info .risk strong{color:var(--gold)}
@media(max-width:980px){#video-grid figcaption{padding:6px;font-size:13px}#video-grid figcaption span{font-size:12px}#search-info{grid-template-columns:1fr 1fr;gap:6px}#search-info div{padding:9px}}
@media(max-width:760px){#video-grid,.depth{grid-template-columns:1fr 1fr;gap:6px}#video-grid figure{order:var(--mobile)}
.tabs{grid-template-columns:1fr 1fr}.tabs span{display:inline}.depth{font-size:12px}#search-info strong{font-size:14px}}
</style>
<script src="bev_data.js"></script>
</head>
<body>
<main>
<header class="top">
<div><div class="eyebrow">SCENE 065　/　S1 35K</div><h1>自车转向与右换道</h1></div>
<nav class="wrap"><a href="index.html">三目回放 ↗</a><a href="lateral.html">横移画质对比 ↗</a></nav>
</header>
<div class="tabs" role="group" aria-label="选择轨迹">
<button data-case="right060">车道内转向 <span>0.60 m</span></button>
<button data-case="right065">车道内转向 <span>0.65 m</span></button>
<button data-case="right_merge">右换道 <span>初版</span></button>
<button data-case="right_merge_soft">右换道 <span>缓转方案</span></button>
</div>
<section class="track" aria-label="同步时刻">
<div class="controls"><button id="play">▶ 播放</button><button id="prev" aria-label="上一帧">←</button>
<button id="next" aria-label="下一帧">→</button><input id="seek" aria-label="场景时刻" type="range" min="0" max="198" step="1">
<div class="time"><span id="raw"></span><span id="clock"></span></div></div>
<div id="marks" class="tags"></div>
</section>
<section class="sheet block" id="movies" hidden>
<div class="heading"><h2>三目原生回放 · 纵向站位对齐</h2><span id="movie-state"></span></div>
<div class="note" id="actor-warning" hidden></div>
<div id="video-grid" aria-busy="true"></div>
<div id="depth" class="depth"></div>
<div class="between"><p id="movie-note" class="muted"></p><small id="actor-status" class="risk"></small></div>
<details id="actor-review" hidden><summary>缺少实例、疑似漏车区间与当前帧射线检查</summary>
<div class="review"><div><h3>车辆入画风险</h3><div id="actor-spans"></div><p>点选区间可跳到首帧。俯视图沿用当帧物理车辆名单。</p></div>
<div><h3 id="actor-stamp"></h3><div id="actor-counts"></div><p>每 4 像素采样一条射线，排除被其他物理框遮挡的部分。仅在不透明度不低于 0.8 时统计深度，超过车框后缘 1 米记为穿透。</p></div></div>
<p>核心区有 20 条以上射线时，标出缺少独立实例的车辆。若至少 70% 的核心射线穿透、至多 10% 命中车框、至多 5% 属于该车实例，则标为疑似漏车。另对缺实例的车辆仅用有效射线复核穿透率和命中率，达到相同条件且有效射线至少 20 条时标为深度穿透。弱信号不计为命中。</p>
</details>
</section>
<div id="search-info" hidden></div>
<div class="grid">
<section class="sheet">
<div class="between mapbar"><h2>同帧俯视对照</h2>
<div class="legend"><span class="key" style="--c:var(--teal)">编辑自车</span><span class="key" style="--c:var(--blue)">原自车</span><span class="key" style="--c:#778da4">周车</span><span class="key divider">车道线 46</span></div></div>
<div id="maps"><canvas id="all" aria-label="固定地图全程轨迹"></canvas><canvas id="focus" aria-label="自车、原车位与周车同帧轨迹"></canvas></div>
<div class="mapfoot between"><span>↑ 前进方向　·　车道 182 与右邻车道 186</span><span id="map-note"></span></div>
</section>
<section class="stats sheet">
<div class="between"><h2>当前世界状态</h2><span id="phase"></span></div>
<div class="values" id="values"></div>
<div class="chart"><div class="between"><h3>后轴速度 · m/s</h3><span class="muted">0 – 19.8 s</span></div><canvas id="plot" aria-label="速度曲线，拖动可切换帧"></canvas></div>
<div class="note"><h3 id="risk-head"></h3><div id="risk"></div></div>
</section>
</div>
<section class="sheet block" id="media">
<div class="heading mediahead"><h2>三目原生关键帧</h2><span class="muted" id="coverage"></span></div>
<div class="tags frameopts" id="frameopts"></div>
<div class="tags frameopts" id="versions" hidden><button data-view="base">原位与换道</button><button data-view="anchor">纵向站位对齐 · 35K 原生</button></div>
<div id="photos"></div><div id="noimg" hidden></div><p id="photo-note"></p>
</section>
<details id="audit">
<summary>轨迹验收与风险记录</summary>
<div class="review"><div><h3>同帧占用与间隔</h3><div id="traffic"></div></div>
<div><h3>运动与道路边界</h3><div id="motion"></div></div></div>
</details>
<section class="sheet block"><div class="heading"><h2>处理流程</h2><span class="muted">10 Hz · 199 时刻</span></div>
<div class="flow"><div>真实地图与轨迹<small>车辆名单 · 时间戳</small></div><span>→</span><div>修改自车位姿<small>后轴位置 · 航向</small></div><span>→</span><div>轨迹几何检查<small>车身扫掠 · 运动约束</small></div><span>→</span><div>35K 三目重渲染<small id="flow-render">原生关键帧 · CPU</small></div></div></section>
<footer><div class="wrap"><a href="checks/tri_lane_change.json">轨迹与间隔记录 ↗</a><a href="checks/tri_lane_search.json">换道筛选 ↗</a><a href="checks/tri_lane_render.json">三目关键帧 ↗</a><a id="movie-proof" hidden href="checks/tri_lane_soft.json">三目全程核验 ↗</a></div>
<p>免责声明　周车沿原日志运行，未根据自车动作重新仿真。仅检查已观测的轨迹和相邻时刻，标线按地图折线计算。图像为 35K 原生渲染，尚未经过 ReCam 或闭环验收。</p></footer>
</main>
<script>
"use strict";
const DATA=__DATA__, BEV=window.SCENE_BEV;
const $=id=>document.getElementById(id),teal="#61efd0",blue="#a8c3ff",gold="#ffc07b",muted="#a4b8cb";
const raw=n=>"raw"+String(n).padStart(3,"0"),num=(n,d=2)=>Number(n).toFixed(d);
const original=BEV.actors.ego.poses,actors=Object.entries(BEV.actors).filter(([id,a])=>id!=="ego"&&a.kind!=="sign");
const query=new URLSearchParams(location.search);
let key=Object.hasOwn(DATA.cases,query.get("case"))?query.get("case"):DATA.movies?"right_merge_soft":"right_merge", timer=null;
let anchor=query.get("view")==="anchor";
const branch=()=>DATA.cases[key],soft=()=>key==="right_merge_soft",merge=()=>key==="right_merge"||soft();
let idx=/^\d{1,3}$/.test(query.get("raw")||"")?Math.min(198,+query.get("raw")):merge()?branch().motion.peak_yaw_raw:32;
function context(id){
  const el=$(id),w=el.clientWidth,h=el.clientHeight;
  if(!w||!h)return null;
  const n=Math.max(1.5,Math.min(3,window.devicePixelRatio||1));
  if(el.width!==Math.round(w*n)||el.height!==Math.round(h*n)){el.width=Math.round(w*n);el.height=Math.round(h*n)}
  const g=el.getContext("2d");g.setTransform(el.width/w,0,0,el.height/h,0,0);g.clearRect(0,0,w,h);g.lineJoin="round";return {g,w,h};
}
function line(g,x,y,u,v,col,width=1,dash=[]){
  g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.strokeStyle=col;g.lineWidth=width;g.setLineDash(dash);g.stroke();g.setLineDash([]);
}
function text(g,s,x,y,col="#e3eef7",size=13,align="left"){
  g.fillStyle=col;g.font='600 '+size+'px "Segoe UI","Microsoft YaHei",sans-serif';g.textAlign=align;g.textBaseline="middle";g.fillText(s,x,y)
}
function rect(g,x,y,w,h,r,fill,edge=null,thick=1){
  g.beginPath();g.roundRect(x,y,w,h,r);
  if(fill){g.fillStyle=fill;g.fill()}
  if(edge){g.strokeStyle=edge;g.lineWidth=thick;g.stroke()}
}
function tag(g,t,x,y,c){
  text(g,"",0,0,c,13);const w=g.measureText(t).width+14;
  rect(g,x-w/2,y-11,w,22,5,"#091624ed",c+"6a");text(g,t,x,y,c,13,"center");
}
function paint(id,full,layer="both"){
  const view=context(id);if(!view)return;
  const {g,w,h}=view,b=branch(),edited=b.poses[idx],base=original[idx];
  const middle=full?-28:(edited[1]+base[1])/2;
  const span=full?87:Math.max(17,Math.abs(edited[1]-base[1])+15);
  const z=Math.min((h-6)/span,w/(full?19:11.5)),x0=1.9;
  const X=x=>w/2+(x-x0)*z,Y=y=>h/2-(y-middle)*z;
  function path(points,move=true){
    for(const point of points){
      if(!point){move=true;continue}
      const a=X(point[0]),c=Y(point[1]);if(move)g.moveTo(a,c);else g.lineTo(a,c);move=false;
    }
  }
  function stroke(points,col,width,dash=[]){
    g.beginPath();path(points);g.strokeStyle=col;g.lineWidth=width;g.setLineDash(dash);g.stroke();g.setLineDash([]);
  }
  g.fillStyle="#0c1723";g.fillRect(0,0,w,h);g.beginPath();
  for(const ring of BEV.map.road){path(ring);g.closePath()}
  g.fillStyle="#1e3042";g.fill("evenodd");
  const lane=DATA.lanes;
  g.beginPath();path(lane["46"]);path(lane["35"].slice().reverse(),false);g.closePath();
  g.fillStyle="#67d9bf14";g.fill();
  for(let i=-90;i<40;i+=full?10:5){
    line(g,X(i),0,X(i),h,"#92acbf13");line(g,0,Y(i),w,Y(i),"#92acbf13");
  }
  for(const [kind,type,pts] of BEV.map.lines){
    if(!pts.some(([a,b])=>Math.abs(b-middle)*z<h/2+10&&Math.abs(a-x0)*z<w/2+10))continue;
    stroke(pts,kind==="road_edge"?"#688298":type.includes("YELLOW")?"#b78b51":"#667a8d",full?.9:1.6,type.includes("BROKEN")?[z*2,z*3]:[]);
  }
  stroke(lane["46"],"#f3f8ffdf",full?1.3:2.1,[z*2,z*3]);
  if(!full){
    stroke(lane["182"],blue+"58",1,[3,4]);stroke(lane["186"],teal+"58",1,[3,4]);
  }
  function trail(poses,c){
    stroke(poses,c+"30",full?4:7);stroke(poses.slice(idx),c+"ae",full?1.6:2.5,[6,5]);
    stroke(poses.slice(0,idx+1),c,full?2:3.4)
  }
  if(layer!=="edited")trail(original,blue);
  if(layer!=="log")trail(b.poses,teal);
  const occupied=[];
  function vehicle(pos,size,color,ghost=false){
    const [x,y,angle]=pos,uw=size[1]*z,vh=size[0]*z,u=X(x),v=Y(y);
    if(u< -vh||u>w+vh||v< -vh||v>h+vh)return;
    const c=Math.abs(Math.cos(angle)),s=Math.abs(Math.sin(angle));
    occupied.push([u,v,(uw*c+vh*s)/2,(vh*c+uw*s)/2]);
    g.save();g.translate(u,v);g.rotate(angle);
    const radius=Math.min(5,uw*.19);
    if(ghost){
      g.setLineDash([4,3]);rect(g,-uw/2,-vh/2,uw,vh,radius,blue+"29",blue,2.1);g.setLineDash([]);
    }else{
      rect(g,-uw/2,-vh/2,uw,vh,radius,color,"#091522",full?.8:1.4);
      if(!full){
        rect(g,-uw*.38,-vh*.29,uw*.76,vh*.18,2,"#0c2235c0");
        rect(g,-uw*.38,vh*.16,uw*.76,vh*.12,1.3,"#0c2235ad");
        line(g,-uw*.26,-vh*.411,uw*.26,-vh*.411,"#f4ffff",1.5);
      }
    }
    g.restore();
  }
  const near=b.collision.all_pairs_below_3m;
  const urgent=id=>layer!=="log"&&near[id]?.raw_below_3m.some(([lo,hi])=>idx>=lo&&idx<=hi);
  for(const [id,a] of actors){
    const p=a.poses[idx];if(!p)continue;
    if(a.kind==="pedestrian"){g.beginPath();g.arc(X(p[0]),Y(p[1]),full?2:3.5,0,Math.PI*2);g.fillStyle="#ddaefa";g.fill()}
    else vehicle(p,a.size,urgent(id)?gold:"#7189a2");
  }
  const close=Math.abs(edited[1]-base[1])<5.6&&Math.abs(edited[0]-base[0])<2.1;
  if(layer==="log"||(!close&&layer==="both"))vehicle(base,BEV.actors.ego.size,blue);
  if(layer!=="log")vehicle(edited,BEV.actors.ego.size,teal);
  if(close&&layer==="both")vehicle(base,BEV.actors.ego.size,blue,true);
  function callout(p,size,t,c,sign){
    const a=X(p[0]),d=Y(p[1]);if(a<0||a>w||d<14||d>h-14)return;
    const ww=t.length>=3?40:37,half=(Math.abs(Math.cos(p[2]))*size[1]+Math.abs(Math.sin(p[2]))*size[0])*z/2;
    for(const dir of [sign,-sign])for(const off of [0,-1,1,-2,2,-3,3]){
      const xx=a+dir*(half+ww/2+(full?7:13)),yy=d+off*25;
      if(xx<ww/2+3||xx>w-ww/2-3||yy<28||yy>h-24||occupied.some(([x,y,u,v])=>Math.abs(x-xx)<u+ww/2+3&&Math.abs(y-yy)<v+12))continue;
      line(g,a+dir*half,d,xx-dir*ww*.42,yy,c,1.2);tag(g,t,xx,yy,c);occupied.push([xx,yy,ww/2,11]);return;
    }
  }
  if(layer!=="log")callout(edited,BEV.actors.ego.size,"编辑",teal,1);
  if(layer!=="edited"&&(!close||!full))callout(base,BEV.actors.ego.size,"原位",blue,-1);
  if(!full)for(const uid of ["a28","a4","a0","a17","a16","a9","a3","a7","a20","a6","a5"]){
    const a=BEV.actors[uid],p=a?.poses[idx];if(p)callout(p,a.size,uid,urgent(uid)?gold:"#d1e1f2",p[0]>2?1:-1)
  }
  const grad=g.createLinearGradient(0,0,0,38);grad.addColorStop(0,"#081421ee");grad.addColorStop(1,"#08142100");g.fillStyle=grad;g.fillRect(0,0,w,38);
  text(g,layer!=="both"?raw(idx):full?"全程轨迹":"同帧放大",12,16,"#e1edf7",13);
  const metres=full?10:(z>19?2:5),end=w-12,a=end-metres*z;
  rect(g,a-9,h-32,end-a+16,28,5,"#081521d9");
  line(g,a,h-12,end,h-12,muted,1.5);line(g,a,h-15,a,h-9,muted);line(g,end,h-15,end,h-9,muted);
  text(g,metres+" m",(a+end)/2,h-23,muted,11,"center");
  if(!full){
    if(w>195)text(g,"虚线 46",w-13,16,"#c4d8e8",12,"right");
    const lat=DATA.lanes["46"].find(p=>p[1]>middle)?.[0]||1.95;
    if(w>335){
      text(g,"182",X(lat-1.65),16,blue,12,"center");
      text(g,"186",X(lat+1.65),16,teal,12,"center");
    }
  }
}
function plot(){
  const {g,w,h}=context("plot"),x=i=>9+(w-19)*i/198,y=a=>h-20-(h-28)*a/13;
  for(const v of [0,6,12])line(g,x(0),y(v),x(198),y(v),"#304356");
  for(const i of [0,50,100,150,198])text(g,i===198?"19.8":String(i/10),x(i),h-7,muted,11,i===0?"left":i===198?"right":"center");
  if(merge()){const [start,end]=branch().road.divider_raw[0];g.fillStyle=teal+"15";g.fillRect(x(start),0,x(end)-x(start),h-20)}
  for(const [v,c] of [[DATA.speed,blue],[branch().poses.map(r=>r[6]),teal]]){
    g.beginPath();v.forEach((a,i)=>g.lineTo(x(i),y(a)));g.lineWidth=2;g.strokeStyle=c;g.stroke();
    g.beginPath();g.arc(x(idx),y(v[idx]),3,0,Math.PI*2);g.fillStyle=c;g.fill()
  }
  line(g,x(idx),3,x(idx),h-18,"#dae6f0bd",1.4)
}
function draw(){
  paint("all",true);paint("focus",false);plot();
  if(movie()&&!movieError){paint("map-edited",false,"edited");paint("map-log",false,"log")}
}
const zero=n=>String(n).padStart(3,"0");
const button=(n,t)=>'<button data-raw="'+n+'">'+t+'</button>';
const row=(a,b,c)=>'<tr><td>'+a+'</td><td>'+b+'</td><td>'+c+'</td></tr>';
const table=(titles,rows)=>'<table><thead><tr>'+titles.map(t=>'<th>'+t+'</th>').join("")+'</tr></thead><tbody>'+rows+'</tbody></table>';
function controls(){
  document.querySelectorAll("[data-case]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.case===key)));
  const b=branch(),m=b.motion,a=b.collision,d=m.raw_finite_difference_peak;
  const anchors=merge()?[[0,"起点"],[30,"减速"],[b.road.divider_raw[0][0],"开始压线"],[b.road.target_side_raw[0][0],"中心过线"],[m.peak_yaw_raw,"航向峰值"],[b.road.divider_raw[0][1],"末次压线"],[soft()?114:109,"停稳"],[a.actors.a4.min_closing_ttc.raw,"a4 接近"],[a.interval_start,"最小间隔"],[198,"末帧"]]:
    [[0,"起点"],[19,"航向峰值"],[32,"右移峰值"],[44,"回正"],[58,"a17 接近"],[100,"回原轨迹"],[198,"末帧"]];
  $("marks").innerHTML=anchors.map(([n,s])=>button(n,zero(n)+" · "+s)).join("");
  const photos=Object.keys(b.shots).map(Number);
  $("coverage").textContent="35K · CPU　/　已渲染 "+b.computed.length+" 时刻　/　本页 "+photos.length+" 时刻";
  $("frameopts").innerHTML=photos.map(n=>button(n,raw(n))).join("");
  $("media").hidden=soft();
  $("movies").hidden=!soft();
  $("movie-proof").hidden=!DATA.movies;
  $("flow-render").textContent=movie()?"199 帧 × 3 · CPU":photos.length?"原生关键帧 · CPU":"当前仅轨迹";
  $("search-info").hidden=!soft();
  if(soft()){
    const x=DATA.search.reference,y=DATA.search.chosen;
    $("search-info").innerHTML=[["a4 间隔下界",x.a4.swept_lower_m,y.a4.swept_lower_m,"m"],
      ["峰值偏航",x.yaw_deg,y.yaw_deg,"°"],["横向加速度峰值",x.comfort.accel_lat,y.comfort.accel_lat,"m/s²"],
      ["a28 恒速碰撞时间",x.a28.cv_2d_s,y.a28.cv_2d_s,"s"]].map(([title,first,last,unit],i)=>
      '<div class="sheet '+(i===3?"risk":"")+'">'+title+' · 初版 → 缓转<strong>'+num(first)+' → '+num(last)+' '+unit+'</strong></div>').join("");
    if(movie())initVideo();else{$("movie-state").textContent="仅轨迹";$("movie-note").textContent="本机尚未接入完整的三目原生视频。"}
  }
  const pairs=Object.entries(a.all_pairs_below_3m).sort((p,q)=>p[1].sat_lower_m-q[1].sat_lower_m);
  $("traffic").innerHTML=table(["近距对象","间隔下界","区间起始帧"],pairs.map(([id,r])=>row(id,num(r.sat_lower_m,3)+" m",r.interval_starts_below_3m.map(z=>z.map(zero).join("–")).join(" / "))).join(""))+
   "<p>对 "+a.raw_box_pairs.toLocaleString()+" 个在场对象框、"+a.adjacent_box_pairs.toLocaleString()+" 对相邻观测做分离轴检查。每个间隔细分 20 段，表中列出下界小于 3 米的对象。</p>"+
   "<p>航向不变、二维速度恒定时，以下车辆在 3 秒内存在相交预测。"+Object.entries(a.constant_velocity_2d_3s).map(([id,r])=>id+" "+num(r.s)+" s").join("，")+"。原日志回放记录到 "+a.raw_contact.length+" 个碰撞区间。</p>"+
   (merge()?"<p>保留原停车位置直接进入右车道，会在 raw054–081 与 a17 重叠，raw102 起与 a3 重叠。当前方案提前减速，让 a28 先行，停在 a28 与 a16 之间。</p>":"<p>同一转向曲线增加到 0.70 米时，车身在 raw026–029 接触 46 号线，中心未跨线。</p>");
  const analytic=merge()?b.comfort.peak:b.comfort.peak_edit_only;
  $("motion").innerHTML=table(["峰值",merge()?"连续轨迹":"新增扰动","整条轨迹差分"],
    [["纵向加速度","accel_long","m/s²"],["横向加速度","accel_lat","m/s²"],["纵向急动度","jerk_long","m/s³"],["横向急动度","jerk_lat","m/s³"],["航向角速度","yaw_rate_rad_s","rad/s"]].map(([name,k,u])=>row(name+" ("+u+")",num(analytic[k],3),num(d[k],3))).join(""))+
   "<p>前后间隔下界分别为 "+num(a.fore.m)+" m（"+a.fore.actor+"）与 "+num(a.aft.m)+" m（"+a.aft.actor+"）。本轮筛选要求前后各留 2 米、车身分离下界至少 0.4 米。</p>"+
   (merge()?"<p>"+(soft()?"24 组候选中有 2 组满足相对筛选。车轮转角峰值按 2.8 米轴距估算，由 17.37° 降到 16.82°。纵向急动度峰值从 3.74 升至 3.78 m/s³。":"8 个重新提速时刻中，4.55、4.60、4.65 秒满足本轮检查，选用 4.65 秒。")+"末端距 186 号车道中心 "+num(Math.abs(b.road.landing_lateral_error_m))+" m。</p><p>原道路多边形在 46 号线存在微孔，完整车身覆盖检查未通过。最大未覆盖面积 "+b.road.raw_wkb_max_outside_area_m2.toExponential(2)+" m²。仅合并距虚线 1 微米内的微孔后，道路边界余量 "+num(b.road.road_lower_m,3)+" m。</p>":
   "<p>前后轴随航向变化。新增扰动满足本轮阈值，整条轨迹保留原日志的纵向急动度峰值约 8.59 m/s³，超过 4 m/s³。</p>");
}
function state(){
  const b=branch(),v=b.poses[idx],c=b.collision;
  const fields=[[v[3]<-.001?"向后位移":"向前位移",Math.abs(v[3]),"m"],["向右位移",v[4],"m"],[v[5]<-.001?"向左偏航":"向右偏航",Math.abs(v[5]),"°"],["自车速度",v[6],"m/s"],["原车速度",DATA.speed[idx],"m/s"],["车身分离下界",v[7],"m"]];
  $("values").innerHTML=fields.map(([label,val,unit])=>'<div><span>'+label+'</span><strong>'+num(val)+' <small>'+unit+'</small></strong></div>').join("");
  const [first,last]=b.road.divider_raw[0]||[];
  $("phase").textContent=merge()?(idx<47?"提前减速":idx<first?"等待汇入":idx<b.road.target_side_raw[0][0]?"车身跨线":idx<=last?"中心已过线":idx<(soft()?114:109)?"驶入目标车道":"已在 186 停稳"):(idx<32?"逐步右移":idx===32?"最大横移":Math.abs(v[4])>.0001?"逐步回正":"回原轨迹");
  $("map-note").textContent=merge()?"车身压线 "+zero(first)+"–"+zero(last)+"　·　航向变化峰值 "+num(b.motion.peak_abs_yaw_edit_deg)+"°":"右移峰值 "+num(b.motion.peak_rear_edit_right_m)+" m　·　车身未跨线";
  const alerts=Object.entries(c.all_pairs_below_3m).filter(([id,r])=>r.raw_below_3m.some(z=>idx>=z[0]&&idx<=z[1])).map(([id])=>id);
  $("risk-head").textContent=alerts.length?"分离下界小于 3 m · "+alerts.join("、"):"本组重点复核";
  $("risk").innerHTML=soft()?"让 a28 先行，停车位置提前 28.86 m。"+button(133,"a4 接近")+" 时纵向碰撞时间仍仅 0.72 s。"+button(77,"a28 恒速预测")+" 从 2.39 s 缩短至 2.29 s。右侧标线余量约 8.25 cm。":
  merge()?"让 a28 先行，停车位置提前 28.89 m。"+button(136,"a4 接近")+" 时纵向碰撞时间估计仅 0.42 s，"+button(146,"最小间隔")+" 下界 0.49 m。右侧车身距 35 号标线最小余量约 4.5 cm。":
  "车身距右侧虚线的最小余量约 "+num(b.road.divider_lower_m*100,1)+" cm。与 "+button(58,"a17 近距交会")+" 的间隔下界为 "+num(c.swept_lower_m)+" m。整条轨迹的纵向急动度超出本轮阈值。";
}
function media(){
  const b=branch(),initial=b.shots[idx],calibrated=Boolean(anchor&&initial?.anchor);
  const shot=calibrated?initial.anchor:initial,photos=$("photos"),empty=$("noimg"),note=$("photo-note");
  $("versions").hidden=!initial?.anchor;
  document.querySelectorAll("[data-view]").forEach(el=>el.setAttribute("aria-pressed",String((el.dataset.view==="anchor")===calibrated)));
  $("frameopts").hidden=!Object.keys(b.shots).length;
  photos.hidden=!shot;empty.hidden=!!shot;photos.innerHTML="";note.textContent="";empty.innerHTML="";
  if(!shot){
    const nearest=Object.keys(b.shots).map(Number).sort((x,y)=>Math.abs(x-idx)-Math.abs(y-idx))[0];
    empty.innerHTML=nearest==null?"该方案仅提供 199 时刻的轨迹。":raw(idx)+" 当前仅展示轨迹。"+button(nearest,"查看 "+raw(nearest)+" 三目图");
    return
  }
  const cards=["左前视","正前视","右前视"], img=shot.file;
  const stat=x=>x.depth_abs_p50_p90_m?num(x.depth_abs_p50_p90_m[0],3):"—";
  photos.innerHTML=cards.map((title,n)=>{
    const r=shot.road[n],a=calibrated?r.initial:r.log,z=calibrated?r.corrected:r.edited;
    const subtitle=stat(a)+" → "+stat(z)+" m";
    const name=base=>calibrated?(base?"换道初版":"对齐后"):(base?"原位":"编辑");
    const crop=(base)=>'<a class="crop" href="'+img+'" target="_blank" rel="noopener" style="--x:'+(-100*n)+'%;--y:'+(base?0:-100)+'%;--c:'+(base?blue:teal)+'"><img alt="'+title+name(base)+' '+raw(idx)+'" src="'+img+'"><span>'+name(base)+'</span></a>';
    return '<div class="cam"><h3 class="between">'+title+'<span>'+raw(idx)+' ↗</span></h3>'+crop(false)+crop(true)+'<div class="metric">深度偏差 '+subtitle+'<br>'+(calibrated?"共同有效投影 ":"编辑后有效投影 ")+z.supported+' 点</div></div>'
  }).join("");
  note.textContent="稀疏道路投影的深度绝对偏差中位数，按原位 → 编辑排列。";
  note.className="muted";
  if(calibrated){
    note.className="risk";
    note.innerHTML='按换道初版 → 对齐后排列，仅比较两次渲染共同有效的道路投影。相机和动态实例在模型坐标系同步平移，物理轨迹不变。 <a href="checks/tri_lane_anchor.json">对齐记录 ↗</a>';
    if(shot.road[2].corrected.supported<100)note.prepend("右前视共同投影不足 100 点。");
  }else if(merge()&&idx>=55){note.className="risk";note.textContent+="正前视新视角深度偏差较大。";if(shot.road[2].edited.supported<100)note.textContent+="右前视有效投影不足 100 点。"}
  for(const el of photos.querySelectorAll("img"))el.onerror=()=>{if(!el.isConnected)return;photos.hidden=true;empty.hidden=false;empty.textContent="未读取到本机原生关键帧。";note.textContent=""};
}
const movie=()=>soft()&&!!DATA.movies,videoPanels=[];
const camNames=["左前","正前","右前"];
let movieError=false,serial=0,rendering=null,desired=idx,playEpoch=0;
function actorSummary(){
  const data=DATA.movies;
  const gaps=data.intervals.a28[1].absent_depth;
  $("actor-warning").hidden=false;
  $("actor-warning").innerHTML=(data.blocker?"<b>车辆可见性未通过 · 暂停闭环接入</b>":"")+
    "<span>a28、a0、a4 有物理轨迹，35K 缺少独立实例。</span>"+
    gaps.map(([lo,hi])=>button(lo,"正前 a28 深度穿透 · "+raw(lo)+"–"+zero(hi))).join("")+
    (gaps.some(([lo,hi])=>lo<=100&&hi>=100)?button(100,"查看 raw100"):"");
  $("actor-review").hidden=false;
  $("actor-spans").innerHTML=table(["车辆 / 风险",...camNames],Object.entries(data.intervals).map(([id,cams])=>
    [["asset_blocker","缺实例"],["absent_depth","深度穿透"],["missing","疑似漏车"]].map(([kind,label])=>
      "<tr><td>"+id+" "+label+"</td>"+cams.map(spans=>"<td>"+(spans[kind].map(([lo,hi])=>
        button(lo,zero(lo)+(lo===hi?"":"–"+zero(hi)))).join(" ")||"—")+"</td>").join("")+"</tr>").join("")).join(""));
}
function actorFrame(){
  const data=DATA.movies.samples[idx],rows=[];
  data.forEach((camera,i)=>{
    const alerts=[],missingIds=[],absentIds=[],fig=videoPanels[i].canvas.parentElement;
    for(const [id,[total,blocked,core,hit,beyond,missing,asset,absent,weak]] of Object.entries(camera)){
      if(missing)missingIds.push(id);else if(absent)absentIds.push(id);else if(asset)alerts.push(id);
      rows.push('<tr class="'+(missing||asset?"risk":"")+'"><td>'+camNames[i]+" "+id+"</td>"+
        [total,blocked,core,weak!=null?core-weak:"—",hit,beyond].map(x=>"<td>"+x+"</td>").join("")+"</tr>");
    }
    const caption=[missingIds.length?"疑似漏车 "+missingIds.join(" / "):"",absentIds.length?"深度穿透 "+absentIds.join(" / "):"",alerts.length?"缺实例 "+alerts.join(" / "):""].filter(Boolean);
    if(caption.length)fig.dataset.alert=caption.join("　");else delete fig.dataset.alert;
  });
  $("actor-stamp").textContent="车辆射线数 · "+raw(idx);
  const a=data[1].a28;
  $("actor-status").textContent=a&&a[6]?"正前 a28　·　"+(a[2]-a[8])+" 条有效射线中 "+a[4]+" 条穿透，"+a[3]+" 条命中。":"";
  $("actor-counts").innerHTML=rows.length?table(["视角 / 车辆","入画","遮挡","核心","有效","命中","穿透"],rows.join("")):"<p>本帧未采到上述车辆的投影。</p>";
}
function initVideo(){
  if(videoPanels.length)return;
  actorSummary();
  const grid=$("video-grid");
  for(const [ri,role] of ["edited","log"].entries()){
    const name=ri?"原位":"缓转换道";
    for(const [ci,title] of ["俯视图","左前视","正前视","右前视"].entries()){
      const fig=document.createElement("figure"),caption=document.createElement("figcaption");
      const canvas=document.createElement("canvas");
      const path=ci?DATA.movies[role][ci-1]:null;
      fig.style.setProperty("--mobile",ci*2+ri);fig.style.setProperty("--c",ri?blue:teal);
      caption.innerHTML=(path?'<a target="_blank" rel="noopener" href="'+path+'">'+title+' ↗</a>':title)+'<span>'+name+'</span>';
      canvas.width=480;canvas.height=320;canvas.setAttribute("aria-label",name+" · "+title);
      fig.append(caption,canvas);grid.append(fig);
      if(!ci){canvas.id="map-"+role;continue}
      const video=document.createElement("video");
      video.muted=true;video.playsInline=true;video.preload="auto";video.src=path;
      videoPanels.push({canvas,video,path});
    }
  }
}
function seekFrame(v,i){
  return new Promise((resolve,reject)=>{
    const pos=(i+.25)/10;
    function finish(e){
      clearTimeout(timeout);v.removeEventListener("seeked",finish);v.removeEventListener("error",finish);v.removeEventListener("loadedmetadata",seek);
      if(!v.error&&e!==false&&!v.seeking&&v.readyState>=2&&v.videoWidth===480&&v.videoHeight===320&&Math.abs(v.duration-19.9)<.02&&Math.abs(v.currentTime-pos)<.005)resolve();
      else reject(new Error(v.src));
    }
    function seek(){
      if(v.error||(!v.seeking&&v.readyState>=2&&Math.abs(v.currentTime-pos)<.005))return finish();
      v.addEventListener("seeked",finish);
      try{v.currentTime=pos}catch{finish(false)}
    }
    const timeout=setTimeout(()=>finish(false),12000);
    v.addEventListener("error",finish);
    if(v.error||v.readyState>=1)seek();else v.addEventListener("loadedmetadata",seek);
  })
}
function videoMetrics(){
  const d=DATA.movies.depths[idx];
  actorFrame();
  $("movie-state").textContent=raw(idx)+" · 199 × 3 · 35K CPU";
  $("depth").innerHTML='<div><b>道路深度偏差中位数</b><span>同一换道姿态 · 对齐前 → 对齐后</span></div>'+
    d.map(([count,a,b],i)=>{
      const label=camNames[i];
      const metric=count?num(a[0],3)+" → "+num(b[0],3)+" m":"无共同支撑";
      return '<div class="'+(count<100?"risk":"")+'"><b>'+label+'　'+metric+'</b><span>共同投影 '+count+' 点'+(count<100?" · 样本少":"")+'</span></div>'
    }).join("");
  $("movie-note").textContent="画面对照为缓转换道与原位。深度对照仅比较缓转方案的站位对齐前后。";
}
async function drain(){
  const grid=$("video-grid");
  while(movie()&&!movieError){
    const id=serial,target=desired;
    try{await Promise.all(videoPanels.map(p=>seekFrame(p.video,target)))}
    catch(err){
      movieError=true;grid.hidden=true;$("depth").hidden=true;$("actor-review").hidden=true;$("actor-status").hidden=true;
      $("movie-state").textContent="本机视频不可用";
      $("movie-note").textContent="三目视频未完成同步解码，仅展示轨迹。";
      if(movie()){pause();idx=desired;update()}
      break;
    }
    if(id!==serial)continue;
    for(const {canvas,video} of videoPanels)canvas.getContext("2d",{alpha:false}).drawImage(video,0,0);
    for(const c of grid.querySelectorAll("canvas"))c.dataset.raw=target;
    idx=target;grid.dataset.raw=idx;videoMetrics();update();
    break;
  }
  grid.setAttribute("aria-busy","false");
}
function present(i){
  desired=Math.min(198,Math.max(0,i));serial++;
  if(!movie()||movieError){idx=desired;update();return}
  $("seek").value=desired;$("video-grid").setAttribute("aria-busy","true");
  if(!rendering)rendering=drain().finally(()=>{rendering=null});
  return rendering;
}
function update(){
  $("seek").value=idx;$("raw").textContent=raw(idx);$("clock").textContent=num(DATA.time[idx],1)+" s";
  document.querySelectorAll("[data-raw]:is(button)").forEach(el=>el.classList.toggle("active",+el.dataset.raw===idx));
  state();if(!soft())media();draw();
  if(!timer){
    try{history.replaceState(null,"",location.pathname+"?case="+key+"&raw="+idx+(anchor&&branch().shots[idx]?.anchor?"&view=anchor":"")+location.hash)}catch{}
  }
}
function pause(){playEpoch++;clearTimeout(timer);timer=null;$("play").textContent="▶ 播放"}
function jump(i){pause();return present(i)}
$("play").onclick=()=>{
  if(timer){jump(idx);return}
  const epoch=++playEpoch;
  async function step(){
    if(epoch!==playEpoch)return;
    const tick=performance.now();
    await present(idx+1);
    if(epoch!==playEpoch)return;
    if(idx===198){pause();update();return}
    timer=setTimeout(step,Math.max(0,100-(performance.now()-tick)));
  }
  $("play").textContent="Ⅱ 暂停";
  if(idx===198)present(0);
  timer=setTimeout(step,100)
};
$("seek").oninput=e=>jump(Number(e.target.value));
$("prev").onclick=()=>jump(desired-1);$("next").onclick=()=>jump(desired+1);
document.addEventListener("click",e=>{
  const b=e.target.closest("button");if(!b)return;
  if(b.dataset.raw)jump(+b.dataset.raw);
  if(b.dataset.view){anchor=b.dataset.view==="anchor";jump(idx)}
  if(b.dataset.case&&key!==b.dataset.case){pause();anchor=false;key=b.dataset.case;controls();jump(merge()?branch().motion.peak_yaw_raw:32)}
});
document.addEventListener("keydown",e=>{
  if(e.target.id==="seek"||e.altKey||e.ctrlKey||e.metaKey)return;
  if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();jump(desired+(e.key==="ArrowLeft"?-1:1))}
});
const chart=$("plot"),toIndex=e=>Math.round((e.clientX-chart.getBoundingClientRect().left-9)/(chart.clientWidth-19)*198);
chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);jump(toIndex(e))};
chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))jump(toIndex(e))};
window.addEventListener("resize",draw);document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
controls();present(idx);
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = payload()
    source = PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False, allow_nan=False,
                                                 separators=(",",":")).replace("</","<\\/")).encode()
    if not args.check:
        HTML.write_bytes(source)
    require(HTML.read_bytes() == source, "Stale lane replay")
    print(sha(HTML), len(source), {k:len(v["shots"]) for k,v in data["cases"].items()})


if __name__ == "__main__":
    main()

