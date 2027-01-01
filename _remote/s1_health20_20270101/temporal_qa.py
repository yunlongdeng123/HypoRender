"""Offline Edge playback evidence for the three original diagnostic MP4s.

python -B temporal_qa.py <viewer folder> <receipt.json> [--seconds 4] [--disable-gpu]

ffprobe only reads stream headers. Edge decodes the actual local files. The
timed section does not read pixels or take screenshots. Canvas updates and
media timestamps are measured separately from nominal playback speed.
"""
import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright


FILES = ("front.mp4", "left.mp4", "right.mp4")
VIEWPORT = {"width": 1536, "height": 1040}


def inspect_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    info = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    if path.suffix == ".mp4":
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,pix_fmt",
            "-of", "json", str(path)
        ], timeout=30)
        stream, = json.loads(probe)["streams"]
        assert (stream["codec_name"], stream["width"], stream["height"]) == ("h264", 2880, 1920)
        assert Fraction(stream["avg_frame_rate"]) == 10 and int(stream["nb_frames"]) == 199
        info["stream"] = stream
    return info


def check_lock(page, frame=None, cam=0, mode="single"):
    page.wait_for_function("""([i,k,m]) => {
        const w = document.querySelector('#wall')?.dataset;
        return w && (w.state==='error' || (w.state==='paused' && w.mode===m &&
            +w.cam===k && (i===null || +w.frame===i)));
    }""", arg=[frame, cam, mode])
    data = page.evaluate("""() => ({
        wall: {...document.querySelector('#wall').dataset},
        canvases: [...document.querySelectorAll('#wall canvas[data-cam]')].map(c=>+c.dataset.frame),
        videos: [...document.querySelectorAll('#sources video')].map(v=>({
            file: v.currentSrc.split('/').pop(), paused:v.paused, t:v.currentTime,
            size:[v.videoWidth,v.videoHeight], ready:v.readyState, error:v.error?.message || null
        })), error:document.querySelector('#alert')?.textContent || ''
    })""")
    assert data["wall"]["state"] == "paused", data
    i = int(data["wall"]["frame"])
    assert data["canvases"] == [i, i, i] and 0 <= i < 199, data
    assert [v["file"] for v in data["videos"]] == list(FILES)
    for video in data["videos"]:
        assert video["paused"] and video["ready"] >= 2 and not video["error"], video
        assert video["size"] == [2880, 1920] and abs(video["t"] - (i + .5) / 10) < .002, video
    return data


def deep_link(page, uri, **params):
    fragment = urlencode(params)
    page.goto(uri + "#" + fragment, wait_until="domcontentloaded")
    snap = check_lock(page, params["frame"], params["cam"], params.get("mode", "single"))
    if "x" in params:
        z = params["zoom"]
        assert float(snap["wall"]["zoom"]) == z, snap
        for key in ("x", "y"):
            value = min(1 - .5/z, max(.5/z, params[key]))
            assert abs(float(snap["wall"]["c" + key]) - value) < 1e-5, snap
    return {"fragment": fragment, "lock": snap}


# Log drawImage sources for both direct video draws and buffered camera
# composites. The last observed video callback is a timestamp proxy. Do not
# treat it as proof of the exact pixel content or as a compositor fence.
MEASURE = r"""async duration => {
    const wall=document.querySelector('#wall'), play=document.querySelector('#play');
    const videos=[...document.querySelectorAll('#sources video')];
    const visible=[...wall.querySelectorAll('canvas[data-cam]')].filter(c=>c.clientWidth>0);
    const active=visible.map(c=>+c.dataset.cam), fps=HEALTH.fps;
    const first=+wall.dataset.frame, drawMap=new WeakMap(), records=[], states=[], offsets=[];
    const proto=CanvasRenderingContext2D.prototype, orig=proto.drawImage;
    const media=videos.map(v=>({last:null, calls:0, ticket:null, draws:0}));
    const quality=v=>{const q=v.getVideoPlaybackQuality();return [q.totalVideoFrames,q.droppedVideoFrames]};
    const quality0=videos.map(quality), startTime=videos.map(v=>v.currentTime);
    for(const k of active){
        const v=videos[k], s=media[k];
        if(v.requestVideoFrameCallback){
            const cb=(now,meta)=>{
                s.calls++;s.last=Math.round(meta.mediaTime*fps);s.ticket=v.requestVideoFrameCallback(cb);
            };
            s.ticket=v.requestVideoFrameCallback(cb);
        }
    }
    proto.drawImage=function(src,...args){
        const value=orig.call(this,src,...args);
        let input=drawMap.get(src);
        if(src instanceof HTMLVideoElement){
            const k=+src.dataset.cam;
            input={cam:k,rvfc:media[k].last,seq:++media[k].draws};
        }
        if(input)drawMap.set(this.canvas,input);
        return value;
    };
    let previous=first, state='paused', started=null;
    const t0=performance.now(), elapsed=()=>+(performance.now()-t0).toFixed(2);
    function check(){
        const now=elapsed(), f=+wall.dataset.frame;
        if(state!==wall.dataset.state){
            state=wall.dataset.state; states.push([now,state,f]);
            if(state==='playing' && started===null)started=now;
        }
        if(f===previous)return;
        previous=f;
        const paint=visible.map(c=>{
            const src=drawMap.get(c);
            return [+c.dataset.cam,+c.dataset.frame,src?.cam??null,src?.seq??null,src?.rvfc??null];
        });
        records.push([now,f,paint]);
    }
    const observer=new MutationObserver(check);
    observer.observe(wall,{attributes:true,attributeFilter:['data-frame','data-state']});
    const timer=setInterval(()=>{
        if(wall.dataset.state==='playing'){
            const times=active.map(k=>videos[k].currentTime);
            offsets.push(+(1000*(Math.max(...times)-Math.min(...times))).toFixed(2));
        }
    },50);
    try {
        play.click();
        await new Promise(resolve=>setTimeout(resolve,duration));
        check();
        const ms=elapsed(), last=+wall.dataset.frame;
        const decode=active.map(k=>{
            const v=videos[k], q=quality(v);
            return {cam:k,rate:v.playbackRate,callbacks:media[k].calls,drawCalls:media[k].draws,
                mediaAdvance:+(v.currentTime-startTime[k]).toFixed(5),
                totalVideoFrames:q[0]-quality0[k][0],droppedVideoFrames:q[1]-quality0[k][1],
                error:v.error?.message||null};
        });
        return {ms,first,last,active,started,states,records,decode,offsets};
    } finally {
        observer.disconnect();clearInterval(timer);proto.drawImage=orig;
        for(const k of active)if(media[k].ticket!==null)videos[k].cancelVideoFrameCallback(media[k].ticket);
        if(['playing','seeking'].includes(wall.dataset.state))play.click();
    }
}"""


def summarize(run):
    rows, active = run["records"], run["active"]
    elapsed = run["ms"] / 1000
    offsets = sorted(run["offsets"])
    previous, last_ms = run["first"], 0
    gaps, mismatches, stale, missing, skips, backward = [], 0, 0, 0, 0, 0
    last_seq = {cam: -1 for cam in active}
    callback_rows, callback_max, callback_miss = 0, 0, 0
    for ms, frame, drawings in rows:
        gaps.append(ms - last_ms)
        backward += int(frame < previous)
        skips += max(0, frame - previous - 1)
        previous, last_ms = frame, ms
        if [col[0] for col in drawings] != active:
            missing += 1
        observed = []
        for cam, label, src, seq, stamp in drawings:
            mismatches += int(frame != label or src != cam)
            if seq is None or seq == last_seq.get(cam):
                stale += 1
            last_seq[cam] = seq
            if stamp is not None:
                observed.append(stamp)
        if len(observed) == len(active):
            callback_rows += 1
            callback_max = max(callback_max, max(observed) - min(observed))
            callback_miss += int(any(stamp != frame for stamp in observed))
    gaps.append(run["ms"] - last_ms)
    return dict(
        wall_seconds=round(elapsed, 5), timeline_rate=round((run["last"] - run["first"]) / (10 * elapsed), 4),
        drawn_fps=round(len(rows) / elapsed, 3), published_frames=len(rows), skipped_frames=skips,
        backwards=backward, first_draw_ms=rows[0][0] if rows else None,
        maximum_gap_ms=round(max(gaps), 2), relocks=sum(s == "seeking" for _, s, _ in run["states"][1:]),
        label_or_source_mismatches=mismatches, missing_canvases=missing, stale_draws=stale,
        clock_samples=len(offsets), clock_skew_max_ms=max(offsets, default=None),
        clock_skew_p95_ms=offsets[math.ceil(.95 * len(offsets)) - 1] if offsets else None,
        callback_comparable=callback_rows, callback_label_differences=callback_miss,
        callback_max_spread_frames=callback_max if callback_rows else None)


def run_suite(page, root, receipt, seconds):
    uri = (root / "index.html").as_uri()
    links = receipt["deep_links"]
    links.append(deep_link(page, uri, cam=1, frame=172))
    links.append(deep_link(page, uri, cam=2, frame=79, mode="triple", x=.25, y=.35, zoom=3))
    example = page.evaluate("""() => HEALTH.events.find(e=>Number.isFinite(e.x) && Number.isFinite(e.y)
        && e.i!==79 && e.i!==45) || null""")
    if example:
        event = deep_link(page, uri, cam=example["cam"], frame=example["i"], kind=example["kind"])
        links.append(event)
        assert float(event["lock"]["wall"]["zoom"]) > 1, event
    assert page.evaluate("HEALTH.fps===10 && HEALTH.frames===199")
    print("PASS deep links", len(links), flush=True)
    for mode, active in (("single", [0]), ("triple", [0, 1, 2])):
        entry = receipt["benchmarks"][mode] = {}
        entry["start"] = deep_link(page, uri, cam=0, frame=45, mode=mode, zoom=1)
        page.select_option("#speed", "1")
        assert float(entry["start"]["lock"]["wall"]["zoom"]) == 1
        trace = entry["trace"] = page.evaluate(MEASURE, seconds * 1000)
        metrics = entry["metrics"] = summarize(trace)
        print(mode, json.dumps(metrics), flush=True)
        entry["stop"] = check_lock(page, cam=0, mode=mode)
        assert trace["active"] == active and trace["last"] > trace["first"]
        assert all(d["rate"] == 1 and not d["error"] and d["mediaAdvance"] > 0 for d in trace["decode"])
        assert metrics["published_frames"] and not any(metrics[k] for k in (
            "backwards", "missing_canvases", "stale_draws", "label_or_source_mismatches"))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--seconds", type=float, default=4)
    cli.add_argument("--disable-gpu", action="store_true")
    opts = cli.parse_args()
    if not 3 <= opts.seconds <= 5:
        cli.error("--seconds must be 3 to 5")
    root, out = opts.folder.resolve(), opts.receipt.resolve()
    if out.suffix.lower() != ".json":
        cli.error("Expected an output JSON file")
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(status="FAIL", utc=datetime.now(timezone.utc).isoformat(), files={},
                   viewport=VIEWPORT, requested_seconds=opts.seconds, disable_gpu=opts.disable_gpu,
                   format="draw records = [ms after play, frame, [[canvas, label, video, draw serial, last callback frame]]]",
                   timing="Includes startup. Distinct published canvas updates per wall second, not monitor refreshes. "
                          "Callbacks are approximate source timestamps. Decoder clocks sampled every 50 ms during play.",
                   deep_links=[], benchmarks={}, errors=[])
    try:
        for name in ("index.html", "data.js", *FILES):
            receipt["files"][name] = inspect_file(root / name)
        with sync_playwright() as driver:
            browser = driver.chromium.launch(channel="msedge", headless=True,
                                              args=["--disable-gpu"] if opts.disable_gpu else [])
            try:
                receipt["edge"] = browser.version
                page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1, offline=True)
                page.on("pageerror", lambda error: receipt["errors"].append(str(error)))
                page.set_default_timeout(22000)
                run_suite(page, root, receipt, opts.seconds)
                assert not receipt["errors"], receipt["errors"]
            finally:
                browser.close()
        receipt["status"] = "PASS"
    except Exception as error:
        receipt["errors"].append(repr(error))
        raise
    finally:
        out.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, sort_keys=True,
                                  separators=(",", ":")) + "\n", encoding="utf-8")
    print("PASS offline native video progression and synchronization checks", flush=True)


if __name__ == "__main__":
    main()
