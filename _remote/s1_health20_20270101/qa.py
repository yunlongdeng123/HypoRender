"""Check the exported offline sequence in a stock headless Edge profile.

Usage: python -B qa.py <viewer folder> <screenshot folder>
"""
import argparse
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageStat
from playwright.sync_api import sync_playwright


FILES = ("front.mp4", "left.mp4", "right.mp4")
DESKTOP = dict(width=1536, height=1040)
STATE = """() => ({
    wall: {...document.querySelector('#wall')?.dataset},
    videos: Array.from(document.querySelectorAll('video'), v => ({
        file: v.currentSrc.split('/').pop(), size: [v.videoWidth, v.videoHeight],
        duration: v.duration, t: v.currentTime, ready: v.readyState, paused: v.paused,
        seeking: v.seeking, error: v.error && [v.error.code, v.error.message]
    })),
    canvases: Array.from(document.querySelectorAll('#wall canvas[data-cam]'), c => ({
        cam: c.dataset.cam, i: c.dataset.frame, w: c.width, h: c.height,
        visible: c.getBoundingClientRect().width > 0 && c.getBoundingClientRect().height > 0
    }))
})"""


def exercise(p, out, errors):
    def snapshot(name):
        p.evaluate("window.scrollTo(0, 0)")
        p.screenshot(path=str(out / (name + ".png")), animations="disabled")

    def sanity():
        assert not errors, errors
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Horizontal overflow"
        assert not re.search(r"\b(?:undefined|NaN|Infinity)\b|__DATA__", p.locator("body").inner_text())

    def lock(i=None, mode=None, cam=None):
        p.wait_for_function("""([i, mode, cam]) => {
            const w = document.querySelector('#wall')?.dataset;
            return w && w.state === 'paused' && (i === null || +w.frame === i)
                && (!mode || w.mode === mode) && (cam === null || +w.cam === cam);
        }""", arg=[i, mode, cam])
        p.wait_for_function("""() => Array.from(document.querySelectorAll('video')).every(
            v => v.paused && !v.seeking && v.readyState >= 2)""")
        state = p.evaluate(STATE)
        w = state["wall"]
        frame = int(w["frame"])
        assert 0 <= frame < 199 and float(w["zoom"]) >= 1, state
        assert int(p.input_value("#frame")) == int(p.input_value("#seek")) == frame, state
        assert sorted(v["file"] for v in state["videos"]) == sorted(FILES), state
        for v in state["videos"]:
            assert v["size"] == [2880, 1920] and not v["error"], state
            assert abs(v["duration"] - 19.9) < .05, state
            assert abs(v["t"] - (frame + .5) / 10) < .0499, state
        assert sorted(c["cam"] for c in state["canvases"]) == ["0", "1", "2"], state
        visible = [c for c in state["canvases"] if c["visible"]]
        assert sorted(c["cam"] for c in visible) == (
            ["0", "1", "2"] if w["mode"] == "triple" else [w["cam"]]), state
        assert all(c["w"] and c["h"] and int(c["i"]) == frame for c in state["canvases"]), state
        assert not errors, errors
        return frame

    def jump(i):
        p.fill("#frame", str(i))
        p.press("#frame", "Enter")
        lock(i)

    def seek(i):
        p.locator("#seek").evaluate("""(e, i) => {
            e.value = i;
            for (const name of ['input', 'change']) e.dispatchEvent(new Event(name, {bubbles:true}));
        }""", i)
        lock(i)

    def single(cam, i):
        p.click(f'#cameraBar [data-cam="{cam}"]')
        lock(i, "single", cam)

    def signal(cam):
        shot = p.locator(f'#wall canvas[data-cam="{cam}"]').screenshot()
        with Image.open(io.BytesIO(shot)) as im:
            # A paused canvas must contain decoded image detail, even from file://.
            assert min(im.size) > 64 and max(ImageStat.Stat(im).stddev[:3]) > 4, cam
        return shot

    def zoom():
        return float(p.get_attribute("#wall", "data-zoom"))

    def filter_options(selector):
        return p.locator(selector + " option").evaluate_all("els => els.map(e=>e.value)")

    p.wait_for_function("() => window.HEALTH && document.querySelector('#wall')")
    meta = p.evaluate("""() => {
        const h = window.HEALTH;
        return {
            fps: h.fps, frames: h.frames, events: h.events,
            cameras: h.cameras.map(c => [c.name, c.file, c.rows.map(r => r.i)])
        };
    }""")
    assert meta["fps"] == 10 and meta["frames"] == 199
    assert [c[1] for c in meta["cameras"]] == list(FILES)
    assert all(name and indices == list(range(199)) for name, _, indices in meta["cameras"])
    events = meta["events"]
    for e in events:
        assert e["cam"] in range(3) and e["i"] in range(199) and e["kind"], e
        if e.get("x") is not None or e.get("y") is not None:
            assert 0 <= e["x"] <= 1 and 0 <= e["y"] <= 1, e

    lock(0)
    sanity()
    snapshot("overview")
    print("PASS metadata, initial lock and 3 native video decoders", flush=True)
    single(0, 0)
    front0 = signal(0)
    jump(79)
    assert front0 != signal(0), "Frame 79 is identical to frame 0"
    p.click("#prev")
    lock(78)
    p.click("#next")
    lock(79)
    p.click("#triple")
    lock(79, "triple")
    assert p.get_attribute("#triple", "aria-pressed") == "true"
    assert len({signal(cam) for cam in range(3)}) == 3, "Duplicated camera canvas"
    snapshot("triple_079")
    seek(198)
    p.click("#prev")
    lock(197)
    p.click("#next")
    lock(198)
    seek(0)
    seek(154)
    for cam in (2, 0, 1):
        single(cam, 154)
        signal(cam)
    jump(172)
    snapshot("left_172")
    print("PASS three cameras, frame stepping, slider, first and final frame", flush=True)

    p.click("#reset")
    assert zoom() == 1
    p.click("#zoomIn")
    before = zoom()
    assert before > 1
    p.click("#zoomOut")
    assert zoom() < before
    p.click("#zoomIn")
    p.click("#reset")
    assert zoom() == 1
    lock(172)
    assert {"0.5", "1", "2"} <= set(filter_options("#speed"))
    for speed in ("2", "0.5", "1"):
        p.select_option("#speed", speed)
        assert p.input_value("#speed") == speed
    seek(45)
    p.click("#triple")
    lock(45, "triple")
    p.select_option("#speed", "0.5")
    p.click("#play")
    p.wait_for_function("""() => {
        const w = document.querySelector('#wall').dataset;
        return w.state === 'playing' && +w.frame >= 47;
    }""")
    p.click("#play")
    stopped = lock(mode="triple")
    assert stopped >= 47
    p.wait_for_timeout(300)
    lock(stopped, "triple")
    p.select_option("#speed", "1")
    print("PASS zoom, playback and synchronized pause", stopped, flush=True)

    single(0, stopped)
    assert {"all", "0", "1", "2"} <= set(filter_options("#filterCam"))
    assert {"all", *(e["kind"] for e in events)} <= set(filter_options("#filterKind"))
    buttons = p.locator("#events button")
    for cam in range(3):
        p.select_option("#filterCam", str(cam))
        p.select_option("#filterKind", "all")
        subset = [e for e in events if e["cam"] == cam]
        assert bool(buttons.count()) == bool(subset), cam
        assert buttons.evaluate_all("(els,c) => els.every(b => +b.dataset.cam === c)", cam)
    p.select_option("#filterCam", "all")
    if events:
        e = next((v for v in events if v.get("x") is not None), events[0])
        p.select_option("#filterCam", str(e["cam"]))
        p.select_option("#filterKind", e["kind"])
        rows = buttons.evaluate_all("els => els.map(b=>[+b.dataset.cam,+b.dataset.i,b.dataset.kind])")
        expected = {(r["cam"], r["i"], r["kind"]) for r in events}
        assert rows and all(c == e["cam"] and k == e["kind"] and (c, i, k) in expected
                            for c, i, k in rows), rows
        selected = next((j for j, r in enumerate(rows) if r[1] == e["i"]), 0)
        cam, frame, kind = rows[selected]
        buttons.nth(selected).click()
        lock(frame, "single", cam)
        if all(r.get("x") is not None for r in events
               if (r["cam"], r["i"], r["kind"]) == (cam, frame, kind)):
            assert zoom() > 1, "Located event was not magnified"
        snapshot("event")
        p.click("#reset")
    p.select_option("#filterCam", "all")
    p.select_option("#filterKind", "all")
    sanity()
    print("PASS filters and available event targets", len(events), flush=True)

    single(0, lock())
    jump(154)
    for width in (1024, 768, 390):
        p.set_viewport_size({"width": width, "height": 900})
        lock(154, "single", 0)
        sanity()
    snapshot("mobile")
    p.click("#triple")
    lock(154, "triple")
    sanity()
    snapshot("mobile_triple")
    print("PASS responsive layout", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("screenshots", type=Path)
    args = parser.parse_args()
    root, out = args.folder.resolve(), args.screenshots.resolve()
    for name in ("index.html", "data.js", *FILES):
        f = root / name
        assert f.is_file() and f.stat().st_size, f
    out.mkdir(parents=True, exist_ok=True)
    errors = []

    def failure(request):
        # Native media seeks can cancel an in-flight byte-range request.
        if request.resource_type == "media" and request.failure == "net::ERR_ABORTED":
            return
        errors.append((request.url, request.failure))

    with sync_playwright() as w:
        browser = w.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        try:
            p = browser.new_page(viewport=DESKTOP, device_scale_factor=1, offline=True)
            p.set_default_timeout(20000)
            p.on("pageerror", lambda exc: errors.append(str(exc)))
            p.on("requestfailed", failure)
            p.goto((root / "index.html").as_uri(), wait_until="domcontentloaded")
            try:
                exercise(p, out, errors)
                assert not errors, errors
            except Exception:
                print("FAIL", json.dumps({"state": p.evaluate(STATE), "errors": errors},
                                         ensure_ascii=True), flush=True)
                p.screenshot(path=str(out / "failure.png"), timeout=5000)
                raise
        finally:
            browser.close()
    print("PASS offline viewer")


if __name__ == "__main__":
    main()
