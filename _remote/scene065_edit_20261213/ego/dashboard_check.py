"""Exercise the delivered file:// dashboard, including frame synchronization."""
from __future__ import annotations

import base64
import json
import subprocess
from io import BytesIO

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from dashboard import PAGE, RAW, CAMS, sha, require


WIDTHS = (1440, 780, 375)
ANCHORS = (0, 36, 62, 70, 80, 108, 198)


def settle(page):
    page.wait_for_function("""() => view === 'cpu' ?
        Array.from(document.querySelectorAll('.still img')).every(i=>i.complete && i.naturalWidth===480) :
        loaded() && document.querySelector('#timeline').getAttribute('aria-busy')==='false' &&
        document.querySelector('#timeline').dataset.raw === String(raw)""", timeout=15000)
    require(page.locator("#error").is_hidden(), page.locator("#error").inner_text())
    require(page.evaluate("document.documentElement.scrollWidth <= innerWidth"), page.url)
    require(page.evaluate("""() => $$('.chart').every(el=>el.querySelectorAll('.cursor path').length===1
        && !el.innerHTML.includes('NaN') && el.getAttribute('aria-valuenow') === String(raw))"""), page.url)


def scrub(page, frame):
    page.locator("#time").evaluate("""(el,i)=>{el.value=i;
         el.dispatchEvent(new Event('input'))}""", frame)
    settle(page)
    require(page.locator("#clock").inner_text().startswith(f"raw{frame:03d}"), frame)
    if page.evaluate("view==='motion'"):
        require(page.evaluate("""() => {
          const ok=$$('#boxes rect').every((el,i)=>{
            const [x,y,X,Y]=B[plotIds[i]].rows[raw][6];
            return Math.abs(el.x.baseVal.value-(x+.5)*832/480)<.001 &&
              Math.abs(el.y.baseVal.value-((y+.5)*555/320-38))<.001 &&
              Math.abs(el.width.baseVal.value-(X-x)*832/480)<.001 &&
              Math.abs(el.height.baseVal.value-(Y-y)*555/320)<.001
          });
          return ok && $$('#boxes rect').length===order.length && $('#map').querySelectorAll('polyline').length>5
            && !$('#map').innerHTML.includes('NaN')
        }"""), ("Projection", frame))


def verify_pixels(page, frame, reference):
    """Check the paused native video frame against an independent ffmpeg decode."""
    page.evaluate("() => new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))")
    shots = page.evaluate("""() => videos().map(v=>{
        const c=document.createElement('canvas');
        c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);
        return [v.dataset.key||'original',c.toDataURL('image/png').split(',')[1]];
    })""")
    errors = []
    for key, encoded in shots:
        image = np.asarray(Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB"))
        if (key, frame) not in reference:
            source = reference["paths"][key]
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(frame/10),
                                           "-i", str(source), "-frames:v", "1",
                                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            reference[key, frame] = np.frombuffer(raw, np.uint8).reshape(image.shape)
        err = float(np.abs(image.astype(float) - reference[key, frame]).mean())
        require(err < 5, ("Browser video differs", key, frame, err))
        errors.append(round(err, 4))
    return errors


def exercise(browser, width, data, reference):
    page = browser.new_page(viewport=dict(width=width, height=980))
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("requestfailed", lambda req: errors.append(req.url) if req.resource_type!="media" else None)
    url = (PAGE/"index.html").resolve().as_uri()
    page.goto(url)
    settle(page)
    summary = dict(width=width, initial=page.evaluate("view"), stills=0,
                   motion=0, switches=0, clip_seeks=0, frame_errors=[])
    if data["videos"]:
        require(page.evaluate("view==='video'"), "Missing video default")
        for r in ANCHORS:
            scrub(page, r)
            summary["clip_seeks"] += 1
            if width == WIDTHS[0]:
                summary["frame_errors"].extend(verify_pixels(page, r, reference))
        page.locator("#play").click()
        page.wait_for_function("raw>1 && raw<100", timeout=5000)
        page.locator("#play").click()
        settle(page)
        require(page.evaluate("!playing"), "Playback pause")
        if "counterfactual" in data["videos"]:
            page.locator("[data-mode=causal]").click()
            page.locator("[data-view=video]").click()
            require(page.evaluate("group==='combined' && order.join(',')==='replay_brake,idm_base,idm_brake'"),
                    "Unexpected causal panels")
            for r in ANCHORS:
                scrub(page, r)
                summary["clip_seeks"] += 1
                if width == WIDTHS[0]:
                    summary["frame_errors"].extend(verify_pixels(page, r, reference))
            for group in ["contrast", "paired"]:
                page.locator(f"[data-group={group}]").click()
                page.locator("[data-view=video]").click()
                require(page.locator(".strip video").count() == 2, "Expected two independent clips")
                for r in (36, 80, 119):
                    scrub(page, r)
                    summary["clip_seeks"] += 1
                    if width == WIDTHS[0]:
                        summary["frame_errors"].extend(verify_pixels(page, r, reference))
            page.locator("[data-mode=profiles]").click()
    if data["media"]:
        page.locator("[data-view=cpu]").click()
        settle(page)
        for cam in [*CAMS, "triple"]:
            page.locator(f"[data-cam={cam}]").click()
            settle(page)
            require(page.locator(".still img").count() == (9 if cam == "triple" else 3), cam)
        page.locator(".still img").first.click()
        require(page.locator("#large").is_visible(), "Lightbox not open")
        page.keyboard.press("Escape")
        active = set()
        for mode in ("profiles", "causal"):
            page.locator(f"[data-mode={mode}]").click()
            page.locator("[data-view=cpu]").click()
            for k in data[mode]:
                page.locator(f"[data-select={k}]").click()
                settle(page)
                require(page.evaluate("raw") == RAW, "Wrong still time")
                active.update(page.locator(".still img").evaluate_all("imgs=>imgs.map(i=>i.getAttribute('src'))"))
        expected = {path for group in data["media"].values() for path in group.values()}
        require(active == expected, f"Missing stills {expected - active}")
        summary["stills"] = len(active)
    page.goto(url + "?view=motion&case=fast4&raw=080")
    settle(page)
    require(page.evaluate("key==='fast4' && raw===80 && view==='motion'"), "Profile permalink")
    page.locator("#zoom").click()
    page.locator("#extent").click()
    require(page.evaluate("zoom && fixed"), "Zoom controls")
    page.locator("#extent").click()
    page.locator("[data-metric='2']").click()
    require(page.evaluate("measure===2"), "Gap metric")
    for r in ANCHORS:
        scrub(page, r)
        summary["motion"] += 1
        if width == WIDTHS[0]:
            summary["frame_errors"].extend(verify_pixels(page, r, reference))
    for mode, groups in [("profiles", ["four", "two", "stop"]),
                         ("causal", ["contrast", "paired", "delay"])]:
        page.locator(f"[data-mode={mode}]").click()
        for group in groups:
            page.locator(f"[data-group={group}]").click()
            for k in page.locator("#case option").evaluate_all("opts=>opts.map(o=>o.value)"):
                page.locator("#case").select_option(k)
                settle(page)
                require(page.evaluate("key") == k, ("Choice", k))
                summary["switches"] += 1
    page.goto(url + "?view=motion&case=idm_brake&compare=paired&raw=038")
    settle(page)
    require(page.evaluate("key==='idm_brake' && ref==='idm_base' && raw===38"), "Pair permalink")
    page.locator("#pair-detail summary").click()
    require(page.locator("#pairs tr").count() == 5, "Causal contrasts")
    settle(page)
    page.locator("#next").click()
    settle(page)
    require(page.evaluate("raw===39"), "Arrow navigation")
    page.locator(".chart").first.click(position=dict(x=90, y=45))
    settle(page)
    require(page.evaluate("raw!==39"), "Plot navigation")
    page.locator("#play").click()
    page.wait_for_function("playing && raw>1", timeout=5000)
    page.locator("#play").click()
    settle(page)
    require(not errors, errors)
    page.close()
    return summary


def main():
    path = PAGE/"data.js"
    data = json.loads(path.read_text("utf8").removeprefix("window.egoData=").rstrip(";\n"))
    paths = {"original": PAGE/data["video"], **{k: PAGE/v for k, v in data["videos"].items()}}
    ref = dict(paths=paths)
    with sync_playwright() as d:
        browser = d.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu", "--allow-file-access-from-files"])
        result = dict(dashboard=sha(PAGE/"index.html"), data=sha(path), browser=browser.version,
                      widths=[exercise(browser, w, data, ref) for w in WIDTHS],
                      frame_errors="Chrome paused RGB vs ffmpeg mean absolute 8-bit difference",
                      anchors=ANCHORS, verified=True)
        browser.close()
    output = json.dumps(result, indent=2, allow_nan=False)+"\n"
    (PAGE/"checks/dashboard.json").write_bytes(output.encode())
    print(output)


if __name__ == "__main__":
    main()
