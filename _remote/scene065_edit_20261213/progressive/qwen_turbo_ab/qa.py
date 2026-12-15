"""Offline layout, data binding and image interaction checks for the paired report."""
import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image

root=Path(sys.argv[1]).resolve()
snap=Path(sys.argv[2]).resolve()
snap.mkdir(exist_ok=True,parents=True)
data=json.loads((root/'evidence.json').read_bytes())
for path,d in data['quality']['files'].items():
    with Image.open(root/path) as im:
        assert im.size==(d['width'],d['height']) and im.mode=='RGB'
        im.verify()
checks=[]
errors=[]
parent_cancellations=[]
def request_failed(req):
    # Navigating away from the dashboard cancels pending video range reads.
    if (req.failure=="net::ERR_ABORTED" and req.resource_type=="media"
            and req.url.startswith((root.parent/"media").as_uri()+"/") and req.url.endswith(".mp4")):
        parent_cancellations.append(req.url.split("/")[-1])
        return
    errors.append([req.url,req.failure,req.resource_type])
with sync_playwright() as pw:
    chrome=pw.chromium.launch(channel="chrome",headless=True)
    for w in (1440,780,375):
        tab=chrome.new_page(viewport=dict(width=w,height=1000))
        tab.on("pageerror",lambda exc:errors.append(str(exc)))
        tab.on("requestfailed",request_failed)
        tab.goto((root.parent/'index.html').as_uri(),wait_until='domcontentloaded')
        link=tab.locator('a[href*="qwen_turbo_ab/index.html"]')
        assert link.count()==1 and link.is_visible()
        assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        tab.wait_for_function("Array.from(document.querySelectorAll('video[src]')).every(v=>v.readyState>=2&&!v.error)")
        link.click()
        tab.wait_for_selector('#gallery img')
        def images():
            tab.wait_for_function("Array.from(document.querySelectorAll('#gallery img')).filter(i=>i.complete&&i.naturalWidth>0).length===3")
            assert tab.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        images()
        assert tab.locator('#ratio').inner_text()==("%.2f×"%data['timing']['static']['speedup'])
        tab.screenshot(path=str(snap/f"view_{w}.png"),full_page=True)
        for frame in ['039','058','077','145']:
            tab.locator('button[data-raw="'+frame+'"]').click()
            for k in ['full','static']+(['car'] if frame=='145' else []):
                tab.locator('button[data-layer="'+k+'"]').click()
                images()
                assert all('/'+frame+'/' in p for p in tab.locator('#gallery img').evaluate_all('imgs=>imgs.map(i=>i.src)'))
                for ver in ('base','turbo'):
                    f=data['summary']['frames'][frame]
                    car=f.get('car'+ver.title(),0)
                    expected={'static':f[ver],'car':car,'full':f[ver]+car}[k]
                    label=tab.locator('#gallery figure[data-model="'+ver+'"] header small').inner_text()
                    assert '%.2f s'%expected in label,(frame,k,ver,label)
                if k=='full':
                    tab.locator('#crop').click()
                    images()
                    tab.locator('#crop').click()
                tab.locator('#split').click()
                tab.wait_for_selector('dialog[open] #surface',state='visible')
                assert tab.locator('#divider').is_visible()
                tab.keyboard.press('ArrowRight')
                tab.locator('#larger').click()
                tab.locator('#close').click()
                tab.locator('#ref').click()
                tab.wait_for_selector('dialog[open] #surface',state='visible')
                tab.locator('#close').click()
                checks.append([w,frame,k])
        tab.locator('#photo').click()
        tab.wait_for_selector('dialog[open] #surface',state='visible')
        tab.keyboard.press('Escape')
        tab.close()
    chrome.close()
assert not errors,errors
print(len(checks),"views,",len(data['quality']['files']),"verified images, no browser errors")
(snap/'browser.json').write_text(json.dumps(dict(views=checks,errors=errors,images=len(data["quality"]["files"]),
    parent_video_reads_cancelled=parent_cancellations),indent=2))
