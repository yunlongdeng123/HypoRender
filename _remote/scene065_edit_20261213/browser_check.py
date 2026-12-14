"""Exercise the local report, including every PNG and the three real H.264 previews."""
from pathlib import Path
from hashlib import sha256
import json
from playwright.sync_api import sync_playwright
from pull import PAGE,D,write

def run(page,width,folder):
    errors=[]
    page.on('pageerror',lambda exc: errors.append(str(exc)))
    page.on('requestfailed',lambda r: errors.append(r.url))
    page.set_default_timeout(7000)
    page.set_viewport_size(dict(width=width,height=940))
    page.goto((PAGE/'index.html').as_uri()+'?key=a9_3&camera=all&mask=1')
    def ready(key,camera='all',count=12):
        page.wait_for_function("""a=>{const g=document.querySelector('#gallery');return g.dataset.key===a[0] &&
            g.dataset.camera===a[1] && g.getAttribute('aria-busy')==='false' && g.querySelectorAll('img').length===a[2]}""",
            arg=[key,camera,count])
        assert page.locator('#error').is_hidden()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.locator('#metrics tr').count()==3
        assert page.locator('#gallery img').evaluate_all('(imgs)=>imgs.every(i=>i.complete && i.naturalWidth===480 && i.naturalHeight===320)')
    ready('a9_3')
    assert page.locator('#gap').inner_text()=='0.65 m'
    assert not page.locator('#history').evaluate('n=>n.open')
    def click(sel):
        page.locator(sel).evaluate('b=>b.click()')
    rows=page.evaluate('window.results.rows')
    visited=set()
    for g in ['E2','E4','E5','a3','E3','rig','E1']:
        click(f'#groups button[data-group="{g}"]')
        for row in rows:
            key=row['key']
            if row['group']!=g and not (key=='base' and g=='E2'):continue
            click(f'#states button[data-key="{key}"]')
            ready(key)
            assert page.locator('#contacts').is_visible()==bool(row['contacts'])
            assert page.locator('#gallery img').evaluate_all('(images,k)=>images.every(i=>i.src.endsWith("/"+k+"/"+i.dataset.camera+"_"+i.dataset.stage+".png"))',key)
            visited.add(key)
    assert len(visited)==31
    click('[data-group="E4"]')
    click('#states [data-key="E4_042"]')
    ready('E4_042')
    click('[data-group="E5"]')
    ready('E5_042')
    click('#prev')
    ready('E5_036')
    click('#next')
    ready('E5_042')
    click('#play')
    ready('E5_048')
    click('#play')
    click('#mask')
    for cam in ['front_left','front_right','front']:
        click(f'#cameras [data-camera="{cam}"]')
        ready('E5_048',cam,3)
    click('[data-group="E2"]')
    ready('a9_3','front',3)
    page.screenshot(path=str(folder/f'desktop_{width}.png'))
    for key,expected in [('queue',[960,320,5.1]),('queue_rig',[1440,640,1.9]),('ego_rig',[1440,640,1.9])]:
        click(f'[data-clip="{key}"]')
        page.wait_for_function("k=>{let v=document.querySelector('video');return v.currentSrc.endsWith(k+'.mp4') && v.readyState>=2}",arg=key)
        dims=page.locator('video').evaluate('v=>[v.videoWidth,v.videoHeight,v.duration]')
        assert dims==expected,dims
        page.locator('video').evaluate('v=>v.play()')
        page.wait_for_function("document.querySelector('video').currentTime>.1")
        page.locator('video').evaluate('v=>v.pause()')
    assert not errors,errors
    return dict(width=width,states=len(visited),images=12*len(visited),clips=3,errors=errors)

if __name__=='__main__':
    out=D/'checks/browser'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
        for width in (1440,780,375):
            page=browser.new_page()
            rows.append(run(page,width,out))
            print(rows[-1],flush=True)
            page.close()
        version=browser.version
        browser.close()
    files={f:sha256((PAGE/f).read_bytes()).hexdigest() for f in ('index.html','style.css','report.js','data.js')}
    write(D/'checks/browser.json',(json.dumps(dict(passed=True,chrome=version,results=rows,sha256=files),indent=2)+'\n').encode())
