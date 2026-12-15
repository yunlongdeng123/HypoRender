"""Local page verification with installed Chrome and D-drive media."""
from pathlib import Path
import json,time
from playwright.sync_api import sync_playwright
from tri_receive import BASE,META,MEDIA,CAM,sha,write,require
def run():
    errs=[]
    checks=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="chrome",headless=True,args=["--allow-file-access-from-files"])
        p=browser.new_page(viewport={"width":1500,"height":1000})
        p.on("pageerror",lambda e:errs.append(str(e)))
        p.goto((BASE/"full.html").resolve().as_uri())
        p.wait_for_selector("#views[data-raw='58']",timeout=20000)
        require(p.locator("#cases tbody tr").count()==22,"Missing tests")
        layouts=[(1500,0),(900,1),(390,2)]
        if p.locator("#choose button").count()==4:layouts.append((1280,3))
        for width,idx in layouts:
            p.set_viewport_size({"width":width,"height":1000})
            p.locator("#choose button").nth(idx).click()
            p.wait_for_selector("#views:not(.reveal)")
            require(p.evaluate("document.body.scrollWidth<=innerWidth+1"),"Page overflow")
            for i in (0,58,96,145,198):
                p.evaluate("i=>{const x=document.querySelector('#slider');x.value=i;x.dispatchEvent(new Event('input'))}",i)
                p.wait_for_function("i=>document.querySelector('#views').dataset.raw==String(i)&&document.querySelector('#offline').hidden",arg=i,timeout=12000)
                sums=p.evaluate("""()=>Array.from(document.querySelectorAll('#views canvas'),c=>{
                 let a=c.getContext('2d').getImageData(0,0,832,480).data,h=1;
                 for(let j=0;j<a.length;j+=652)h=(Math.imul(31,h)+a[j])>>>0;
                 return h})""")
                require(len(sums)==8 and len(set(sums[1:4]))==3 and len(set(sums[5:]))==3,"Empty or duplicated camera")
                checks.append([width,idx,i,sums])
            p.locator("#filters button").nth((idx+1)%4).click()
            require(p.locator("#cases tbody tr").count()==[15,4,3,22][idx],"Filter")
            if idx==3:
                require("a7" in p.locator("#phase").inner_text(),"R16 identity")
            p.locator("#play").click()
            p.wait_for_function("()=>Number(document.querySelector('#views').dataset.raw)<198")
            p.locator("#play").click()
        browser.close()
    require(not errs,str(errs))
    result=dict(verified=True,chrome=True,errors=errs,checks=checks,files={f:sha(BASE/f) for f in ("full.html","full.js","bev.js")})
    write(META/"tri_full_browser.json",json.dumps(result,indent=1).encode())
    print(len(checks),"synchronized states, 8 canvases, filters and playback OK")
if __name__=="__main__":run()
