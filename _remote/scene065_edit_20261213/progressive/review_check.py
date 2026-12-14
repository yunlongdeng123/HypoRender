"""Inspect real local page controls, per-frame file names and Chrome decoding."""
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright
from review_data import ROOT, put, read, CHECKS, sha, CAM, require, name

def run(shots=None):
    url=(ROOT/"index.html").resolve().as_uri()
    meta=read(CHECKS/"preview.json")
    all_files={x["file"] for x in meta["rows"]}
    pages={}
    if shots:
        shots.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="chrome",headless=True)
        for width in (1440,780,375):
            page=browser.new_page(viewport=dict(width=width,height=1000),reduced_motion="reduce")
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("requestfailed",lambda r:errors.append(r.url))
            page.goto(url)
            page.wait_for_selector("#gallery img")
            checks=page.evaluate("""async () => {
              const files=new Set(), get=s=>document.querySelector(s);
              let states=0, n=0;
              for(const [group, params] of Object.entries(PREVIEW.groups)){
                get('[data-group="'+group+'"]').click();
                for (let size of (['park','matched'].includes(group)?['05','10']:[''])){
                  if (size) get('[data-size="'+size+'"]').click();
                  for(let cam of ['front','front_left','front_right','triple']){
                    get('[data-camera="'+cam+'"]').click();
                    for(let raw of params.frames){
                      get('[data-raw="'+raw+'"]').click();
                      let imgs=Array.from(document.querySelectorAll('#gallery img'));
                      let names=['log',...params.cases.filter(s=>!size||s.endsWith(size))];
                      const cams=cam==='triple'?['front_left','front','front_right']:[cam];
                      let expected=names.flatMap(x=>cams.map(y=>x+'_'+y+'_'+('00'+raw).slice(-3)+'.png'));
                      if(expected.length!==imgs.length) throw Error('missing view');
                      await Promise.all(imgs.map(i=>i.decode()));
                      imgs.forEach((img,i)=>{
                        if(img.naturalWidth!==480 || img.naturalHeight!==320 || !img.clientWidth ||
                          !img.src.endsWith('/'+expected[i])) throw Error(img.src);
                        files.add(expected[i]); n++;
                      });
                      if(document.documentElement.scrollWidth>innerWidth ||
                         get('#stamp').textContent.slice(0,6)!=='raw'+('00'+raw).slice(-3) ||
                         (group!=='delete' && (!get('#chart svg') || get('#chart').innerHTML.includes('NaN'))))
                         throw Error('layout or marker '+group+' '+cam+' '+raw);
                      states++;
                    }
                  }
                }
              }
              return {files:[...files],states,decoded:n}
            }""")
            require(set(checks.pop("files"))==all_files,"Not all media seen")
            for key,cam,i in (("creep","front",160),("matched","front",160),
                              ("delete","front_right",90),("side","triple",58)):
                page.goto(f"{url}?group={key}&camera={cam}&raw={i:03d}")
                page.locator("#gallery img").first.wait_for()
                page.evaluate("Promise.all([...document.querySelectorAll('#gallery img')].map(i=>i.decode()))")
                require(page.locator("#stamp").inner_text().startswith(f"raw{i:03d}"),"Query time")
                if shots and (width==1440 or key=="creep"):
                    page.screenshot(path=str(shots/f"{key}_{width}.png"),full_page=True)
                page.locator(".shot").first.click()
                page.locator("#zoom[open]").wait_for()
                page.keyboard.press("ArrowRight")
                page.evaluate("document.querySelector('#zoom-image').decode()")
                require("log_" not in page.locator("#zoom-image").get_attribute("src"),"Comparison frozen")
                page.keyboard.press("Escape")
                page.locator("#zoom").wait_for(state="hidden")
            require(not errors,errors[:3])
            pages[width]=dict(checks,images=len(all_files),dialog_tests=4,errors=errors)
            page.close()
        result=dict(chrome=browser.version,widths=pages,files={k:sha(ROOT/k) for k in
                    ("index.html","data.js","app.js","style.css")},preview=sha(CHECKS/"preview.json"))
        browser.close()
    put(CHECKS/"browser.json",result)
    print(pages)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--screens",type=Path)
    run(parser.parse_args().screens)
