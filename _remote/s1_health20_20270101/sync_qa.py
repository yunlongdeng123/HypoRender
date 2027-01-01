from playwright.sync_api import sync_playwright
from pathlib import Path
import json,sys
with sync_playwright() as w:
 b=w.chromium.launch(channel='msedge',headless=True)
 p=b.new_page(offline=True,viewport={'width':1440,'height':960})
 p.goto((Path(sys.argv[1]).resolve()/'index.html').as_uri()+'#mode=triple')
 p.wait_for_function("document.querySelector('#wall').dataset.state=='paused'")
 p.evaluate("""() => {
  window.frameLog=[];const wall=document.querySelector('#wall');
  const obs=new MutationObserver(()=>{
    const rows=Array.from(wall.querySelectorAll('canvas'),c=>+c.dataset.frame)
    window.frameLog.push([+wall.dataset.frame, ...rows])
  });obs.observe(wall,{attributes:true,attributeFilter:['data-frame']})
 }""")
 p.click('#play')
 p.wait_for_function("document.querySelector('#wall').dataset.state=='paused'&&document.querySelector('#wall').dataset.frame=='198'",timeout=55000)
 result=p.evaluate("window.frameLog")
 assert all(len(t)==4 and len(set(t))==1 for t in result)
 missed=sorted(set(range(1,199))-{x[0] for x in result})
 print('end-to-end',len(result),result[:2],result[-2:],'missed',missed[:20])
 data=dict(edge=b.version,start=0,end=198,missing=missed,published=result)
 Path(sys.argv[2]).write_bytes((json.dumps(data,separators=(',',':'))+'\n').encode())
 b.close()
 assert not missed,missed
