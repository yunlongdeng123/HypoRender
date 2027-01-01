"""Verify report navigation, interactive timeline and highlighted observations offline."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(sys.argv[1]).resolve()
def paused(i,k):
    p.wait_for_function("""([i,k])=>{let w=document.querySelector('#wall');return w&&w.dataset.state==='paused'&&w.dataset.frame==i&&w.dataset.cam==k}""",arg=[i,k])
with sync_playwright() as w:
    edge=w.chromium.launch(channel='msedge',headless=True)
    p=edge.new_page(viewport={'width':1440,'height':930},offline=True)
    errs=[]
    p.on('pageerror',lambda exc:errs.append(str(exc)))
    url=(root/'report.html').as_uri()
    p.goto(url)
    assert p.locator('#plots canvas').count()==3
    assert p.locator('table').count()==3
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert p.evaluate("Array.from(document.links,a=>a.href).every(h=>h.startsWith('file:'))")
    for href in p.locator('a').evaluate_all('links=>links.map(a=>a.getAttribute("href"))'):
        assert (root/href.split('#')[0]).is_file()
    if len(sys.argv)>2:p.screenshot(path=sys.argv[2]+'/report.png')
    p.select_option('#field','1')
    cn=p.locator('canvas').nth(2)
    cn.click(position={'x':cn.bounding_box()['width']*135.5/199,'y':24})
    paused(135,2)
    p.click('#actors summary')
    p.wait_for_function("document.getElementById('owners').textContent.includes('a3')")
    assert float(p.locator('#wall').get_attribute('data-zoom'))==3
    if len(sys.argv)>2:p.screenshot(path=sys.argv[2]+'/right135event.png')
    for j,(k,i) in enumerate([(2,135),(0,23),(0,153),(1,172),(2,58),(2,63),(1,150),(0,79)]):
        p.goto(url)
        p.locator('.case').nth(j).click()
        paused(i,k)
        mode=p.locator('#wall').get_attribute('data-mode')
        assert mode==('triple' if j==7 else 'single')
        if j<7:assert float(p.get_attribute('#wall','data-zoom'))==3
    p.goto(url);p.set_viewport_size({'width':390,'height':880})
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errs,errs
    print('PASS all report links, 8 camera anchors, timeline, a3 row, viewport')
    edge.close()
