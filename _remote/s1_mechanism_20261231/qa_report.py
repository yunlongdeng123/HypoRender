"""Exercise the local report in headless Edge."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
p=Path(sys.argv[1]).resolve()
with sync_playwright() as w:
    b=w.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
    t=b.new_page(viewport={'width':1440,'height':980})
    errors=[]
    t.on('pageerror',lambda e:errors.append(str(e)))
    t.on('requestfailed',lambda e:errors.append(str(e.url)))
    t.goto((p/'index.html').as_uri())
    t.wait_for_selector('#chart svg',timeout=5000)
    t.screenshot(path='work/probe_top.png')
    for link in t.locator('a').all():
        u=link.get_attribute('href')
        if u.startswith('#'):assert t.locator(u).count()==1
        else:assert (p/u).is_file(),u
    for a,n in [('a10',30),('a1',27),('a19',8),('a23',10),('all',75)]:
        t.select_option('#actor',a)
        for k in ['psnr','lp']:
            t.select_option('#metric',k)
            assert t.locator('#chart svg polyline').count()==4
            assert 'NaN' not in t.locator('main').inner_text()
        assert t.locator('#rows tr').count()==n
        for j in ['gap','time','order','transfer']:t.select_option('#sort',j)
        if a!='all':
            for s in ['init','end','ref']:
                t.select_option('#stage',s)
                t.wait_for_function('document.querySelectorAll("img").length===3 && Array.from(document.images).every(x=>x.complete && x.naturalWidth>0)')
    t.select_option('#stage','init')
    t.locator('#shots').screenshot(path='work/probe_cases.png')
    for width in (1440,820,390,350):
        t.set_viewport_size({'width':width,'height':940})
        assert t.evaluate('document.documentElement.scrollWidth<=window.innerWidth'),width
        if width==390:
            t.evaluate('window.scrollTo(0,0)')
            t.screenshot(path='work/probe_mobile.png')
    assert not errors,errors
    b.close()
    print('report OK')
