"""Desktop and mobile layout checks on the portable interactive output."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
d=Path(sys.argv[1]).resolve()
errors=[]
with sync_playwright() as w:
    b=w.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
    p=b.new_page(viewport={'width':1370,'height':1030})
    p.on('pageerror',lambda error:errors.append(str(error)))
    p.on('requestfailed',lambda req:errors.append(req.url))
    p.goto((d/'index.html').as_uri())
    p.wait_for_selector('#speed .tr',timeout=5000)
    p.screenshot(path='work/bridge_top.png')
    for link in p.locator('a').all():
        x=link.get_attribute('href')
        assert p.locator(x).count()==1 if x.startswith('#') else (d/x).is_file()
    for v,n in [('all',75),('a1',27),('a10',30),('a19',8),('a23',10)]:
        p.select_option('#car',v)
        for m in ('lp','psnr'):
            p.select_option('#metric',m)
            for f in ('inter','block'):
                p.select_option('#fold',f)
                assert not any(q in p.locator('main').inner_text() for q in ('NaN','undefined'))
        for s in ('detail','budget','ref'):
            p.select_option('#sampleMode',s)
            p.wait_for_function('Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)')
            assert p.locator('#eg img').count()==(12 if v=='all' else 3)
        for s in ('gap','t','warm'):
            p.select_option('#sort',s)
            assert p.locator('#rows tbody tr').count()==n
    p.select_option('#car','all')
    p.select_option('#sampleMode','detail')
    p.locator('#sample').screenshot(path='work/bridge_sample.png')
    for width in [1370,820,390,350]:
        p.set_viewport_size({'width':width,'height':950})
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
    assert not errors,errors
    b.close()
print('Edge QA passed')
