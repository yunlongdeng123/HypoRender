"""Smoke-test all display modes, case links, depth readout and frame table."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
folder=Path(sys.argv[1]).resolve()
with sync_playwright() as w:
    b=w.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
    p=b.new_page(viewport={'width':1320,'height':1040})
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('requestfailed',lambda r:errors.append(r.url))
    p.goto((folder/'index.html').as_uri())
    p.wait_for_selector('#gallery[data-mode="0"]',timeout=4000)
    assert '10.11 m' in p.locator('#errors').inner_text() and '0.24 m' in p.locator('#errors').inner_text()
    for l in p.locator('a').all():assert (folder/l.get_attribute('href')).is_file()
    for i in range(4):
        p.locator('#modes button').nth(i).click()
        assert p.locator('canvas').count()==8 and p.locator('#gallery').get_attribute('data-mode')==str(i)
        if i==0:p.locator('#sheet').screenshot(path=str(folder/'edges.png'))
        p.click('#size')
        assert p.locator('#sheet.large').count()==1
        p.click('#size')
    p.locator('summary').click()
    assert p.locator('#rows tbody tr').count()==14
    for v in [1320,900,530,375]:
        p.set_viewport_size({'width':v,'height':850})
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not any(k in p.locator('main').inner_text() for k in ['NaN','undefined','Infinity'])
    assert not errors,errors
    b.close()
print('PASS')
