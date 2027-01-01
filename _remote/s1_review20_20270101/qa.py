"""Check the exported page, including all selectors and linked files."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys,json,hashlib

folder=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None
errors=[]
proof=json.loads((folder/'proof.json').read_bytes())
for name,h in proof.items():
    f=folder/name
    assert f.resolve().parent==folder
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
diag=json.loads((folder/'results.json').read_bytes())
metrics=json.loads((folder/'summary.json').read_bytes())
with sync_playwright() as w:
    b=w.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
    p=b.new_page(viewport={'width':1370,'height':1040})
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('requestfailed',lambda r:errors.append(r.url))
    p.goto((folder/'index.html').as_uri())
    p.wait_for_selector('#global table',timeout=4000)
    assert not errors,errors
    def check():
        assert not any(k in p.locator('body').text_content() for k in ['NaN','undefined','Infinity','__DATA__'])
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors,errors
    def rows(key,n):
        assert p.locator('#'+key+' tbody tr').count()==n,key
    for link in p.locator('a').all():
        s=link.get_attribute('href')
        assert p.locator(s).count()==1 if s.startswith('#') else (folder/s).is_file()
    for k,n in [('cars',14),('hardCars',4),('after',4),('arms',4),('raw',75),('texture',6)]:
        rows(k,n)
    for i,k in enumerate(('G10','F20','Omni40'),start=1):
        val=metrics['models'][k]['common14']['actors_equal']['target_lpips']
        assert abs(float(p.locator('#global tbody tr').first.locator('td').nth(i).inner_text())-val)<.0000051
    check()
    if out:p.screenshot(path=str(out/'scale_top.png'))
    for select in p.locator('details summary').all():select.click()
    for v in ('a3','a7','a10','a1','a19','a23'):
        p.select_option('#pic',v)
        p.wait_for_function('Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)',timeout=4000)
        assert p.locator('#gallery img').count()==4
        assert all(im.get_attribute('src')==v+'.webp' for im in p.locator('#gallery img').all())
        assert v in p.locator('#picked').inner_text()
        p.click('#zoom')
        assert p.locator('#gallery.zoom').count()==1
        p.click('#zoom')
        assert p.locator('#gallery.zoom').count()==0
        if v=='a3' and out:p.locator('#samples').screenshot(path=str(out/'scale_sample.png'))
    for group in ('left_paired','left_only'):
        p.click('[data-group='+group+']')
        opts=p.locator('#actor option').all()
        assert len(opts)==len(diag[group])-1
        for option in opts:
            actor=option.get_attribute('value')
            p.select_option('#actor',actor)
            z=diag[group][actor]
            rows('raw',z['views'])
            assert str(z['views'])+' 个观测' in p.locator('#armTitle').text_content()
            for j,name in enumerate(('G10','mix','smaller','thinner')):
                lp=float(p.locator('#arms tbody tr').nth(j).locator('td').nth(1).text_content())
                assert abs(lp-z['scores'][name]['lp'])<.0000051
            check()
    p.select_option('#actor','all')
    for width in (1370,820,751,390,350):
        p.set_viewport_size({'width':width,'height':980})
        check()
        if width==390 and out:
            p.evaluate('scrollTo(0,0)')
            p.screenshot(path=str(out/'scale_mobile.png'))
    b.close()
print('Report QA passed',len(proof),'verified assets')
