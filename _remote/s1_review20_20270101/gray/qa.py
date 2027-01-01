from playwright.sync_api import sync_playwright
from pathlib import Path
import sys
folder=Path(sys.argv[1]).resolve()
errors=[]
with sync_playwright() as w:
    b=w.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu'])
    p=b.new_page(viewport={'width':1270,'height':980})
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('requestfailed',lambda r:errors.append(r.url))
    p.goto((folder/'index.html').as_uri())
    for i in range(5):
        p.locator('#tabs button').nth(i).click()
        p.wait_for_selector(f'#panel[data-sel="{i}"]',timeout=3000)
        assert p.locator('canvas').count()==14 and not errors,errors
        assert p.evaluate("()=>{let c=document.querySelector('#zoom .marks');let n=0;for(let a of c.getContext('2d').getImageData(0,0,c.width,c.height).data.filter((v,j)=>j%4===3))if(a)n++;return n>0}")
        print(p.locator('#title').inner_text(),p.locator('#note').inner_text())
        if i in (0,1,2):p.locator('#panel').screenshot(path=str(folder/f'example{i}.png'))
        p.keyboard.press('m')
        assert p.locator('.marks').first.is_hidden()
        p.locator('#toggle').click()
        assert p.locator('.marks').first.is_visible()
        p.locator('#expand').click()
        p.locator('#expand').click()
    p.keyboard.press('ArrowRight')
    p.wait_for_selector('#panel[data-sel="0"]',timeout=3000)
    for w in [1270,950,760,390,350]:
        p.set_viewport_size({'width':w,'height':980})
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors,errors
    b.close()
print('QA PASS')
