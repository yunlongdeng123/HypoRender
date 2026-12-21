"""Build the lightweight local figure panel from verified receipts. Does not copy images."""
from pathlib import Path
import json
import hashlib

D = Path(__file__).resolve().parent
PAGE = D.parents[3] / 'deliverables/research/scene065_cut_20261219'
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()


def publish():
    receipt=PAGE/'checks/qstudy.json'
    data=json.loads(receipt.read_text(encoding='utf-8'))
    assert data['forwards']==73 and data['new_gpu_forwards']==0
    assert data['source']==sha(D/'audit.py') and data['inputs_sha256']==sha(D/'inputs.json')
    index=json.loads((D/'inputs.json').read_text(encoding='utf-8'))
    assert index['code']==sha(D/'paired.py')
    for name,arm in index['cases']['75'].items():
        image=PAGE/'media/qstudy'/(name+'.png')
        if image.exists():assert sha(image)==arm['views']['front']['sha256']
    compact={k:data[k] for k in ('cpu','pixels','gpu_archive','forwards','repeat_differences')}
    compact['cpu']={key:dict(rows=job['rows']) for key,job in compact['cpu'].items()}
    (PAGE/'qstudy_data.js').write_bytes(
        ('window.qstudyData = '+json.dumps(compact,allow_nan=False,separators=(',',':'))+';\n').encode())


def check():
    from playwright.sync_api import sync_playwright
    checks=[]
    with sync_playwright() as c:
        browser=c.chromium.launch(channel='chrome',headless=True)
        for width in [1500,900,410]:
            p=browser.new_page(viewport={'width':width,'height':940})
            errors=[]
            p.on('pageerror',lambda e:errors.append(str(e)))
            p.on('requestfailed',lambda r:errors.append(r.url))
            p.goto((PAGE/'architecture.html').as_uri()+'#qstudy')
            p.wait_for_selector('#qstudy:not([hidden])')
            p.wait_for_selector('#gpu-diagnostics:not([hidden])')
            p.wait_for_function("Array.from(document.querySelectorAll('figure img')).every(i=>i.complete&&i.naturalWidth>0)")
            assert p.locator('#q-matrix tbody tr').count()==4
            assert p.locator('#q-matrix tbody tr:nth-child(3)').inner_text().find('0.2897')>=0
            assert p.locator('#q-multi tbody tr').count()==5
            actions={}
            for selector,key in [('#timeline button','ticks'),('#modes button,#models button','toggles'),
                                 ('#gpu-diagnostics button','gpu_switches'),
                                 ('#q-metrics button','metrics'),('#q-switch button','comparisons')]:
                actions[key]=p.locator(selector).count()
                assert actions[key]>0
                for i in range(actions[key]):
                    # Hidden details panels also get their events without changing their layout.
                    p.locator(selector).nth(i).evaluate("node=>node.click()")
                    if key=='comparisons':
                        p.wait_for_function("""[...document.querySelectorAll('#q-frames img')].every(
                            x=>x.complete&&x.naturalWidth===480&&x.naturalHeight===320&&!x.hidden)""")
            assert actions['comparisons']==6 and actions['metrics']==3 and actions['ticks']==8
            p.locator('#q-frames img').first.click()
            assert p.locator('#zoom').is_visible()
            p.locator('#zoom button').click()
            for box in p.locator('#qstudy details').all():box.locator('summary').click()
            assert p.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            assert not errors,errors
            checks.append(dict(width=width,images=p.locator('figure img').count(),errors=errors,**actions))
            p.close()
        browser.close()
    assets=['architecture.html','architecture_data.js','architecture.js','architecture_gpu.js',
            'architecture_gpu_range.js','architecture_gpu_data.js','qstudy_data.js','qstudy.js','checks/qstudy.json']
    record=dict(checks=checks,sha256={name:sha(PAGE/name) for name in assets},source=sha(Path(__file__)))
    (PAGE/'checks/architecture_ui.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())
    print(checks)


if __name__=='__main__':
    publish()
    check()
