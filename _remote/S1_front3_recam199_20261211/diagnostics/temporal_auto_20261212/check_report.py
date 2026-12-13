"""Validate offline links, frame identity, time slider, crop and playback in Chrome."""
from pull_review import PAGE,MEDIA,VIDEO,sha,write
from pathlib import Path
import json,sys,subprocess
from playwright.sync_api import sync_playwright

def main():
    published=(PAGE/'summary.json').is_file()
    source=json.loads((PAGE/('summary.json' if published else 'probe.json')).read_bytes())
    payload=json.loads((PAGE/'data.js').read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
    assert (payload['status']=='complete')==published
    available={r['raw'] for r in source['rows']}
    checks=MEDIA.parent.parent/'checks'/PAGE.name
    checks.mkdir(parents=True,exist_ok=True)
    for m in source['media']:
        assert sha((MEDIA/m['name']).read_bytes())==m['sha256']
    for row in payload['rows']:
        raw=row['raw']
        assert (PAGE/row['oldReCam']).is_file()
        assert bool(row['qwen'])==(raw in available)
        assert bool(row['recam'])==published
        for key in ('qwen','recam'):
            if row.get(key):
                assert (PAGE/row[key]).is_file()
    errors=[]
    results=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True,args=['--allow-file-access-from-files'])
        page=browser.new_page(viewport={'width':1440,'height':975})
        page.set_default_timeout(8000)
        page.on('pageerror',lambda err:errors.append(str(err)))
        page.on('requestfailed',lambda req:errors.append(req.url))
        url=(PAGE/'index.html').as_uri()
        page.goto(url+'?raw=103&mode=qwen&view=tail')
        page.wait_for_selector('#right canvas')
        assert page.locator('#qCount').inner_text()==f'{len(available)}/199'
        assert page.locator('#rCount').inner_text()==('199/199' if published else '0/199')
        for width in (1440,780,375):
            page.set_viewport_size({'width':width,'height':950})
            for mode in (['qwen','recam','chain'] if published else ['qwen']):
                page.locator(f'button[data-mode="{mode}"]').click()
                for view in ('full','tail'):
                    page.locator(f'button[data-view="{view}"]').click()
                    ids=list(range(199)) if width==1440 and published else sorted(available.intersection([0,57,98,99,102,103,104,172,173,198]))
                    n=page.evaluate("""async ({ids,mode,view})=>{
                        const slider=document.getElementById('seek');
                        for(const raw of ids){
                            const label='raw'+('00'+raw).slice(-3)
                            slider.value=raw
                            slider.dispatchEvent(new Event('input'))
                            let pair=[]
                            for(let count=0;count<125;count++){
                                pair=[...document.querySelectorAll('#pair .frame a')]
                                if(pair.length==2) break
                                await new Promise(resolve=>setTimeout(resolve,6))
                            }
                            if(pair.length!==2 || !pair.every(a=>a.href.includes('/'+label+'.')))throw Error(label+' incorrect pair '+mode)
                            if(document.querySelector('#raw').textContent!==label)throw Error(label+' wrong slider')
                            if(view==='tail' && !pair.every(a=>a.querySelector('canvas')?.width>100))throw Error(label+' missing crop')
                            if(document.documentElement.scrollWidth>innerWidth+1)throw Error('overflow at '+innerWidth)
                        }
                        return ids.length
                    }""",dict(ids=ids,mode=mode,view=view))
                    results.append(dict(width=width,mode=mode,view=view,n=n))
            page.locator('[data-raw="103"]').click()
            page.wait_for_selector('#right canvas')
            if published:
                page.locator('[data-mode="recam"]').click()
                page.wait_for_selector('#right canvas')
            page.evaluate('window.scrollTo(0,0)')
            page.screenshot(path=str(checks/f'{width}.png'),full_page=True)
        if published:
            page.set_viewport_size({'width':1440,'height':940})
            page.wait_for_selector('#sequence img')
            assert page.locator('#sequence img').count()==20
            page.locator('#reel').screenshot(path=str(checks/'rear_comparison.png'))
            page.locator('#sequence button').nth(5).click()
            page.wait_for_selector('#right canvas')
            assert page.locator('#raw').inner_text()=='raw103'
            page.locator('#chart').click(position=dict(x=page.locator('#chart').bounding_box()['width']*(104-58)/140,y=45))
            page.wait_for_selector('#right canvas')
            assert page.locator('#raw').inner_text()=='raw104'
            page.locator('#loop').click()
            page.wait_for_function("document.getElementById('raw').textContent==='raw112'")
            page.wait_for_function("document.getElementById('raw').textContent==='raw097'")
            page.locator('#loop').click()
            page.locator('#refresh').click()
            page.wait_for_selector('#right canvas')
            duration=page.evaluate("""async url=>{
                const video=document.createElement('video')
                video.muted=true
                video.src=url
                await new Promise((res,rej)=>{video.onloadeddata=res;video.onerror=rej})
                return [video.duration,video.videoWidth,video.videoHeight]
            }""",(MEDIA/VIDEO).as_uri())
            assert duration[1:]==[832,480] and abs(duration[0]-19.9)<.02,duration
        browser.close()
    assert not errors,errors[:4]
    result=dict(published=published,frames=len(available),tests=results,errors=errors,checked_pairs=sum(x['n'] for x in results))
    write(checks/('final.json' if published else 'probe.json'),json.dumps(result,indent=2).encode())
    print('Chrome',result['frames'],len(results),result['checked_pairs'],checks)
if __name__=='__main__':
    main()
