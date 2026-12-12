"""Local Chrome checks. --fixtures uses disposable 10 Hz grayscale videos only."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image
from playwright.sync_api import sync_playwright


PAGE = Path(__file__).resolve().parents[3]/'deliverables/research/scene065_edit_20261213/gpu'
WIDTHS = (1440, 780, 375)
CAMS = ('front_left', 'front', 'front_right')


def settled(page):
    page.wait_for_selector('#screen[aria-busy=false]', timeout=10000)
    assert page.locator('#error').is_hidden(), page.locator('#error').text_content()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert page.evaluate('Array.from(document.images).every(i=>i.complete && i.naturalWidth)')


def click(page, region, choice):
    page.locator(f'#{region} [data-value="{choice}"]').click()
    settled(page)


def seek(page, step, fixture=False):
    page.locator('#time').evaluate("""(s,n)=>{s.value=String(n);s.dispatchEvent(new Event('input'))}""", step)
    settled(page)
    assert page.locator('#screen').get_attribute('data-step') == str(step)
    videos = page.locator('#screen video')
    assert videos.count() > 0
    assert videos.evaluate_all("""(vs,n)=>vs.every(v=>v.readyState>=2 && !v.seeking &&
        Math.abs(v.currentTime*10 - n - .35)<.01 && v.videoHeight===480 &&
        [832,2496].includes(v.videoWidth))""", step)
    if fixture:
        for video in videos.all():
            pic = Image.open(io.BytesIO(video.screenshot())).convert('RGB')
            r,g,b = pic.getpixel((pic.width//2, pic.height//2))
            assert max(abs(step*2+6-v) for v in [r,g,b]) < 6, (step,r,g,b)


def videos(page, fixture):
    order = page.evaluate('Object.keys(window.scene065.media.videos)')
    count = 0
    for case in order:
        click(page, 'groups', case)
        for camera in ('front','triple', 'front_left','front_right'):
            click(page, 'camera', camera)
            click(page, 'method', 'compare')
            expected = page.evaluate('([c,k])=>Object.values(window.scene065.media.videos[c]).filter(x=>x[k]).length',
                                     [case,camera])
            assert page.locator('#screen video').count() == expected
            for n in (0,48,120):
                seek(page, n, fixture and camera in ('front','triple') and case=='E4')
            count += 3
            click(page, 'method', 'native')
            assert page.locator('#screen video').first.evaluate('v=>Math.floor(v.currentTime*10)')==120
        click(page,'camera','front')
        seek(page, 42)
        page.locator('#play').click()
        page.wait_for_function("Number(document.querySelector('#screen').dataset.step)>=45", timeout=6000)
        page.locator('#play').click()
        settled(page)
        assert page.locator('#play').get_attribute('aria-pressed') == 'false'
        if not fixture:
            seek(page, 48)
            if page.locator('#png').is_visible():
                page.locator('#png').click()
                settled(page)
                assert page.locator('#screen img').count() >= 2
                page.locator('#next').click()
                settled(page)
                assert page.locator('#screen').get_attribute('data-step') == '49'
    return count


def real(page):
    page.goto((PAGE/'index.html').as_uri())
    settled(page)
    expected = json.loads((PAGE/'checks/manifest.json').read_bytes())
    assert page.evaluate('window.scene065.media') == expected
    assert page.locator('#history[open],details[open]').count() == 0
    for width in WIDTHS:
        page.set_viewport_size({'width':width,'height':920})
        for group in page.locator('#groups button').evaluate_all('bs=>bs.map(b=>b.dataset.value)'):
            click(page,'groups',group)
        click(page,'groups','a9')
        click(page,'camera','front')
        click(page,'method','compare')
        assert page.locator('#screen img').count() == 2
        click(page,'camera','triple')
        click(page,'method','static')
        assert page.locator('#screen img').count() == 3
        click(page,'groups','remove')
        click(page,'states','delete_a9')
        click(page,'method','compare')
        assert page.locator('#screen img').count() == 6
        click(page,'groups','base')
        click(page,'states','base_restore')
        page.locator('#chart button').nth(1).click()
        settled(page)
        assert page.locator('#title').text_content() == 'a9 前移 3 米'
    page.set_viewport_size({'width':1440,'height':920})
    actual = videos(page, False)
    return dict(current_files=len(expected['files']), current_windows=expected['recam_windows'],
                current_video_seeks=actual, widths=WIDTHS)


def fixtures(page, directory):
    # Keep the published directory entirely read-only, including data.js.
    media = directory/'media'
    media.mkdir()
    for name in ('index.html','style.css','app.js'):
        shutil.copyfile(PAGE/name, directory/name)
    for width in (832,2496):
        proc = subprocess.Popen(['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','gray',
                                 '-s','832x480','-framerate','10','-i','-','-vf',f'scale={width}:480',
                                 '-pix_fmt','yuv420p','-c:v','libx264','-preset','ultrafast','-threads','2',
                                 '-g','10','-bf','0','-crf','10',str(media/f'{width}.mp4')],
                                stdin=subprocess.PIPE)
        with proc.stdin as writer:
            for i in range(121):
                writer.write(bytes([i*2+6])*(832*480))
        assert not proc.wait(timeout=40)
    result = 0
    for recam in [False, True]:
        all_cams = {c:dict(path='832.mp4') for c in CAMS}
        all_cams['triple'] = dict(path='2496.mp4')
        clips = {c:dict(native=all_cams, candidate=all_cams) for c in ('E4','E5')}
        clips['E4']['recam'] = all_cams if recam else {'front':all_cams['front']}
        if recam:
            clips['E5']['recam'] = all_cams
        ident = dict(checkpoint='fixture',run='fixture')
        fake = dict(media=dict(ident, stages={'s1_formal':{}}, stills={}, videos=clips),
                    probe=dict(ident, frames=24), audit=dict(ident, picks=['E4_062']))
        (directory/'data.js').write_text('window.scene065='+json.dumps(fake)+';',encoding='utf8')
        page.goto((directory/'index.html').as_uri()+'?fixture='+str(recam))
        settled(page)
        assert page.locator('#groups [aria-pressed=true]').get_attribute('data-value') == ('E5' if recam else 'E4')
        result += videos(page, True)
        page.set_viewport_size({'width':375,'height':920})
        click(page,'camera','triple')
        click(page,'method','compare')
        seek(page, 80)
        page.set_viewport_size({'width':1440,'height':920})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fixtures', action='store_true')
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions')
    errors = []
    with sync_playwright() as driver, tempfile.TemporaryDirectory() as tmp:
        b = driver.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu'])
        page = b.new_page(viewport=dict(width=1440,height=920))
        page.on('pageerror',lambda e:errors.append(str(e)))
        result = real(page)
        if args.fixtures:
            result['synthetic_video_seeks'] = fixtures(page,Path(tmp))
        b.close()
    assert not errors,errors
    print(json.dumps(result))


if __name__=='__main__':
    main()
