"""Local Chrome checks of current single-variable results and optional test signals."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image
from playwright.sync_api import sync_playwright


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]/'deliverables/research/scene065_edit_20261213/gpu'
WIDTHS=(1440,780,375)
PAIRS={'edit':['base','native'],'repair':['static','prediction'],
       'merge':['full','candidate'],'result':['native','candidate']}


def settled(page):
    page.wait_for_function("""()=>document.querySelector('#screen')?.getAttribute('aria-busy')==='false'
        && document.querySelector('#screen').dataset.raw===document.querySelector('#time').value""",
        timeout=20000)
    assert page.locator('#error').is_hidden()
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),page.viewport_size
    assert page.evaluate("""() => Array.from(document.querySelectorAll('#screen .missing:not([hidden])'))
      .every(n=>n.textContent.includes('未覆盖'))""")


def select(page,area,id_):
    page.locator(f'#{area} [data-value="{id_}"]').click()
    settled(page)


def seek(page,raw,fixture=False,pixels=False):
    page.locator('#time').evaluate("(s,n)=>{s.value=n;s.dispatchEvent(new Event('input'))}",raw)
    settled(page)
    assert f'raw{raw:03d}' in page.locator('#clock').inner_text()
    active=page.locator('#screen figure').evaluate_all("""(nodes,raw)=>nodes.map(n=>({
        name:n.dataset.stage,hidden:!n.querySelector('.missing').hidden,
        clips:Array.from(n.querySelectorAll('video')).map(v=>({ok:v.readyState>=2&&!v.seeking,
        step:Math.floor(v.currentTime*10),url:v.getAttribute('src')}))}))""",raw)
    for f in active:
        if fixture:
            partial=f['clips'][0]['url'].endswith('832_20.mp4')
            should_hide=partial and not 20<=raw<=140
            assert f['hidden']==should_hide,f
        if f['hidden']:
            continue
        for v in f['clips']:
            assert v['ok'],v
            if fixture:
                assert v['step']==raw-(20 if partial else 0),v
        if pixels:
            shot=page.locator(f'#screen [data-stage="{f["name"]}"] video').first.screenshot()
            pic=Image.open(io.BytesIO(shot)).convert('RGB')
            pixel=pic.getpixel((pic.width//2,pic.height//2))
            assert max(abs(v-raw-25) for v in pixel)<5,(pixel,raw,f)
    return len(active)


def check_proof(page,fixture):
    proof=page.evaluate('window.sceneProof || {}')
    anchors=proof.get('anchors') or []
    tracks=[t for t in proof.get('crossing') or [] if all(t.get(k) is not None for k in
            ('actor','raw_start','raw_end','x_start','x_end','map_displacement_m'))]
    assert page.locator('#experiment').is_visible()==(proof.get('experiment') is True)
    assert page.locator('#anchors').is_visible()==bool(anchors)
    assert page.locator('#motion').is_visible()==bool(tracks)
    assert page.locator('#keys button').count()==len(anchors)
    assert page.locator('#crossing .track').count()==len(tracks)
    assert not page.locator('a[href*="layers.html"]').count()
    if not fixture:
        for url in page.locator('a[href^="single/checks/"]:visible').evaluate_all(
                'links=>links.map(a=>a.getAttribute("href"))'):
            assert (ROOT/url).is_file(),url
    for a in anchors:
        page.locator(f'#keys [data-raw="{a["raw"]}"]').evaluate('b=>b.click()')
        for pair,keys in PAIRS.items():
            actual=page.evaluate("""async name=>{
                document.querySelector('#pairs [data-value="'+name+'"]').click()
                return Promise.all([...document.querySelectorAll('#proof-images figure')].map(async n=>{
                   const img=n.querySelector('img')
                   await img.decode()
                   return [n.dataset.image,img.getAttribute('src'),img.naturalWidth,img.naturalHeight]
                }))
            }""",pair)
            assert actual==[[k,'single/evidence/'+(a[k]['path'] if isinstance(a[k],dict) else a[k]),
                             480,320] for k in keys],actual
    if anchors:
        page.locator('#locate').click()
        settled(page)
        assert page.locator('#time').input_value()==str(anchors[-1]['raw'])
        assert 'a7_delete'==page.locator('#cases [aria-pressed=true]').get_attribute('data-value')
        assert 'front'==page.locator('#camera [aria-pressed=true]').get_attribute('data-value')
    for row,track in enumerate(tracks):
        line=page.locator('#crossing .track').nth(row)
        assert str(track['actor']).lower() in line.inner_text()
        for i,k in enumerate(('raw_start','raw_end')):
            line.locator('button').nth(i).click()
            settled(page)
            assert page.locator('#time').input_value()==str(track[k])
    return dict(anchors=len(anchors),image_decodes=len(anchors)*len(PAIRS)*2,tracks=len(tracks))


def check_defaults(page,data,name,cam):
    methods=data['cases'][name]['videos']
    stages=page.locator('#screen figure').evaluate_all('fs=>fs.map(f=>f.dataset.stage)')
    if not methods.get('qwen',{}).get(cam) and cam!='triple':
        assert not page.locator('#sources [data-source=qwen]').count()
    if name=='a7_delete':
        assert '前右白色皮卡' in page.locator('#description').inner_text()
    if name!='a7_delete' or cam!='front':
        assert 'candidate' not in stages
        assert not page.locator('#sources [data-source=candidate]').count()
    if cam!='front':return
    def full(method):
        v=methods.get(method,{}).get(cam)
        return bool(v and (isinstance(v,str) or v.get('frames')==199 and v.get('raw_start',0)==0))
    if name=='a7_delete':
        if full('candidate'):
            assert page.locator('#screen [data-stage=candidate] figcaption strong').inner_text()=='Qwen 锚点补全'
            if full('recam'):assert stages==['base','native','candidate','recam'],stages
    elif full('base_recam') and full('recam'):
        assert stages==['base','native','base_recam','recam'],stages
    elif not methods.get('qwen') and not methods.get('recam'):
        assert stages==['base','native'],stages


def test(browser,path,fixture=False):
    errors=[]
    page=browser.new_page(viewport={'width':1440,'height':920})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(path.as_uri())
    settled(page)
    assert page.locator('#archive[open]').count()==0
    data=page.evaluate('window.sceneSingle')
    current=bool(page.locator('#anchors').count())
    results=[]
    if fixture:
        assert page.locator('#time').input_value()=='30'
        assert '-0.75' in page.locator('#numbers').inner_text()
        for n in [0,19,20,70,140,141,198]:
            assert seek(page,n,True,True)==4
        select(page,'camera','triple')
        assert seek(page,100,True,True)==4
        assert page.locator('#screen figure[data-stage=recam] video').count()==3
        assert page.locator('#screen figure[data-stage=base] video').count()==1
        select(page,'camera','front')
        page.locator('#sources [data-source=base_recam]').click()
        settled(page)
        assert page.locator('#screen figure').count()==2
        assert page.locator('#screen figure[data-stage=base_recam]').count()==1
        page.locator('#screen select').first.select_option('native')
        settled(page)
        select(page,'layout','one')
        assert page.locator('#screen video').count()==1
        select(page,'layout','all')
        seek(page,25,True)
        page.locator('#play').click()
        page.wait_for_function("Number(document.querySelector('#screen').dataset.raw)>=29",timeout=6000)
        page.locator('#play').click()
        settled(page)
        select(page,'cases','a7_delete')
        seek(page,77,True)
        assert page.locator('#screen figure[data-stage=candidate]').count()==1
        assert page.locator('#screen figure[data-stage=qwen]').count()==0
        select(page,'cases','ego_right_1')
        assert '1.00' in page.locator('#numbers').inner_text()
    evidence=check_proof(page,fixture) if current else {}
    for w in WIDTHS:
        page.set_viewport_size({'width':w,'height':920})
        for name in ['a9_speed','a7_delete','ego_right_1']:
            select(page,'cases',name)
            targets=page.locator('#camera button:enabled').evaluate_all('bs=>bs.map(b=>b.dataset.value)')
            for cam in targets:
                if w!=1440 and cam not in ('front','triple'):
                    continue
                select(page,'camera',cam)
                if current:check_defaults(page,data,name,cam)
                low=int(page.locator('#time').get_attribute('min'))
                high=int(page.locator('#time').get_attribute('max'))
                for raw in [low,(low+high)//2,high]:
                    seek(page,raw,fixture)
                results.append([w,name,cam])
    if current and fixture:
        page.set_viewport_size({'width':1440,'height':920})
        page.evaluate("""()=>{
            const cases=window.sceneSingle.cases
            delete cases.a9_speed.videos.qwen
            cases.a9_speed.videos.recam=cases.ego_right_1.videos.recam
        }""")
        select(page,'cases','a9_speed')
        select(page,'camera','front')
        check_defaults(page,page.evaluate('window.sceneSingle'),'a9_speed','front')
        for raw in (0,100,198):
            assert seek(page,raw,True,True)==4
        page.add_init_script("""Object.defineProperty(window, 'sceneProof', {
            get:()=>null, set:()=>{},
        })""")
        page.reload()
        settled(page)
        assert check_proof(page,True)==dict(anchors=0,image_decodes=0,tracks=0)
    if not fixture:
        assert 'layers.html' not in (ROOT/'history.html').read_text(encoding='utf8')
        for href in page.locator('#archive a').evaluate_all('links=>links.map(a=>a.getAttribute("href"))'):
            assert (ROOT/href.split('?')[0].split('#')[0]).is_file(),href
        for case in (data or {}).get('cases',{}).values():
            for table in case.get('videos',{}).values():
                for info in table.values():
                    if not info:continue
                    f=ROOT/'single/media'/(info if isinstance(info,str) else info['path'])
                    assert f.is_file(),f
                    if isinstance(info,dict) and info.get('sha256'):
                        assert hashlib.sha256(f.read_bytes()).hexdigest()==info['sha256'],f
    assert not errors,errors
    page.close()
    return dict(views=len(results),seeks=3*len(results),widths=WIDTHS,fixture=fixture,**evidence)


def fixture(folder,entry):
    for src in (entry,ROOT/'single.js',ROOT/'single.css'):
        shutil.copyfile(src,folder/src.name)
    media=folder/'single/media'
    media.mkdir(parents=True)
    for width,lo,n in [(832,0,199),(2496,0,199),(832,20,121)]:
        proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','gray',
            '-s','832x480','-framerate','10','-i','-','-vf',f'scale={width}:480',
            '-pix_fmt','yuv420p','-c:v','libx264','-preset','ultrafast','-threads','2',
            '-g','10','-bf','0','-crf','10',str(media/f'{width}_{lo}.mp4')],stdin=subprocess.PIPE)
        with proc.stdin as writer:
            for i in range(lo,lo+n):writer.write(bytes([i+25])*(832*480))
        assert proc.wait(timeout=45)==0
    angles=('front_left','front','front_right')
    full={c:'832_0.mp4' for c in angles}
    full['triple']='2496_0.mp4'
    recam={c:dict(path='832_20.mp4',raw_start=20,frames=121,fps=10) for c in angles}
    source=json.loads((HERE/'speed.json').read_bytes())['rows']
    speed=[dict(raw=r['raw'],v0_mps=r['a9_speed_mps'],v_mps=r['a9_edited_speed_mps'],
                t=r['time_s'],delta_m=r['a9_longitudinal_delta_m']) for r in source]
    base=dict(base=full,native=full,base_recam=full)
    front=dict(front=dict(path='832_0.mp4',frames=199,raw_start=0,fps=10))
    data=dict(fps=10,raw_start=0,frames=199,cases=dict(
        a9_speed=dict(rows=speed,videos=dict(base,qwen=full,recam=recam)),
        a7_delete=dict(rows=[dict(raw=i,a7_pixels=450,a7_after=0) for i in range(199)],
                       videos=dict(base,candidate=front,recam=front)),
        ego_right_1=dict(rows=[dict(raw=i,offset_right_m=1) for i in range(199)],videos=dict(base,recam=front))))
    (media.parent/'data.js').write_text('window.sceneSingle='+json.dumps(data)+';',encoding='utf8')
    evidence=media.parent/'evidence'
    evidence.mkdir()
    anchors=[]
    for raw in (0,20,40,60,77,90,110,120,141,170,198):
        entry_data={'raw':raw}
        for i,key in enumerate(dict.fromkeys(k for pair in PAIRS.values() for k in pair)):
            filename=f'{raw:03d}_{key}.png'
            Image.new('RGB',(480,320),(raw,i*30,115)).save(evidence/filename)
            entry_data[key]=filename
        anchors.append(entry_data)
    proof=dict(experiment=True,anchors=anchors,crossing=[
        dict(actor='a1',raw_start=48,raw_end=122,x_start=399.5,x_end=11,map_displacement_m=16.751),
        dict(actor='a12',raw_start=2,raw_end=91,x_start=20,x_end=415.2,map_displacement_m=40.021),
        dict(actor='a19',raw_start=0,raw_end=30,x_start=None,x_end=112,map_displacement_m=17)])
    (media.parent/'evidence.js').write_text('window.sceneProof='+json.dumps(proof)+';',encoding='utf8')
    return folder/entry.name


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fixtures',action='store_true')
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions')
    page=ROOT/'index.html'
    if args.preview or 'single.js' not in page.read_text(encoding='utf8'):
        page=ROOT/'single_preview.html'
    with sync_playwright() as driver, tempfile.TemporaryDirectory() as tmp:
        browser=driver.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu'])
        result=dict(page=page.name,published=test(browser,page))
        if args.fixtures:
            result['synthetic']=test(browser,fixture(Path(tmp),page),True)
        browser.close()
    print(json.dumps(result))


if __name__=='__main__':
    main()
