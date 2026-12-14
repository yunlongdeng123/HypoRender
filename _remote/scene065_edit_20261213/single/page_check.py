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
            partial=f['clips'][0]['url'].endswith('_20.mp4')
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
            expected=225-raw if f['name']=='protected' else raw+25
            assert max(abs(v-expected) for v in pixel)<5,(pixel,raw,f)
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
    assert 'protected' not in stages
    available=(name in ('a9_speed','a7_delete') and cam=='front' and
               bool(methods.get('protected',{}).get(cam)))
    assert page.locator('#sources [data-source=protected]').count()==int(available)
    assert page.locator('#local-info').is_visible()==available
    if not methods.get('qwen',{}).get(cam) and cam!='triple':
        assert not page.locator('#sources [data-source=qwen]').count()
    if name=='a7_delete':
        assert '前右白色皮卡' in page.locator('#description').inner_text()
    if name=='a7_delete' and cam=='front_right' and methods.get('candidate',{}).get(cam):
        assert 'candidate' in stages and page.locator('#sources [data-source=candidate]').count()==1
    elif name!='a7_delete' or cam!='front':
        assert 'candidate' not in stages
        assert not page.locator('#sources [data-source=candidate]').count()
    if cam=='triple' and set(methods.get('recam',{}))=={'front'}:
        assert '左前视、右前视暂无编辑版 ReCam' in page.locator('#view-note').inner_text()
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


def check_local(page,path,data,fixture):
    """Verify direct URLs and paired playback against each published composite."""
    def stages():
        return page.locator('#screen figure').evaluate_all('fs=>fs.map(f=>f.dataset.stage)')

    page.set_viewport_size({'width':1440,'height':920})
    count=0
    whole_pairs=0
    for case in ('a9_speed','a7_delete','ego_right_1'):
        table=data['cases'][case]['videos']
        if table.get('right_local',{}).get('front_right'):
            page.goto(path.as_uri()+'?case='+case+'&camera=front_right&method=right_local&raw=119')
            settled(page)
            assert stages()==['base_recam','right_local']
            assert seek(page,198)==2
            assert page.locator('#screen [data-stage=right_local] video').get_attribute('src')=='single/media/'+table['right_local']['front_right']['path']
        if table.get('aligned',{}).get('front'):
            page.goto(path.as_uri()+'?case='+case+'&method=aligned&raw=100')
            settled(page)
            assert stages()==['recam','aligned']
            assert seek(page,99)==2
            assert page.locator('#screen [data-stage=aligned] video').get_attribute('src')=='single/media/'+table['aligned']['front']['path']
        entry=table.get('protected',{}).get('front')
        url=path.as_uri()+'?case='+case
        whole=table.get('recam',{}).get('front')
        if whole and table.get('base_recam',{}).get('front'):
            whole_pairs+=1
            start=whole.get('raw_start',0) if isinstance(whole,dict) else 0
            end=start+whole.get('frames',199)-1 if isinstance(whole,dict) else 198
            sample=min(max(start,119),end)
            page.goto(url+'&layout=pair&method=base_recam,recam&raw='+str(sample))
            settled(page)
            assert stages()==['base_recam','recam']
            assert page.locator('#time').input_value()==str(sample)
            assert not page.locator('#screen .missing:visible').count()
            if case=='a9_speed' and sample==119:
                assert page.locator('#jump [data-raw="119"]').is_visible()
                assert '-0.00' not in page.locator('#numbers .measures').inner_text()
        if case=='ego_right_1' or not entry:
            page.goto(url+'&method=protected&raw=119')
            settled(page)
            assert page.locator('#unavailable').is_visible()
            assert 'protected' not in stages()
            assert page.locator('#local-info').is_hidden()
            continue
        count+=1
        if isinstance(entry,str):entry=dict(path=entry)
        low=entry.get('raw_start',0)
        high=low+entry.get('frames',199)-1
        raw=min(high,max(low,119))
        page.goto(url+'&raw='+str(raw))
        settled(page)
        check_defaults(page,data,case,'front')
        block=page.locator('#sources [data-source=protected]')
        assert '局部合成' in block.inner_text()
        href=page.locator('#local-link').evaluate('a=>a.href')
        block.click()
        settled(page)
        assert stages()==['base_recam','protected']
        assert page.locator('#screen [data-stage=protected] select').input_value()=='protected'
        assert page.locator('#screen [data-stage=protected] video').get_attribute('src')=='single/media/'+entry['path']
        assert '整图' in page.locator('#view-note').inner_text()
        for k in sorted({low,raw,high}):
            assert seek(page,k,fixture,fixture)==2
        if high<198:
            seek(page,high+1,fixture)
            assert page.locator('#screen [data-stage=protected] .missing').is_visible()
            assert page.locator('#local-link').is_hidden()
        page.goto(href)
        settled(page)
        assert page.locator('#time').input_value()==str(raw)
        assert stages()==['base_recam','protected']
        page.locator('#screen select').first.select_option('recam')
        settled(page)
        assert stages()==['recam','protected']
        page.goto(url+'&layout=pair&method=recam,protected&raw=raw'+str(raw).zfill(3))
        settled(page)
        assert stages()==['recam','protected']
        assert page.locator('#time').input_value()==str(raw)
        if case=='a7_delete' and table.get('a7_edge',{}).get('front'):
            page.goto(url+'&method=a7_edge&raw=119')
            settled(page)
            assert stages()==['base_recam','a7_edge']
            assert seek(page,103)==2
            page.locator('#sources [data-source=a7_edge]').click()
            settled(page)
            assert stages()==['protected','a7_edge']
            page.locator('#repaired').click()
            settled(page)
            assert stages()==['base_recam','a7_edge']
        if case=='a9_speed' and table.get('pickup_soft',{}).get('front'):
            page.goto(url+'&method=pickup_soft&raw=119')
            settled(page)
            assert stages()==['base_recam','pickup_soft']
            assert seek(page,103,False,False)==2
            assert page.locator('#screen [data-stage=pickup_soft] video').get_attribute('src')=='single/media/'+table['pickup_soft']['front']['path']
            page.locator('#sources [data-source=pickup_soft]').click()
            settled(page)
            assert stages()==['protected','pickup_soft']
        select(page,'camera','triple')
        check_defaults(page,data,case,'triple')
    page.goto(path.as_uri())
    settled(page)
    return dict(protected_pairs=count,whole_pairs=whole_pairs)


def check_profiles(page,fixture):
    """Confirm three native streams share one independent, mutually exclusive transport."""
    doc=page.evaluate('window.sceneProfiles')
    panel=page.locator('#profiles')
    if not doc or not doc.get('variants'):
        assert panel.is_hidden() and not fixture
        return 0
    assert doc['frames']==199 and doc['fps']==10
    cases={v['id']:v for v in doc['variants']}
    order=['minus','base','plus']
    assert set(cases)==set(order)
    assert panel.is_visible() and not panel.get_attribute('open')
    assert not panel.locator('video').count()
    old=page.locator('#time').input_value()
    panel.locator('summary').click()

    def idle(raw):
        page.wait_for_function("""n=>{
            const grid=document.querySelector('#profile-grid')
            return !document.querySelector('#profile-error').hidden ||
                (grid.getAttribute('aria-busy')==='false' && grid.dataset.raw===String(n))
        }""",arg=raw,timeout=20000)
        assert page.locator('#profile-error').is_hidden()
        assert page.locator('#profile-time').input_value()==str(raw)
        assert f'raw{raw:03d}' in page.locator('#profile-clock').inner_text()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        states=page.locator('#profile-grid figure').evaluate_all("""nodes=>nodes.map(n=>{
            const v=n.querySelector('video')
            return {id:n.dataset.variant,url:v.getAttribute('src'),raw:Math.floor(v.currentTime*10),
                ok:v.readyState>=2&&!v.seeking&&v.videoWidth===832&&v.videoHeight===480,
                stats:[...n.querySelectorAll('.profile-stats strong')].map(s=>parseFloat(s.textContent))}
        })""")
        assert [s['id'] for s in states]==order
        for s in states:
            case=cases[s['id']]
            row=case['rows'][raw]
            assert s['ok'] and s['raw']==raw and row['raw']==raw,s
            assert s['url']=='single/media/'+case['path']
            for value,field in zip(s['stats'],('speed_mps','delta_m'),strict=True):
                assert abs(value-row[field])<=.00501,(s,row)

    idle(28)
    if fixture:
        for id_,expected in [('minus',197),('base',53),('plus',68)]:
            pic=Image.open(io.BytesIO(panel.locator(f'[data-variant={id_}] video').screenshot())).convert('RGB')
            assert max(abs(v-expected) for v in pic.getpixel((pic.width//2,pic.height//2)))<5
    panel.locator('#profile-prev').click()
    idle(27)
    panel.locator('#profile-next').click()
    idle(28)
    panel.locator('#profile-next').press('ArrowRight')
    idle(29)
    page.locator('#profile-time').evaluate("""s=>{for(const k of [100,140,78]){
        s.value=k;s.dispatchEvent(new Event('input'))
    }}""")
    idle(78)
    for n in (0,10,46,198,28):
        panel.locator(f'#profile-jump [data-raw="{n}"]').click()
        idle(n)
    assert page.locator('#time').input_value()==old
    for w in WIDTHS:
        page.set_viewport_size({'width':w,'height':920})
        idle(28)
    page.set_viewport_size({'width':1440,'height':920})
    play=page.locator('#play')
    local=panel.locator('#profile-play')
    play.click()
    assert play.get_attribute('aria-pressed')=='true'
    local.click()
    assert play.get_attribute('aria-pressed')=='false'
    page.wait_for_function("Number(document.querySelector('#profile-grid').dataset.raw)>=31",timeout=6000)
    assert local.get_attribute('aria-pressed')=='true'
    play.click()
    assert play.get_attribute('aria-pressed')=='true'
    assert local.get_attribute('aria-pressed')=='false'
    local.click()
    panel.locator('summary').click()
    page.wait_for_function("!document.querySelector('#profile-grid video')")
    assert local.get_attribute('aria-pressed')=='false'
    panel.locator('summary').click()
    select(page,'cases','a7_delete')
    assert panel.is_hidden() and not panel.locator('video').count()
    select(page,'cases','ego_right_1')
    assert panel.is_hidden()
    select(page,'cases','a9_speed')
    assert panel.is_visible() and panel.get_attribute('open') is None
    return len(cases)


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
    if current:
        evidence.update(check_local(page,path,data,fixture))
        evidence['profiles']=check_profiles(page,fixture)
        if fixture:assert evidence['protected_pairs']==2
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
        });Object.defineProperty(window,'sceneProfiles',{
            get:()=>({fps:10,frames:199,variants:[{id:'plus'}]}),set:()=>{},
        })""")
        page.reload()
        settled(page)
        assert check_proof(page,True)==dict(anchors=0,image_decodes=0,tracks=0)
        assert page.locator('#profiles').is_hidden()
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
    for width,lo,n,variant in [(832,0,199,''),(2496,0,199,''),(832,20,121,''),
                               (832,0,199,'local'),(832,20,121,'local'),(832,0,199,'plus')]:
        file=f'{variant or width}_{lo}.mp4'
        proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','gray',
            '-s','832x480','-framerate','10','-i','-','-vf',f'scale={width}:480',
            '-pix_fmt','yuv420p','-c:v','libx264','-preset','ultrafast','-threads','2',
            '-g','10','-bf','0','-crf','10',str(media/file)],stdin=subprocess.PIPE)
        with proc.stdin as writer:
            for i in range(lo,lo+n):
                shade=225-i if variant=='local' else i+40 if variant=='plus' else i+25
                writer.write(bytes([shade])*(832*480))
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
    # Extra synthetic slots exercise the UI's case and camera restrictions.
    local={cam:dict(path='local_0.mp4',frames=199,raw_start=0,fps=10) for cam in full}
    part=dict(front=dict(path='local_20.mp4',frames=121,raw_start=20,fps=10))
    data=dict(fps=10,raw_start=0,frames=199,cases=dict(
        a9_speed=dict(rows=speed,videos=dict(base,qwen=full,recam=recam,protected=part)),
        a7_delete=dict(rows=[dict(raw=i,a7_pixels=450,a7_after=0) for i in range(199)],
                       videos=dict(base,candidate=front,recam=front,protected=local)),
        ego_right_1=dict(rows=[dict(raw=i,offset_right_m=1) for i in range(199)],
                         videos=dict(base,recam=front,protected=local))))
    (media.parent/'data.js').write_text('window.sceneSingle='+json.dumps(data)+';',encoding='utf8')
    variants=[]
    for id_,label,peak,file in [('plus','加速',.5,'plus_0.mp4'),('base','原始',0,'832_0.mp4'),
                                ('minus','减速',-.5,'local_0.mp4')]:
        rows=[dict(raw=i,speed_mps=3+peak*max(0,1-abs(i-28)/18),
                   delta_m=1.92*peak*min(1,max(0,(i-10)/36))) for i in range(199)]
        variants.append(dict(id=id_,label=label,peak_mps=peak,path=file,rows=rows))
    (media.parent/'profiles.js').write_text('window.sceneProfiles='+json.dumps(
        dict(fps=10,frames=199,variants=variants))+';',encoding='utf8')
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
