"""Offline checks for the queue viewer and its JupyterLab embed.

Run in the project root on AutoDL after bash tests/browser_setup.sh.
No event listeners or debugging sockets are exposed outside these child processes.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / '.tools'
REPORT = ROOT / 'reports'
CHROME = TOOLS / 'chromium'
NOTEBOOK = REPORT / '查看回放.ipynb'


def ensure(flag, msg):
    if not flag:
        raise AssertionError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def environment(tmp):
    return {**os.environ, 'HOME': str(tmp), 'XDG_CACHE_HOME': str(tmp),
            'XDG_CONFIG_HOME': str(tmp), 'XDG_RUNTIME_DIR': str(tmp),
            'JUPYTER_RUNTIME_DIR': str(tmp), 'IPYTHONDIR': str(tmp/'ipython'),
            'FONTCONFIG_FILE': str(TOOLS/'fonts.conf'), 'TMPDIR': str(tmp),
            'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES':'',
            'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}


class Browser:
    def __init__(self, tmp):
        self.tmp = tmp
        self.data = b''
        self.seq = 0
        self.errors = []
        self.external = []
        self.sid = ''
        self.contexts = {}
        self.log = (tmp/'cdp.log').open('w')
        rd, self.to_chrome = os.pipe()
        self.from_chrome, wr = os.pipe()

        def child_fds():
            os.dup2(rd, 3)
            os.dup2(wr, 4)
            os.set_inheritable(3, True)
            os.set_inheritable(4, True)

        try:
            self.proc = subprocess.Popen([
                str(CHROME), '--remote-debugging-pipe', '--headless',
                '--disable-gpu', '--disable-gpu-compositing', '--disable-dev-shm-usage',
                '--disable-software-rasterizer', '--disable-extensions',
                '--disable-sync', '--disable-background-networking',
                '--no-sandbox', '--no-zygote', '--no-first-run', '--no-default-browser-check',
                '--host-resolver-rules=MAP * ~NOTFOUND', '--lang=zh-CN',
                '--user-data-dir='+str(tmp/'profile'), 'about:blank'],
                close_fds=False, preexec_fn=child_fds, env=environment(tmp),
                stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL)
        finally:
            os.close(rd)
            os.close(wr)

    def __enter__(self):
        self.version = self.command('Browser.getVersion')['product']
        targets = self.command('Target.getTargets')['targetInfos']
        tid = next((t['targetId'] for t in targets if t['type']=='page'), None)
        tid = tid or self.command('Target.createTarget', url='about:blank')['targetId']
        self.sid = self.command('Target.attachToTarget', targetId=tid, flatten=True)['sessionId']
        for feature in ('Page.enable','Runtime.enable','Network.enable'):
            self.command(feature)
        return self

    def __exit__(self, *args):
        if self.proc.poll() is None:
            try:
                self.command('Browser.close', root=True)
            except (BrokenPipeError, OSError, RuntimeError):
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)
        os.close(self.to_chrome)
        os.close(self.from_chrome)
        self.log.close()
        if args[0]:
            print((self.tmp/'cdp.log').read_text()[-500:], file=sys.stderr)

    def command(self, method, root=False, **params):
        self.seq += 1
        cmd = {'method':method,'id':self.seq,'params':params}
        if self.sid and not root:
            cmd['sessionId'] = self.sid
        raw = json.dumps(cmd).encode()+b'\x00'
        while raw:
            raw = raw[os.write(self.to_chrome, raw):]
        limit = time.monotonic()+15
        while True:
            while b'\x00' not in self.data:
                ensure(select.select([self.from_chrome], [], [], max(0,limit-time.monotonic()))[0],
                       'Timeout on '+method)
                chunk = os.read(self.from_chrome, 131072)
                if not chunk:
                    raise RuntimeError((self.tmp/'cdp.log').read_text()[-1000:])
                self.data += chunk
            data, self.data = self.data.split(b'\0',1)
            msg = json.loads(data)
            if msg.get('id') == self.seq:
                ensure('error' not in msg, str(msg.get('error')))
                return msg.get('result', {})
            event = msg.get('method')
            p = msg.get('params', {})
            if event == 'Runtime.exceptionThrown':
                error = p['exceptionDetails']
                self.errors.append(error.get('exception',{}).get('description',error['text'])[:300])
            elif event == 'Runtime.consoleAPICalled' and p.get('type')=='error':
                self.errors.append(str(p['args'])[:300])
            elif event == 'Network.requestWillBeSent':
                url = p['request']['url']
                if url.startswith(('http:','https:','ws:','wss:')):
                    self.external.append(url[:80])
            elif event == 'Runtime.executionContextsCleared':
                self.contexts.clear()
            elif event == 'Runtime.executionContextDestroyed':
                self.contexts.pop(p.get('executionContextId'), None)
            elif event == 'Runtime.executionContextCreated':
                ctx=p['context']
                self.contexts[ctx['id']] = ctx.get('auxData',{}).get('frameId')

    def js(self, code, ctx=None):
        extra = {} if ctx is None else {'contextId':ctx}
        out = self.command('Runtime.evaluate', expression=code,
                           returnByValue=True, awaitPromise=True, **extra)
        ensure('exceptionDetails' not in out, str(out.get('exceptionDetails'))[:360])
        return out['result'].get('value')

    def viewport(self, width, height):
        self.command('Emulation.setDeviceMetricsOverride', width=width, height=height,
                     deviceScaleFactor=1, mobile=False)

    def wait(self, code, ctx=None):
        start = time.monotonic()
        while not self.js(code,ctx):
            ensure(time.monotonic()-start < 12,'Failed waiting for '+code+' '+str(self.errors))
            time.sleep(.08)

    def click(self, selector):
        x,y = self.js('''(() => {
            const el=document.querySelector(%s)
            el.scrollIntoView({block:'center',behavior:'instant'})
            const r=el.getBoundingClientRect()
            return [r.x+r.width/2,r.y+r.height/2]
        })()''' % json.dumps(selector))
        for action in ('mousePressed','mouseReleased'):
            self.command('Input.dispatchMouseEvent', type=action, x=x, y=y, button='left',clickCount=1)

    def screenshot(self, name):
        data = self.command('Page.captureScreenshot', format='png',captureBeyondViewport=False)['data']
        (TOOLS/name).write_bytes(base64.b64decode(data))


class EmbedParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.docs = []

    def handle_starttag(self, tag, attrs):
        if tag == 'iframe':
            attrs = dict(attrs)
            ensure(attrs.get('sandbox') == 'allow-scripts', 'sandbox permissions')
            self.docs.append(attrs['srcdoc'])


def notebook_html(tmp, cwd):
    """Execute cells in memory. Keep the delivered notebook free of stored HTML."""
    import nbformat
    from nbclient import NotebookClient
    n = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(n)
    ensure(not any(c.get('outputs') for c in n.cells),'Notebook must not retain prior outputs')
    env = environment(tmp)
    env['PATH'] = str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    client = NotebookClient(n,timeout=45,kernel_name='python3')
    executed = client.execute(cwd=str(cwd),env=env)
    html, = [x.data['text/html'] for c in executed.cells for x in c.get('outputs',[])
             if 'text/html' in x.get('data',{})]
    parser=EmbedParser()
    parser.feed(html)
    ensure(parser.docs==[(cwd/'index.html').read_text(encoding='utf8')], 'Notebook differs from HTML')
    out=tmp/'frame.html'
    out.write_text('<!doctype html><meta charset=utf-8>'+html,encoding='utf8')
    return out


def test_embed(browser, path):
    browser.viewport(1200,980)
    browser.command('Page.navigate',url=path.as_uri())
    browser.wait('document.querySelector("iframe") && document.readyState==="complete"')
    tree=browser.command('Page.getFrameTree')['frameTree']
    frame, = tree['childFrames']
    fid=frame['frame']['id']
    ctx=next(ctx for ctx,k in browser.contexts.items() if k==fid)
    browser.wait('window.viewer?.inspect && document.readyState==="complete"',ctx)
    check=browser.js("""(() => {
        const read=()=>viewer.inspect().index
        document.querySelector('#reset').click()
        const zero=read()
        document.querySelector('#next').click()
        const cs=Array.from(document.querySelectorAll('canvas'))
        return {start:zero,next:read(),canvases:cs.length,
                visible:cs.every(c=>c.width>0&&c.height>0),
                width:innerWidth,scrollWidth:document.documentElement.scrollWidth}
    })()""",ctx)
    ensure(check['start']==0 and check['next']==1 and check['visible'] and
           check['canvases']>=5 and check['scrollWidth']<=check['width']+1, check)
    return check


def verify_source(run, html):
    src = (run/'viewer.json').read_bytes()
    data = json.loads(src)
    summary = json.loads((run/'summary.json').read_bytes())
    ensure(digest(src)==summary['viewer_sha256'], 'Viewer source digest mismatch')
    page=html.read_text(encoding='utf8')
    ensure(f'<meta name="source-sha256" content="{digest(src)}">' in page, 'HTML refers to a stale run')
    embedded = page.split('<script id="payload" type="application/json">',1)[1].split('</script>',1)[0]
    ensure(json.loads(embedded)==data, 'Source payload altered')
    for case in data['cases']:
        name=case['id']
        trace=(run/(name+'.json')).read_bytes()
        ensure(digest(trace)==summary['cases'][name]['sha256'], 'Trace digest mismatch '+name)
        full=json.loads(trace)
        ensure(all(full[k]==case[k] for k in case),'Case drift '+name)
    return dict(run=run.name,viewer_sha256=digest(src),page_sha256=digest(page.encode('utf8')),
                notebook_sha256=digest(NOTEBOOK.read_bytes()),cases=len(data['cases']),
                states=sum(len(c['frames']) for c in data['cases']),
                events=sum(len(c['events']) for c in data['cases']),
                road_lines=len(data['lines']))


# Interact only via the public controls. Compare the selected view with the
# embedded source verified byte-for-byte against the simulator's trace above.
VALIDATOR = r"""(() => {
 const el=id=>document.getElementById(id)
 const data=JSON.parse(el('payload').textContent)
 const byId=new Map(data.cases.map(c=>[c.id,c]))
 const close=(x,y)=>Math.abs(x-y)<1e-6
 const require=(test,text)=>{if(!test)throw new Error(text)}
 const pick=(key,value,kind='change')=>{
   const v=el(key)
   v.value=String(value)
   require(v.value===String(value),'missing option '+key+'='+value)
   v.dispatchEvent(new Event(kind,{bubbles:true}))
 }
 const sides=['A','B']
 const ids=()=>sides.map(s=>el('case'+s).value)
 const at=(rec,t)=>t>rec.frames.at(-1).t+1e-8?null:rec.frames.findLast(f=>f.t<=t+1e-8)
 const stats={cases:0,paired_cursors:0,metrics:0,events:0,actors:0,presets:0}
 const readMetric=(actual,expected,label)=>{
   if(!Number.isFinite(expected)){
     require(actual==='—',label+' unavailable, displayed '+actual)
   }else{
     require(Math.abs(Number(actual)-expected)<=.00500001,label+' displayed '+actual+' expected '+expected)
   }
   stats.metrics++
 }
 const check=(i=null)=>{
   const v=viewer.inspect(), pos=+el('seek').value
   const cc=ids().map(key=>byId.get(key))
   const grid=Array.from(new Set(cc.flatMap(c=>c.frames.map(f=>f.t)))).sort((a,b)=>a-b)
   require(v.index===pos&&grid.length===1+Number(el('seek').max),'seek position or maximum')
   require(i===null||pos===i,'wrong cursor '+pos+' vs '+i)
   require(close(v.t,grid[pos])&&Math.abs(parseFloat(el('time').textContent)-v.t)<.00051,'clock drift')
   require(v.car===el('pick').value,'actor selection')
   for(let j=0;j<sides.length;j++){
     const s=sides[j], c=cc[j],f=at(c,v.t)
     require(JSON.stringify(f)===JSON.stringify(v[s]),'wrong state '+s+' '+c.id+' '+v.t)
     for(const [key,id] of [['s','dist'],['v','vel'],['gap','gap']])
       readMetric(el(id+s).textContent,f?.cars.ego[key],s+':'+key)
     for(const key of ['v','a','gap']){
       const label=document.querySelector('[data-key="'+key+'"] .plot-label .'+s).textContent
       require(label.startsWith(s+' '),'plot legend '+label)
       readMetric(label.slice(2),f?.cars[v.car]?.[key],s+':'+v.car+' '+key)
     }
   }
   stats.paired_cursors++
   return pos
 }
 const jump=i=>{pick('seek',i,'input');check(i)}
 const pixels=()=>{
   const out={}
   for(const id of ['bevA','bevB','plotV','plotA','plotG']){
     const c=el(id),n=c.getBoundingClientRect()
     require(n.width>90&&n.height>40&&n.left>=-1&&n.right<=innerWidth+1,'canvas layout '+id)
     const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data
     let hash=2166136261, colors=new Set()
     for(let p=0;p<pixels.length;p+=16){
       const k=(pixels[p]<<16)+(pixels[p+1]<<8)+pixels[p+2]
       colors.add(k)
       hash=Math.imul(hash^k,16777619)
     }
     require(colors.size>8,'blank plot '+id)
     out[id]=hash>>>0
   }
   return out
 }
 const runCase=(k,allEvents)=>{
   const c=data.cases[k],side=sides[k%2]
   pick('case'+side,c.id)
   const max=+el('seek').max
   for(const i of new Set([0,10,29,70,71,80,133,max].filter(i=>i<=max)))jump(i)
   jump(Math.min(88,max))
   for(const a of c.actors){pick('pick',a);check();stats.actors++}
   const buttons=Array.from(el('events'+side).querySelectorAll('button'))
   const expected=[...c.events].sort((a,b)=>a.t-b.t)
   require(buttons.length>=expected.length,'event count '+c.id)
   for(const e of expected){
     const btn=buttons.find(b=>close(+b.dataset.time,e.t)&&
             b.querySelector('b').textContent===e.kind&&b.querySelector('span').textContent===e.actor)
     require(!!btn,'missing event '+JSON.stringify(e))
     if(allEvents||e===expected[0]||e===expected.at(-1)){
        btn.click()
        check(+btn.dataset.step)
        require(Math.abs(viewer.inspect().t-e.t)<.001,'event time '+e.kind)
        stats.events++
     }
   }
   stats.cases++
   return stats
 }
 for(const side of sides){
   require([...el('case'+side).options].length===data.cases.length,'selector '+side)
 }
 const presets=()=>{
   for(const b of document.querySelectorAll('#presets button')){
     b.click();check();stats.presets++
     require(b.getAttribute('aria-pressed')==='true','preset not active')
   }
   require(stats.presets>0,'no presets')
   return stats
 }
 window.audit={stats,check,pixels,jump,ids,runCase,presets,pick}
 return check()
})()"""


def test_layout(browser, width, height, html, count):
    browser.viewport(width,height)
    page = browser.command('Page.navigate',url=html.as_uri())
    ensure('errorText' not in page, page.get('errorText'))
    browser.wait('typeof viewer!=="undefined"&&viewer.inspect&&document.readyState==="complete"')
    js=browser.js
    js('document.fonts.ready.then(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true)))))')
    layout=js('''({width:innerWidth,height:innerHeight,contentWidth:document.documentElement.scrollWidth,
                  contentHeight:document.documentElement.scrollHeight})''')
    ensure(layout['contentWidth']<=layout['width']+1,'Overflow '+str(layout))
    js(VALIDATOR)
    browser.screenshot('viewer-'+str(width)+'.png')
    first = js('audit.ids()')
    browser.click('#swap')
    ensure(js('audit.ids()')==first[::-1], 'Swap failed')
    browser.click('#reset')
    js('audit.check(0)')
    browser.click('#next')
    js('audit.check(1)')
    browser.click('#prev')
    js('audit.check(0)')
    start = js('audit.pixels()')
    # Use actual mouse input to scrub both screens simultaneously.
    x,y,w=js('''(() => {const s=document.getElementById('seek');
       s.scrollIntoView({block:'center',behavior:'instant'});
       const r=s.getBoundingClientRect();return [r.left,r.top+r.height/2,r.width]})()''')
    for act,ratio in [('mousePressed',.15),('mouseMoved',.4),('mouseMoved',.61),('mouseReleased',.61)]:
        browser.command('Input.dispatchMouseEvent', type=act,x=x+ratio*w, y=y, button='left',
                        buttons=0 if act=='mouseReleased' else 1,clickCount=1)
    cursor=js('audit.check() / Number(document.getElementById("seek").max)')
    ensure(.55<cursor<.7,'Physical slider drag '+str(cursor))
    later=js('audit.pixels()')
    ensure(all(start[k]!=later[k] for k in start),'One or more canvases did not change')
    js('audit.pick("speed", "2");audit.jump(20)')
    browser.click('#play')
    browser.wait('viewer.inspect().index>21')
    browser.click('#play')
    paused=js('audit.check()')
    time.sleep(.15)
    js('audit.check('+str(paused)+')')
    browser.click('#plotV')
    ensure(js('audit.check()')!=paused,'Chart click failed')
    for k in range(count):
        js('audit.runCase('+str(k)+','+str(width==1440).lower()+')')
    layout.update(js('audit.presets()'))
    ensure(not browser.errors and not browser.external,(browser.errors,browser.external))
    print(layout,flush=True)
    return layout


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,help='Remote run directory with viewer.json and summary.json')
    p.add_argument('--receipt',type=Path,default=REPORT/'browser_check.json')
    opts=p.parse_args()
    html=REPORT/'index.html'
    receipt=verify_source(opts.run,html)
    if hasattr(os,'sched_getaffinity'):
        cpus=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,[14,15] if {14,15}<=set(cpus) else cpus[:2])
    with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
        tmp=Path(temp)
        embed=notebook_html(tmp,REPORT)
        with Browser(tmp) as browser:
            receipt['browser']=browser.version
            receipt['notebook_embed']=test_embed(browser,embed)
            receipt['views']=[test_layout(browser,w,h,html,receipt['cases'])
                              for w,h in ((1440,1050),(780,1180),(375,812))]
            ensure(receipt['views'][0]['events']==receipt['events'],'Incomplete event coverage')
            receipt.update(console_errors=browser.errors,external_requests=browser.external,
                           interactions=['swap','scrub','step','play','pause','chart','presets','actor','events'])
    ensure(receipt['page_sha256']==digest(html.read_bytes()), 'Page changed during QA')
    receipt['passed']=True
    opts.receipt.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('Browser and notebook checks passed',flush=True)


if __name__=='__main__':
    main()
