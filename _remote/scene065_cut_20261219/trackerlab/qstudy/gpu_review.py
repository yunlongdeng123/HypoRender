"""Build offline GPU study data from audit.py verified.json receipts only.

Run from repository root. --image, --window and --distance take a verified.json
path or a label under qstudy/runs. Omitted phases use checks/qstudy_PHASE.json or
a single matching runs/*/verified.json. --check tests the published state plus
explicitly synthetic in-memory cases, never copying those cases to reports.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT.parents[3] / 'deliverables/research/scene065_cut_20261219'
HTML = PAGE / 'qstudy_gpu.html'
DATA = PAGE / 'qstudy_gpu_data.js'
MODELS = ('uniad', 'vad', 'sd')
PHASES = ('image', 'window', 'distance')
TIMES = ('60', '70', '75', '80', '95')
RANGE_TIMES = (60, 70, 75, 85)
GAPS = ('gap12', 'gap06')
ARMS = ('native', 'qwen', 'native_recam', 'qwen_recam')
MODES = ('cold', 'warm')
BASE = {'native_front', 'clean', 'qwen', 'actual'}
EXTRA = {'last':TIMES, 'four':('70',), 'nine':('75', '80'), 'seventeen':('75', '80')}


def need(test, why):
    if not test:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return isinstance(value, str) and bool(re.fullmatch('[a-f0-9]{64}',value))


def identify(q):
    need(set(MODELS).issubset(q), 'incomplete model set')
    if 'approved_cases' not in q:
        need(all('matched_n' in q[k] for k in MODELS), 'not a distance audit')
        return 'distance'
    return 'window' if q.get('window_sha256') else 'image'


def metric(x, planning):
    need(type(x['within']) is bool and type(x['hit']) is bool, 'invalid match')
    if x['within']:
        need(0 <= x['score'] <= 1 and 0 <= x['error_m'] <= 2.50001, 'candidate out of bounds')
    else:
        need(x['score'] is None and x['error_m'] is None, 'unmatched score must be null')
    for key in ('candidate','id'):
        need(x[key] is None or type(x[key]) is int, 'bad tracking ID')
    if planning:
        need(0 <= x['first_delta_m'] <= x['max_delta_m'] and math.isfinite(x['max_delta_m']),
             'bad displacement')
    return {k:x[k] for k in ('score','error_m','hit','within','candidate','id') +
            (('first_delta_m','max_delta_m') if planning else ())}


def validate(q, phase):
    need(identify(q) == phase, 'wrong phase')
    out = {'forwards':0, 'models':{}, 'sources':{}}
    for m in MODELS:
        r = q[m]
        need(digest(r['sha256']), 'bad model receipt hash')
        out['forwards'] += r['forwards']
        out['sources'][m] = r['sha256']
    if phase != 'distance':
        cases = q['approved_cases']
        need(set(cases)==set(TIMES) and digest(q['causal_sha256']), 'five decision points required')
        if phase=='window':
            need(digest(q['window_sha256']), 'missing window receipt')
        for t, keys in cases.items():
            need(len(keys)==len(set(keys)) and BASE <= set(keys), 'missing or duplicate controls')
            need(all(k in EXTRA and t in EXTRA[k] and (k!='seventeen' or phase=='window')
                     for k in set(keys)-BASE), 'unexpected guidance length')
        weights = read(ROOT.parent/'diag/precheck.json')['weights']
        for m in MODELS:
            r = q[m]
            need(r['model']==m and r['mode']=='extended' and r['weight']==weights[m]['sha256'],
                 'model identity or checkpoint mismatch')
            need(r['forwards']==20+sum(map(len,cases.values())), 'unexpected forward count')
            need([str(c['raw']) for c in r['controls']]==list(TIMES) and
                 all(0<=c['max_plan_m']<=.05 and 0<=c['local_abs']<=.005 for c in r['controls']),
                 'restoration check failed')
            need(set(r['rows'])==set(TIMES) and all(set(r['rows'][t])==set(cases[t]) for t in TIMES),
                 'image roster mismatch')
            out['models'][m] = {t:{a:metric(x,True) for a,x in r['rows'][t].items()} for t in TIMES}
            need(all(out['models'][m][t]['actual']['max_delta_m']==0 for t in TIMES),
                 'incorrect ReCam baseline')
        out.update(approved=cases,causal=q['causal_sha256'],window=q.get('window_sha256'))
        return out

    rejected = q[MODELS[0]]['rejected']
    blocked = {(r['name'],r['raw'],r['arm']) for r in rejected}
    need(len(blocked)==len(rejected) and all(r.get('reasons') for r in rejected), 'bad rejection list')
    need(all(n in GAPS and t in RANGE_TIMES and a in ARMS[2:] for n,t,a in blocked),
         'invalid rejected branch')
    common = [i for i in RANGE_TIMES if all(t!=i for _,t,_ in blocked)]
    keys = {f'{gap}/{t}/{h}/{arm}' for gap in GAPS for t in RANGE_TIMES for h in MODES
            for arm in ARMS if (gap,t,arm) not in blocked}
    out.update(common=common,rejected=rejected,hits={})
    for m in MODELS:
        r = q[m]
        need(r['raws']==common and r['matched_n']==len(common) and r['rejected']==rejected,
             'distance cohort differs by model')
        need(set(r['rows'])==keys and r['forwards']==26+len(keys), 'distance roster mismatch')
        values = out['models'][m] = {k:metric(x,False) for k,x in r['rows'].items()}
        hits = {f'{g}/{h}/{a}':sum(values[f'{g}/{t}/{h}/{a}']['hit'] for t in common)
                for g in GAPS for h in MODES for a in ARMS} if common else {}
        need(hits==r['hits'], 'common-cohort score mismatch')
        out['hits'][m] = hits
    return out


def resolve(label):
    p = Path(label)
    if not p.exists() and re.fullmatch('[A-Za-z0-9_-]+',label):
        p = ROOT/'runs'/label
    if p.is_dir():
        p = p/'verified.json'
    need(p.is_file(), f'missing audit {label}')
    return p


def collect(args):
    chosen = {}
    for phase in PHASES:
        arg = getattr(args,phase)
        default = PAGE/'checks'/f'qstudy_{phase}.json'
        if arg or default.is_file():
            chosen[phase] = resolve(arg) if arg else default
    locked = set(chosen)
    for p in sorted((ROOT/'runs').glob('*/verified.json')):
        phase = identify(read(p))
        if phase not in locked:
            need(phase not in chosen, f'multiple runs for {phase}, specify --{phase}')
            chosen[phase] = p
    result = {'figures':[], 'records':{}}
    for phase,p in chosen.items():
        result['records'][phase] = dict(validate(read(p),phase), sha256=sha(p))
    inputs = read(ROOT/'inputs.json')['cases']['75']
    for k,variant in inputs.items():
        img = PAGE/'media/qstudy'/(k+'.png')
        if img.is_file() and sha(img)==variant['views']['front']['sha256']:
            result['figures'].append(k)
    window_gate = PAGE/'checks/qstudy_window_gate.json'
    window_image = PAGE/'media/qstudy/seventeen.png'
    if 'window' in chosen and window_gate.is_file() and window_image.is_file():
        report = read(chosen['window'])
        case = read(window_gate)['cases']['75']
        if (report['window_sha256'] == sha(window_gate) and case['status'] == 'approved'
                and 'seventeen' in report['approved_cases']['75'] and sha(window_image) == case['sha256']):
            result['figures'].append('seventeen')
    return result


def encode(data):
    # Avoid file:// fetch and CORS restrictions. Keep the script safe to inline in a test.
    return 'window.qstudyGPU='+json.dumps(data,separators=(',',':'),allow_nan=False).replace('<', r'\u003c')+';\n'


def fixture(no_common=False):
    """Synthetic branch coverage in RAM only. Not a model or a simulated finding."""
    weights = read(ROOT.parent/'diag/precheck.json')['weights']
    z = '0'*64
    cases = {t:sorted(BASE|{a for a,ts in EXTRA.items() if t in ts}) for t in TIMES}
    rows = {}
    for t,arms in cases.items():
        rows[t] = {}
        for j,a in enumerate(arms):
            ok = j%3!=1
            rows[t][a] = dict(score=.4 if ok else None,error_m=1.25 if ok else None,
                within=ok,hit=ok,candidate=0 if ok else None,id=0 if ok else None,
                first_delta_m=0 if a=='actual' else .032,max_delta_m=0 if a=='actual' else .17)
    window = dict(approved_cases=cases,causal_sha256=z,window_sha256=z)
    image = dict(approved_cases={t:[a for a in names if a!='seventeen'] for t,names in cases.items()},
                 causal_sha256=z,window_sha256=None)
    distance = {}
    bad = list(RANGE_TIMES) if no_common else [70]
    common = [i for i in RANGE_TIMES if i not in bad]
    for m in MODELS:
        for q in (window,image):
            bank=q['approved_cases']
            q[m]=dict(sha256=z,model=m,mode='extended',weight=weights[m]['sha256'],
                forwards=20+sum(map(len,bank.values())),
                controls=[dict(raw=int(t),max_plan_m=0,local_abs=0) for t in TIMES],
                rows={t:{k:rows[t][k] for k in names} for t,names in bank.items()})
        reject=[dict(name='gap06',raw=t,arm='qwen_recam',reasons=['novel_red']) for t in bad]
        items={f'{g}/{t}/{h}/{a}':rows['60']['actual'] for g in GAPS for h in MODES for a in ARMS
               for t in RANGE_TIMES if not (g=='gap06' and t in bad and a=='qwen_recam')}
        distance[m]=dict(sha256=z,raws=common,matched_n=len(common),rows=items,
             forwards=len(items)+26,rejected=reject,
             hits={f'{g}/{h}/{a}':len(common) for g in GAPS for h in MODES for a in ARMS} if common else {})
    records = {phase:dict(validate(q,phase),sha256=z) for phase,q in
               [('window',window),('image',image),('distance',distance)]}
    # Ensure the renderer refuses an invalid count even if all source file names look correct.
    distance['vad']['matched_n']+=1
    try:
        validate(distance,'distance')
    except ValueError:
        pass
    else:
        raise RuntimeError('altered cohort accepted')
    return {'records':records,'figures':[],'fixture':True}


def check_ui(data):
    from playwright.sync_api import sync_playwright
    expected = set(data['records'])
    full = fixture()
    empty = fixture(True)
    cases = [('published',None),('fixture',full),
             ('empty-cohort',dict(empty,records={'distance':empty['records']['distance']})),
             ('pending',dict(records={},figures=[],fixture=True))]
    with sync_playwright() as session:
        browser = session.chromium.launch(channel='chrome', headless=True)
        for w in (1500,900,410):
            page = browser.new_page(viewport={'width':w,'height':1000})
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('requestfailed',lambda r:errors.append(r.url))
            for key,stub in cases:
                if stub is None:
                    page.goto(HTML.as_uri())
                else:
                    markup=HTML.read_text(encoding='utf-8')
                    script='<script src="qstudy_gpu_data.js"></script>'
                    need(script in markup, 'missing data script')
                    page.set_content(markup.replace(script,'<script>'+encode(stub)+'</script>'))
                active=set(stub['records']) if stub is not None else expected
                need(page.locator('[data-phase]').count()==len(active), 'wrong phase count')
                for phase in sorted(active):
                    page.locator(f'[data-phase="{phase}"]').click()
                    if phase=='distance':
                        for m in MODES:
                            page.locator(f'[data-history="{m}"]').click()
                            for t in RANGE_TIMES:
                                page.locator(f'[data-raw="{t}"]').click()
                                need(page.locator('#detail tbody tr').count()==8,'distance details')
                        if key=='empty-cohort':
                            need('无共同' in page.locator('#matched').inner_text(),'zero coverage')
                        if key=='fixture':
                            page.locator('[data-raw="70"]').click()
                            need('未通过' in page.locator('#detail').inner_text(),'missing rejected flag')
                    else:
                        for t in TIMES:
                            page.locator(f'[data-raw="{t}"]').click()
                        for m in ('score','error_m','first_delta_m','max_delta_m'):
                            page.locator(f'[data-metric="{m}"]').click()
                        page.locator('#from').select_option('clean')
                        page.locator('#to').select_option('qwen')
                        need(page.locator('#paired tbody tr').count()==3,'model summary')
                        need(page.locator('#planTable tbody tr').count()==3,'paired plan')
                        if key=='fixture':
                            need('3.20' in page.locator('#planTable tbody').text_content(),'cm conversion')
                        if phase=='window' and key=='fixture':
                            page.locator('#from').select_option('four')
                            page.locator('#to').select_option('seventeen')
                            need('无共同' in page.locator('#paired').inner_text(),'empty image pair')
                            need(page.locator('#plans').is_hidden(), 'stale planning comparison')
                    need(page.evaluate('document.documentElement.scrollWidth<=innerWidth'), 'page overflow')
                if key=='published' and data['figures']:
                    for option in data['figures']:
                        page.locator('#photoB').select_option(option)
                        page.wait_for_function('Array.from(document.images).every(x=>x.complete&&x.naturalWidth===480)')
                need(not errors,repr(errors))
                need(page.evaluate('document.documentElement.scrollWidth<=innerWidth'), 'page overflow')
            print('Chrome',w,'published and in-memory fixtures passed')
            page.close()
        browser.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for phase in PHASES:
        parser.add_argument('--'+phase,metavar='LABEL_OR_JSON')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=collect(args)
    DATA.write_bytes(encode(data).encode('utf-8'))
    print('verified phases',list(data['records']),'data',sha(DATA))
    if args.check:
        check_ui(data)


if __name__=='__main__':
    main()
