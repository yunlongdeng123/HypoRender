"""Verify the complete image/prefix/weight chain before comparing scores."""
from pathlib import Path
from collections import Counter
import json
import hashlib
import re
import argparse
import math

D = Path(__file__).resolve().parent
T, J = D.parent, D.parent.parent
OLD = T / 'diag/gpu/gpu1221a/image'
MODELS = ('uniad', 'vad', 'sd')


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text())


def load(label, model):
    assert re.fullmatch('[a-zA-Z0-9_-]+',label)
    path = D / 'runs' / label / model / 'complete.json'
    data = read(path)
    assert data['model'] == model and not data['applied_actions']
    assert data['weight'] == read(T/'diag/precheck.json')['weights'][model]['sha256']
    assert data['forwards'] == len(data['observations'])+len(data['history'])
    return path, data


def check_prefix(history, start, end):
    seq = read(T/'inputs.json')['frames']
    assert [x['raw'] for x in history] == list(range(start,end+1,5))
    assert all(x['bgr'] == seq[x['raw']//5]['variants']['actual']['bgr'] for x in history)


def changes(plan, baseline):
    assert len(plan)==len(baseline)==6
    shifts=[math.dist(x,y) for x,y in zip(plan,baseline)]
    assert all(math.isfinite(x) for x in shifts)
    return dict(first_delta_m=round(shifts[0],6),max_delta_m=round(max(shifts),6))


def metric(r, baseline=None):
    m = r['a17']
    q = m.get('query',m)
    return dict(score=q['score'] if q['within'] else None,
                error_m=q['error_m'] if q['within'] else None, hit=m['hit'],
                nearest_m=q['nearest_m'],nearest_score=q['nearest_score'],
                candidate=q['candidate_id'], id=m['id'], within=q['within'],
                **(changes(r['plan'],baseline) if baseline is not None else {}))


def snapshot():
    assert __debug__ and sha(T/'inputs.json') == read(D/'inputs.json')['index']
    return read(D/'inputs.json')['cases']


def history_gpu(bank):
    seq = read(T/'inputs.json')['frames']
    full = [f['variants']['actual']['bgr'] for f in seq[:15]]
    arms = bank['75']
    sources = {}
    out = {}
    for m in MODELS:
        path = OLD / m / 'complete.json'
        d = read(path)
        assert d['weight'] == read(T/'diag/precheck.json')['weights'][m]['sha256']
        assert not d['closed_loop']
        check_prefix(d['history'],0,85)
        sources[str(path.relative_to(J))] = sha(path)
        rows = {r['name']:r for r in d['observations'] if r['raw']==75 and r['mode']=='warm'}
        out[m] = {}
        for k in ('actual','clean','nine'):
            r = rows[k]
            assert r['prefix_steps']==15 and r['bgr']==arms[k]['bgr']
            out[m][k] = metric(r,rows['actual']['plan'])
    q, r = [J/f'trackwhy/{name}.json' for name in ('isolated075_qwen','matched075')]
    sources.update({str(f.relative_to(J)):sha(f) for f in [q,r]})
    single, matched = read(q),read(r)
    for doc in (single,matched):
        assert doc['applied_actions']==0 and not doc['closed_loop']
        assert doc['model']==read(OLD/'uniad/complete.json')['weight']
        assert doc['exact_history']==list(range(0,75,5))
    for key, arm in dict(qwen=single,**matched['arms']).items():
        k = 'actual' if key=='baseline' else key
        v = arms[k]
        i,x = arm['intervention'],arm['result']
        assert arm['exact_history']==list(range(0,75,5)) and i['pixels']==full+[v['bgr']]
        expected = v['views']['front']['sha256']
        if k=='actual':
            replay = read(D/'causal.json')['cases']['75']['arms']['baseline']['replay']
            assert replay['exact_rgb']
            expected = replay['sha256']
        assert i['sha256']==expected and x['bgr']==v['bgr'] and x['raw']==75
        c = x['id0']
        assert c['pre']==0 and c['error_m']<=2.5 and c['reason']=='below_active_threshold'
        assert c['score']<x['active']==.35 and not x['emitted']['any_2p5']
        row = dict(score=round(c['score'],6),error_m=round(c['error_m'],5),
                   candidate=0,id=None,within=True,hit=False,occ=x['occ']['hit'],cells=x['occ']['cells'])
        if k in out['uniad']:
            assert all(out['uniad'][k][field]==row[field] for field in ('score','error_m','candidate','hit'))
        row.update(changes(x['plan'], matched['arms']['baseline']['result']['plan']))
        out['uniad'][k] = row
    return out,sources


def image(label, model, mode, bank):
    path,d = load(label,model)
    assert d['mode']==mode and d['source']==sha(D/'paired.py') and d['inputs_sha256']==sha(D/'inputs.json')
    assert d['device']==('cuda' if mode=='extended' else 'cpu')
    if mode=='focus':assert d['driver']==sha(D/'focus.py')
    start = 60 if mode=='short' else 0
    ticks = [75] if mode in ('focus','short') else [60,70,75,80,95]
    check_prefix(d['history'],start,max(ticks))
    assert [r['raw'] for r in d['controls']]==ticks
    assert all(r['max_plan_m']<=.05 and r['local_abs']<=.005 for r in d['controls'])
    out = {}
    for raw in ticks:
        case = bank[str(raw)]
        wanted = set(case) - ({'native_front'} if mode=='focus' else set())
        rows = [r for r in d['observations'] if r['raw']==raw]
        assert Counter(r['arm'] for r in rows)==Counter(wanted)
        now = out[str(raw)] = {}
        baseline, = [r['plan'] for r in rows if r['arm']=='actual']
        for r in rows:
            k = r['arm']
            assert r['bgr']==case[k]['bgr'] and r['prefix_steps']==(raw-start)//5
            now[k] = metric(r,baseline)
        assert now['actual']['hit']==metric(d['history'][(raw-start)//5])['hit']
    assert len(d['observations'])==sum(map(len,out.values()))
    return dict(model=model,mode=mode,forwards=d['forwards'],weight=d['weight'],sha256=sha(path),
                seconds=d['elapsed'],controls=d['controls'],rows=out,boot=d['boot'])


def cpu(partial=False):
    bank = snapshot()
    gpu,files = history_gpu(bank)
    records,delta = {},{}
    for key,label,model,mode in [('short','cpu1','vad','short'),('sd','cpu2','sd','full'),('vad','cpu3','vad','focus')]:
        if partial and not (D/'runs'/label/model/'complete.json').is_file(): continue
        r = records[key] = image(label,model,mode,bank)
        if mode=='short':continue
        delta[key]={}
        for arm,old in gpu[model].items():
            new = r['rows']['75'][arm]
            ok = new['within'] and old['within']
            delta[key][arm]=dict(score=round(new['score']-old['score'],7) if ok else None,
                    error_m=round(new['error_m']-old['error_m'],6) if ok else None, hit_equal=new['hit']==old['hit'])
    causal = read(D/'causal.json')
    return dict(experiment='a17_frozen_l1_qstudy',source=sha(Path(__file__)),inputs_sha256=sha(D/'inputs.json'),
                pixels={k:causal['cases']['75']['arms'][k]['paired'] for k in ('last','nine')},
                policy_hz=2,source_hz=10,readout=68,context=17,front_only=True,
                gpu_archive=gpu, archive_sources=files,cpu=records,repeat_differences=delta,
                forwards=sum(r['forwards'] for r in records.values()),new_gpu_forwards=0,applied_actions=0,
                pending=read(D/'causal.json')['pending'],distance_ready=len(read(D/'range_source.json')['rows']))


def distance(label,m):
    f,d = load(label,m)
    assert d['device']=='cuda' and d['inputs_sha256']==sha(D/'range_recam.json') and d['code']==sha(D/'range_replay.py')
    doc = read(D/'range_recam.json')
    check_prefix(d['history'],0,85)
    by = {(r['name'],r['raw']):r['arms'] for r in doc['rows']}
    assert len(by)==8 and len(d['controls'])==8 and all(r['local_abs']<=.005 and r['max_plan_m']<=.05 for r in d['controls'])
    expected = {(name,t,mode,k) for (name,t),arms in by.items() for mode in ('cold','warm') for k in arms}
    results = {}
    for r in d['observations']:
        key = name,t,mode,k = r['name'],r['raw'],r['mode'],r['arm']
        assert by[name,t][k]['bgr']==r['bgr'] and r['prefix_steps']==(0 if mode=='cold' else t//5)
        if mode=='restore':continue
        assert key in expected and key not in results
        results[key]=metric(r)
    assert set(results)==expected
    # Only contrast identical raw timestamps where every arm at BOTH distances was admitted.
    common = sorted(t for name,t in by if name=='gap06' and all(len(by[n,t])==4 for n in ('gap06','gap12')))
    counts = {f'{n}/{h}/{k}':sum(results[n,t,h,k]['hit'] for t in common)
              for n in ('gap06','gap12') for h in ('cold','warm')
              for k in ('native','qwen','native_recam','qwen_recam')} if common else {}
    return dict(raws=common,matched_n=len(common),hits=counts,rejected=doc['rejected'],sha256=sha(f),
                forwards=d['forwards'],rows={'/'.join(map(str,k)):v for k,v in results.items()})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['partial','cpu','image','window','distance'])
    parser.add_argument('label',nargs='?')
    args=parser.parse_args()
    if args.phase in ('partial','cpu'):
        result=cpu(args.phase=='partial')
        print('CPU forwards',result['forwards'],list(result['cpu']),result['repeat_differences'])
        if args.phase=='partial':return
        assert result['forwards']==73
        dest=D/'cpu_comparison.json'
    else:
        assert re.fullmatch('[a-zA-Z0-9_-]+',args.label)
        dest=D/'runs'/args.label/'verified.json'
        if args.phase in ('image','window'):
            import os
            os.environ['QSTUDY_WINDOW']='1' if args.phase=='window' else '0'
            import extend
            bank=extend.merge(read(D/'inputs.json'))
            result={m:image(args.label,m,'extended',bank) for m in MODELS}
            result['causal_sha256']=sha(D/'causal.json')
            result['window_sha256']=sha(D/'window.json') if args.phase=='window' else None
            result['approved_cases']={t:list(arms) for t,arms in bank.items()}
        else:result={m:distance(args.label,m) for m in MODELS}
    body=json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n'
    if dest.exists():assert dest.read_text()==body
    else:dest.write_text(body)
    print(dest.name,sha(dest))


if __name__=='__main__':main()
