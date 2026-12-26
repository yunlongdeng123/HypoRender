"""Audit registration coverage and paired pixel changes from immutable score rows."""
from pathlib import Path
import hashlib,json,math
import numpy as np

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

F=HERE.parent/'records/visual.json'
q=read(F)
labels=q['labels']
assert labels==['real']+q['visual_labels']
assert len(q['scores'])==len(labels)-1
columns=[]
proof={}
for name,score in zip(labels[1:],q['scores']):
    folder=Path(score['dir'])
    path=folder/'rows.json'
    summary=folder/'summary.json'
    assert digest(summary)==score['sha256']
    meta=read(summary)
    assert meta['routes']==['real','legacy','trial'] and meta['files']['rows.json']==digest(path)
    proof[name]=dict(summary=score['sha256'],rows=meta['files']['rows.json'])
    rows={}
    for unit in read(path):
        if unit['actor']=='static': continue
        key=(unit['raw'],unit['pair'],unit['actor'])
        assert key not in rows
        rows[key]=(unit['n'],unit['px'])
    assert len(rows)==54
    columns.append(rows)
assert all(set(c)==set(columns[0]) for c in columns)
units=[]
for key in sorted(columns[0]):
    points,px=columns[0][key]
    series=[c[key][1] for c in columns]
    assert all(c[key][0]==points for c in columns)
    if px is None:
        assert all(v is None for v in series)
        continue
    assert all(v is not None and len(v)==3 for v in series)
    for v in series:
        for a,b in zip(px[:2],v[:2]):
            assert (a is b) if None in (a,b) else abs(a-b)<1e-12
    values=dict(zip(labels,[px[0]]+[v[-1] for v in series]))
    assert all(p is None or (math.isfinite(p) and p>=0) for p in values.values())
    units.append(dict(raw=key[0],pair=key[1],actor=key[2],points=points,px=values,all_success=None not in values.values()))
vehicle=q['groups']['vehicle']
assert len(units)==vehicle['eligible']==48
assert [sum(x['px'][k] is not None for x in units) for k in labels]==vehicle['success']
shared=[x for x in units if x['all_success']]
assert len(shared)==vehicle['common']==15
np.testing.assert_allclose([np.mean([x['px'][k] for x in shared]) for k in labels],vehicle['px'],atol=1e-12,rtol=0)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def analyze(first,last):
    def side(x):
        a,b=x['px'][first],x['px'][last]
        return ('common' if b is not None else 'lost') if a is not None else ('new' if b is not None else 'neither')

    def stats(group):
        values=np.asarray([[x['px'][first],x['px'][last]] for x in group])
        if not len(group):
            return dict(n=0)
        delta=values[:,1]-values[:,0]
        return dict(n=len(group),mean_px=values.mean(0).tolist(),p95_px=np.percentile(values,95,axis=0).tolist(),
                    delta_px=mean(delta),sum_delta_px=float(delta.sum()),higher=int((delta>0).sum()),lower=int((delta<0).sum()))

    def breakdown(group):
        mutual=[x for x in group if side(x)=='common']
        paired=[x for x in mutual if x['px']['real'] is not None]
        result=dict(eligible=len(group),common=stats(mutual),paired=stats(paired),
                    all_methods=stats([x for x in group if x['all_success']]),
                    neither=sum(side(x)=='neither' for x in group))
        for k,label in [('new',last),('lost',first)]:
            xs=[x for x in group if side(x)==k]
            result[k]=dict(n=len(xs),available_px=mean([x['px'][label] for x in xs]))
        assert len(group)==sum(result[n]['n'] for n in ('new','lost','common'))+result['neither']
        return result

    actors=sorted({x['actor'] for x in units})
    output=dict(methods=[first,last],total=breakdown(units))
    for kind in ('pair','actor'):
        output[kind]={key:breakdown([x for x in units if x[kind]==key]) for key in sorted({x[kind] for x in units})}
    output['pair_actor']={pair+'_'+a:breakdown([x for x in units if (x['pair'],x['actor'])==(pair,a)])
                          for pair,a in sorted({(x['pair'],x['actor']) for x in units})}
    output['leave_out_actor']={}
    for a in actors:
        kept=breakdown([x for x in units if x['actor']!=a])
        output['leave_out_actor'][a]={k:dict(n=kept[k]['n'],delta_px=kept[k].get('delta_px')) for k in ('paired','all_methods')}
    ref=q['differences'][first+' to '+last]['groups']['vehicle']['px']
    paired=output['total']['paired']
    assert paired['n']==ref['n']
    np.testing.assert_allclose(paired['mean_px'],ref['mean'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(paired['delta_px'],ref['delta'],atol=1e-12,rtol=0)
    output['total']['paired']['ci95_px_from_visual']=ref['ci']
    return output


comparisons={}
for first in ('D5K+','D10K+'):
    v=analyze(first,'D15K+')
    comparisons[first+' to D15K+']=v
    print(first,v['total'])
    for field in ('pair','actor'):
        for k,x in v[field].items():
            print(k, x['common']['n'],x['lost']['n'],x['new']['n'],x['paired'].get('delta_px'),x['all_methods'].get('delta_px'),x['new']['available_px'])
    print('leave one out',v['leave_out_actor'])
out=dict(source=digest(Path(__file__)),visual_sha=digest(F),scores=proof,
         definitions=dict(unit='equal weight per timestamp, camera pair and actor',
            px='stored bidirectional local registration shift magnitude in pixels. No per-direction values in score rows.',
            delta='D15K+ minus reference. Missing registrations never receive numeric shifts.',
            common='both compared methods pass among all 48 eligible units',
            paired='both compared methods and real pass, matching the visual report pairwise protocol',
            all_methods='real and every method pass, including A5K, all raw images and OmniRe',
            new='only D15K+ passes',lost='only the reference passes',
            available_px='mean on the successful side only',
            sum_delta_px='sum across shared units, divide by total shared count to obtain contribution to the overall mean change'),
         comparisons=comparisons,units=[dict(raw=x['raw'],pair=x['pair'],actor=x['actor'],points=x['points'],
             all_success=x['all_success'],px={k:x['px'][k] for k in ('real','D5K+','D10K+','D15K+')}) for x in units])
(HERE/'registration.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
