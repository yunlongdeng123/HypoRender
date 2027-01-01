"""Collect aggregate receipts only, never the projected clouds or geometry."""
from pathlib import Path
import json,hashlib,sys,os,math,shutil
H=Path(__file__).resolve().parent
Y=Path(os.environ['Y'])
V=H.parent/'s1_visibility_20270101'
sys.path.insert(0,str(V))
import gates,numpy as np
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def pair(rows,a,b,k):
    values=[dict(actor=r['actor'],baseline={k:r['arms'][a]['metrics'][k]},candidate={k:r['arms'][b]['metrics'][k]}) for r in rows]
    return gates._summary(values,k)
def group(frames,zone,arm):
    d=[r['stats'][arm][zone] for r in frames]
    s={k:math.fsum(r[k] for r in d) for k in d[0]}
    return dict(n=int(s['n']),weight=s['weight']/s['n'] if s['n'] else None,majority=int(s['majority']),
        rgb_n=int(s['rgb_n']),mae=s['mae_sum']/s['rgb_n'] if s['rgb_n'] else None,undercovered=int(s['undercovered']))
def main():
    assert __debug__ and min(shutil.disk_usage(q).free for q in [H,Y,'/'])>10**10
    docs={k:read(Y/k/'done.json') for k in ['pilot','test_complete','replay','sensitivity']}
    full=docs['test_complete']
    assert all(sha(H/k)==v for k,v in full['code'].items())
    assert full['rows']==docs['replay']['rows'] and full['code']==docs['replay']['code']
    rows=full['rows'];prev=read(V/'evidence.json')
    assert len(rows)==14 and sum(len(r['check']) for r in rows)==90
    arm_names=['initial','fixed','move','copy','random','directed','remove','remove_all_conflict']
    mean={};inst={}
    for r in rows:
        name=r['actor']
        assert len(r['fit'])==24 and not r['included']
        assert min(abs(i-j) for i,_ in r['fit'] for j,_ in r['check'])>2
        assert r['check']==prev['actors'][name]['views']
        for a in arm_names[1:6]:
            v=r['arms'][a];p=Y/'test_complete'/name/(a+'.npz')
            assert v['hash']==sha(p)
            assert v['points']==r['seed']+(r['selected'] if a in ['copy','random','directed'] else 0)
        inst[name]=dict(selected=r['selected'],eligible=r['eligible'],seeds=r['seed'],drift=r['max_initial_drift'],
            selection=r['selection'],scores={k:v['metrics'] for k,v in r['arms'].items()},
            post={k:v['post']['metrics'] for k,v in r['arms'].items() if v.get('post')},
            anchors={k:v['examples'] for k,v in r['arms'].items() if v.get('examples')})
    for arm in arm_names:
        mean[arm]={}
        for k in rows[0]['arms'][arm]['metrics']:
            values=[r['arms'][arm]['metrics'][k] for r in rows if r['arms'][arm]['metrics'][k] is not None]
            mean[arm][k]=math.fsum(values)/len(values) if values else None
    comparisons={}
    for a,b in [('fixed','move'),('move','directed'),('copy','directed'),('random','directed')]:
        comparisons[a+'_'+b]={k:pair(rows,a,b,k) for k in gates.METRICS}
        print(a,b,[(k,round(d['delta'],7),d['ci95'],d['improved']) for k,d in comparisons[a+'_'+b].items() if k in ['exterior','ray']])
    screens={}
    for a,b in [('fixed','move'),('random','directed')]:
        def subset(r,name):return {k:r['arms'][name]['metrics'][k] for k in gates.METRICS}
        screen=gates.assess([dict(actor=r['actor'],baseline=subset(r,a),candidate=subset(r,b)) for r in rows])
        assert screen.pop('metrics')==comparisons[a+'_'+b]
        screens[a+'_'+b]=screen
    frozen=read(Y/'frozen.json');optic=read(Y/'optics.json')
    assert frozen['checkpoint']==optic['checkpoint']==prev['cpu']['frozen']
    assert frozen['updates']==optic['updates']==0
    assert sha(H/'frozen.py')==frozen['provenance']['frozen.py']
    assert sha(H/'frozen.cpp')==frozen['provenance']['frozen.cpp']
    assert all(sha(H/k)==v for k,v in optic['source'].items() if k!='edge.cpp')
    out={}
    for key,q in optic['results'].items():
        frames=q['frames'];raw=172 if key=='a1' else 58
        assert len(frames)==7 and len(q['views'])==24
        anchor=[r for r in frames if r['i']==raw]
        assert len(anchor)==1 and anchor[0]['stats']['image']==sha(Y/(key+'.png'))
        assert all(r['stats']['native_mae']<2 for r in frames)
        for scope,ff in [('window',frames),('anchor',anchor)]:
            g=out.setdefault(key,{})
            g[scope]={zone:{arm:group(ff,zone,arm) for arm in ['baseline','transfer','local']} for zone in ['gray','near','body','core','rim']}
            for zone,dd in g[scope].items():
                assert len({r['rgb_n'] for r in dd.values()})==len({r['n'] for r in dd.values()})==1
            print(key,scope,g[scope]['gray'])
        a=anchor[0]
        x,y,w,h=a['rect']
        assert (w,h)==(256,176)
        file=f"{key}_{raw:03}_{a['k']}.npz"
        path=Y/'coordinates'/file
        assert sha(path)==next(z['sha'] for z in read(Y/'coordinates/manifest.json')['rows'] if z['file']==file)
        with np.load(path) as r:
            xx,yy=r['xn']-x,r['yn']-y
            assert len(xx)==g['anchor']['gray']['baseline']['n']
            g['bbox']=[int(v) for v in (xx.min(),yy.min(),xx.max()+1,yy.max()+1)]
        print(key,g['bbox'])
        old=next(r for r in frozen['rows'] if r['name']==key)['anchor']['gray']
        assert old['count']==g['anchor']['gray']['baseline']['n'] and abs(old['before']/old['count']-g['anchor']['gray']['baseline']['weight'])<.001
    h=docs['sensitivity']['rows']
    sensitivity={v['actor']:{k:d['examples'] for k,d in v['arms'].items() if d.get('examples')} for v in h}
    rec=dict(screens=screens,actors=inst,means=mean,pairs=comparisons,frozen=frozen,optics=optic,summary=out,sensitivity=sensitivity,
        code=dict(full['code'],**{'bundle.py':sha(H/'bundle.py')}),source=full['source'],gradient_error=full['gradient_error'],
        receipts={k:sha(Y/k/'done.json') for k in docs},seconds={k:v['seconds'] for k,v in docs.items()},exact_replay=True)
    (H/'evidence.json').write_bytes((json.dumps(rec,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
if __name__=='__main__':main()
