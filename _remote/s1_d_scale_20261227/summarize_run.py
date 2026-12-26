"""Validate scale continuation evidence and cross-check the read-only event probe."""
from fixed import *
import numpy as np
from PIL import Image
rec=A/'records'
def reduce(p):
    q=read(p);out={k:q[k] for k in ('step','stage','static','max_opacity','active_sh')}
    for n,idx,letter in [('right',True,'3'),('late',False,'3'),('front',True,'1')]:
        h=[v for k,v in q['views'].items() if k[-1]==letter and (int(k[:3])<100)==idx]
        assert len(h)==(4 if idx else 5)
        for kind in ['road','ordinary']:
            v={key:sum(x[kind][key] for x in h) for key in h[0][kind]}
            v['mean_alpha']=v.pop('sum_alpha')/v['n']
            out[n+('_control' if kind=='ordinary' else '')]=v
    return out
def pictures():
    v=read(rec/'visual.json')
    figs=G/'figures'
    road=read(rec/'geometry.json')
    for f,h in road['figures'].items():assert sha(figs/f)==h
    ref=A.parent/'s1_a3_visibility_20261225/records/pre.json'
    src=read(ref)
    for i in (69,94):
        for k,cam in ((1,'CAM_FRONT'),(3,'CAM_FRONT_RIGHT')):
            key=f'{i:03}_{k}'
            p=W/'s1_a3_visibility_20261225/pre'/(key+'.npz')
            assert sha(p)==src['views'][key]['sha']
            with np.load(p) as f:gt=f['gt']
            imgs=[]
            for n in ['A','D','10k','15k']:
                j={'A':W/'s1_road_fov_20261225/road','D':D}.get(n,G/n)
                app=W/BASE.name/'appearance/A' if n=='A' else j/'appearance'
                name=f'{i:03}_{cam}.png'
                raw=np.asarray(Image.open(j/'job/holdout/pred'/name))
                col=np.asarray(Image.open(app/'pred'/name))
                assert raw.shape==col.shape==gt.shape==(320,480,3)
                imgs.append(np.hstack([gt,raw,col]))
            Image.fromarray(np.vstack(imgs)).save(figs/f'camera{key}.png')
    files=[]
    # Disocclusion plates have their own manifest in records/layers.json.
    expected=set(road['figures'])|{f'camera{i:03}_{k}.png' for i in (69,94) for k in (1,3)}
    for p in sorted(figs/name for name in expected):
        with Image.open(p) as im:
            assert im.size==(1440,1280) and im.mode=='RGB'
            im.verify()
        files.append(dict(file=p.name,sha256=sha(p),bytes=p.stat().st_size))
    assert len(files)==9
    save(rec/'figures.json',files)
def run():
    finish=read(rec/'archive.json')
    assert finish['boot']==boot() and not Path('/dev/nvidia0').exists()
    r=read(rec/'road.json')
    chain=PIN;stages={};logs=[]
    for n,label,step in [('10k','D10K',10000),('15k','D15K',15000)]:
        folder=G/n/'job';t=folder/'formal_SH';q=read(folder/'complete.json')
        assert q['parent_sha256']==chain and q['proof']==sha(t/'finished.json') and q['log']==sha(t/'steps.jsonl')
        chain=q['sha256']
        assert q['training_updates']==step and r['audit'][n]['checkpoint']==chain
        assert read(rec/'visual.json')['appearance'][label]['checkpoint']==chain==finish['archives'][n]['checkpoint']['sha256']
        assert read(t/'transform.json')['float32_equal']
        rows=[json.loads(x) for x in (t/'steps.jsonl').read_text().splitlines()]
        assert all(a['step']==j+step-4999 for j,a in enumerate(rows))
        q['blocks']=[]
        for start in range(0,5000,500):
            sub=rows[start:start+500]
            st=[v['stats'] for v in sub if v['stats'].get('surface_target',0)]
            q['blocks'].append(dict(until=sub[-1]['step'],active=len(st),points=sub[-1]['static_points'],loss=float(np.mean([a['loss'] for a in sub])),mean_s=float(np.mean([a['iteration_cuda_event_seconds'] for a in sub])),near=float(np.mean([a['surface_mass'] for a in st])),free=float(np.mean([a['surface_free_mass'] for a in st]))))
        stages[n]=q
        items=[reduce(p) for p in (t/'reset').glob('*.json')]
        for u in items:
            if u['stage'] in ('restore','end') and u['step'] in [5000,10000,15000]:
                key={5000:'D',10000:'10k',15000:'15k'}[u['step']]
                for name,x in r['groups'].items():
                    a=x['by_method'][key]
                    assert all(u[name][j]==a[j] for j in ['accurate','covered']), (key,name,u[name]['accurate'],a['accurate'])
        logs.extend(items)
    logs.sort(key=lambda v:(v['step'],['before','after','end','restore'].index(v['stage'])))
    events={}
    for s in (6000,9000,12000):
        rows=[v for v in logs if s<=v['step']<s+1000]
        assert [v['step']-s for v in rows]==[0,0,1,10,50,100,250,500,999]
        assert rows[0]['stage']=='before' and rows[1]['stage']=='after'
        assert rows[0]['static']==rows[1]['static'] and rows[1]['max_opacity']<.01001
        events[s]=rows
    s=read(G/'engineering/passed.json')
    q=dict(preflight=sha(rec/'preflight.json'),stages=stages,smoke=s,reset=events,observations=logs,source=sha(__file__),
           data='Training milestones and paired diagnostic probes only. No time-scale interpolation between probes.',
           resolution=sha(A/'resolution/full_support.json'),labels=r['labels'])
    save(rec/'run.json',q)
    pictures()
    print('PASS',sum(v['updates'] for v in stages.values()),s['updates'],len(logs),list(events))
if __name__=='__main__':run()

