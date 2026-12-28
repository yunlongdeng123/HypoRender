"""Build an offline native-vehicle comparison from the verified lightweight records."""
from pathlib import Path
import json,re
root=Path(__file__).resolve().parent
def load(name):
    return json.loads((root/(name+'.json')).read_bytes())
def pair(x,k=2):
    return ' → '.join(f'{v:,.{k}f}' for v in x)
def failures(v,i):
    if v['px'][i] is not None:return '—'
    bad=v['failure'][i]
    reasons=sorted(set(bad['f']+bad['r']))
    return ' / '.join(copy['reject'].get(e,e) for e in reasons) or '未通过'
copy=load('text')
data={'tiles':copy['tiles'],'budget':[],'drift':[]}
for step,tag in [(5,'K05'),(10,'K10')]:
    q=load('quality_lr' if step==5 else 'quality_lr_K10')
    g=load('stage_geometry_'+tag)
    m=load('overlap_'+tag)
    assert g['status']=='PASS' and g['checkpoints']==[q['checkpoints'][t] for t in q['order'][:2]]
    assert m['order']==q['order'][:2] and len(q['rows'])==377
    pics={e['key']:e['file'] for e in m['examples']}
    examples={}
    for e in q['examples']:
        k=e['key']
        v=next(r for r in q['rows'] if r['key']==k)
        r=dict(q=v,file=e['file'],isolated=pics[k])
        if k in m['anchors'][tag]:
            a,b=[m['anchors'][a][k] for a in m['order']]
            assert a['centers']==b['centers']
            r['mark']=a['centers']
            def out(win,field,f=2):return pair([v[win][field] for v in [a,b]],f)
            r['anchor']=f"原暗斑位置的单车 α 为 {out('blob','alpha',3)}，实拍对照 RGB 误差 {out('blob','mae',1)}。同图车身 α 为 {out('body','alpha',3)}。"
        examples[k]=r
    a=q['paired']['all']['crop_lpips']
    lo,hi=a['p95_interval']
    interval=f"逐观测 LPIPS 差值为 {a['mean']:+.4f}，按每 10 个原始时刻分块配对重采样 5,000 次，95% 区间 [{lo:+.4f}, {hi:+.4f}]。车辆等权先按车取均值，改善数按车辆统计。边缘与外圈误差取值为 0–255。"
    fail=[]
    for v in g['rows']:
        if v.get('px') is None:continue
        fmt=lambda x:f'{x:.2f}' if x is not None else '未通过'
        name=f"raw{v['raw']:03} · "+{'LF':'左前','FR':'右前'}[v['pair']]+' · '+v['actor']
        fail.append([name,fmt(v['real_px']),*[fmt(x) for x in v['px']],failures(v,0),failures(v,1)])
    assert len(fail)==48
    whole=load('whole_'+tag)
    assert whole['checkpoints']==g['checkpoints']
    units={v['name']:v['px'] for v in g['rows'] if 'px' in v}
    if step==5:data['matrix']=units
    else:
        assert units.keys()==data['matrix'].keys()
        data['matrix']={k:data['matrix'][k]+v for k,v in units.items()}
    road=load('rescue_road_'+tag)
    trace=load(f'scale_trace_{step*1000}')
    assert road['checkpoints']==g['checkpoints']
    assert all(trace[k]['checkpoint']==h for k,h in zip(g['order'],g['checkpoints']))
    r=road['groups']['all']
    assert r['good']==g['road']['deleted']['good'] and r['covered']==g['road']['deleted']['covered']
    def rd(title,v):
        return [title,v['n'],v['common'] if 'common' in v else v['joint'],v['covered'],v['good'],v.get('good_net_coverage'),v.get('good_net_joint_depth')]
    roads=[rd('原本可见',g['road']['visible']),rd('原本可见 · 删车后',g['road']['delete']),rd('原车遮挡 · 全部',r),rd('其中 · 正前',road['groups']['front']),rd('其中 · 前段右前',road['groups']['right']),rd('其中 · 后段右前',road['groups']['late'])]
    scale=[]
    for actor in ('a17','a3','a7'):
        x=[trace[t]['actors'][actor] for t in g['order']]
        scale.append([actor,[a['all']['initial_cm'] for a in x],[100*a['wide_mass'] for a in x],[a['all']['actual_cm'] for a in x],[100*a['high']['mass'] for a in x]])
    keys=['all','without_a19','LF','FR','a17','a3','a7','a9']
    beams=load('beam_audit')[tag]
    data[step]=dict(beams=dict(beams['rows']['079_FR_a3'],rest=beams['rest']),triad=load('triad_'+tag),recover=road['recovery']['groups']['all'],examples=examples,whole=whole['summary'],road=roads,roadText=copy[tag+'_road'],scaleText=copy[tag+'_scale'],scale=scale,
        roadFiles=[Path(f['path']).name for f in sorted(road['figures'],key=lambda x:-x['raw'])],q={k:x for k,x in q['summary'].items() if re.fullmatch(r'a\d+|actor_mean|all|without_a19',k)},
        geo=[[k,g['groups'][k]] for k in keys if g['groups'].get(k,{}).get('eligible')],
        interval=interval,reading=copy[tag],fail=fail)
for actor in ['a17','a3','all']:
    for step in [600,2000,5000]:
        v=load(f'drift_{step}')['paired']['actors'][actor]
        data['drift'].append([actor if actor!='all' else '全部',step,v])
u=load('usage_10000')
for actor in ['a17','a3','a7','a9','a11','a19']:
    if actor not in u['Z10']['visible']['actors']:continue
    x=[u[name] for name in ('L10','K10')]
    data['budget'].append([actor,*[[r['end10k']['actors'][actor][k] for r in x] for k in ['n','above5']],
        *[[r['visible']['actors'][actor][k] for r in x] for k in ['ever_nonzero','cover90','mean_terms','weighted_cm']]])
pressure=load('pressure_2000')
init=load('records/K05')['scale']['actors']
data['init']=[]
for label in ('a17','a3','a7','a9','a18','a11','a19'):
    v=init[label]
    q=[pressure[s]['actors'][label] for s in ('L05','K05')]
    data['init'].append([label,v['n'],*[ [v[k][i] for k in ('merged_cm','local_cm')] for i in (1,2)],v['shrunk2'],[x['trim'] for x in q],[x['final'] for x in q]])
data['capacity']=[]
for key in ('L05','K05'):
    events={e['step']:e['post']-672078 for e in pressure[key]['events']}
    data['capacity'].append([[n,events.get(n,325874)] for n in (600,700,800,900)])
data['tail']=copy['tail']
page=(root/'page.html').read_text(encoding='utf-8')
for key in ['LEAD','MECHANISM','NEXT','PRESSURE','A18']:page=page.replace('%%'+key+'%%',copy[key])
page=page.replace('%%DATA%%',json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False)).replace('%%JS%%',(root/'view.js').read_text(encoding='utf-8'))
assert '%%' not in page
(root/'index.html').write_bytes(page.encode())
