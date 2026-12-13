"""Same-frame canonical Qwen refinement and support-aware temporal checks."""
from smoke import (A,P,JOB,e,t,q,v,SOURCE,JOBS,Image,np,save,verify,PILOT,PROBE,THRESHOLDS as G)
from pathlib import Path
from functools import lru_cache
import itertools, json
HOLD=(172,173,174,175)
TARGET=tuple(sorted(PROBE+PILOT+HOLD))
def strict(r):
    return ('features' in r and not r.get('rejected') and r['fit']<G['fit_px'] and r['features']['bright']<G['bright']
            and r['features']['gap']<G['gap'] and r['features']['tires']>G['tires'])

@lru_cache(None)
def scene():
    return e.composer()[1]

def folder(r):
    return A/r['path']

def source(i):
    t.audit(i)
    src=t.export(i)
    orig=q.read(src/'provenance.json')
    assert q.sha(src/'delete_a9.png')==orig['output_sha256']['delete_a9.png']
    assert q.sha(SOURCE/f'groups/C/02_background/raw{i:03}.png')==orig['prediction_sha256']['static']
    kind='fallback' if e.ROWS[i]['native_fallback'] else 'reuse'
    row=dict(raw=i,kind=kind,path=str(src),sha256=orig['output_sha256']['delete_a9.png'],
            actor_sha256=orig['output_sha256']['a20.png'],baseline_exact=True,outside_union=0)
    if i>=57:
        row.update(features=t.features(v.rgba(src/'a20.png'),e.NATIVE[i]),fit=e.ROWS[i]['fit'])
    return row

def invariant(i):
    prov=q.read(t.export(i)/'provenance.json')
    b=JOBS[i]['new_source_binding']
    assert prov['checkpoint_sha256']==b['checkpoint_sha256']==q.EXPECTED
    assert b['native_layers_sha256']==prov['source_layers_sha256']==q.sha(t.Q/f'layers/{i:03}/layers_float32.npz')
    assert not prov['raw119_anchor_bypass'] and not prov['old_generated_RGB_reused']
    assert q.sha(SOURCE/JOBS[i]['primary'])==b['primary_sha256']
    assert q.sha(SOURCE/t.MANIFEST['references']['a20'])==b['fixed_reference_sha256']
    return dict(checkpoint_sha256=q.EXPECTED,static_sha256=prov['prediction_sha256']['static'],
       source_layers_sha256=b['native_layers_sha256'],original_input_sha256=b['primary_sha256'],
       reference_sha256=b['fixed_reference_sha256'],original_provenance_sha256=q.sha(t.export(i)/'provenance.json'),
       old_generated_RGB_reused=False,raw119_anchor_bypass=False)

def compose(row,aligned,label):
    raw=row['raw']
    actor,report=v.keep_source_upper(e.NATIVE[raw],aligned)
    assert report['max_rgba_error_protected_upper']==report['max_rgba_error_generated_lower']==0
    row.update(upper_error=0,lower_error=0)
    e.ROOTS[label]=A/'choices'/label
    row.update(e.recompose(scene(),raw,actor,label))
    path=e.ROOTS[label]/f'{raw:03}'
    row.update(path=str(path.relative_to(A)),actor_sha256=q.sha(path/'a20.png'),sha256=row['composite_sha256'])
    row['strict']=strict(row)
    assert row['changed']>0
    return row

def score(folder,j,kind,label):
    i=j['raw']
    t.audit(i)
    record=verify(folder,j)
    entry=q.read((folder/j['output']).with_suffix('.json'))
    assert entry['status']=='prediction_complete' and entry['num_steps']==40
    for k in ('raw','primary','prompt','output','new_source_binding','diagnostic_transform'):
        assert entry['job'].get(k)==j[k],(k,i)
    tr=j['diagnostic_transform']
    base=JOBS[i]['new_source_binding']
    assert all(base[k]==j['new_source_binding'][k] for k in base if k!='primary_sha256')
    assert np.array_equal(v.rgba(SOURCE/j['primary']),e.NATIVE[i])
    ref=v.rgba(folder/j['primary'])
    recrop=Image.fromarray(e.NATIVE[i]).resize((480,320),Image.Resampling.LANCZOS,box=tuple(tr['box']))
    assert np.array_equal(np.array(recrop),ref)
    item=dict(**record,kind=kind,transform=tr,call=str(folder/j['output']),proof_sha256=q.sha((folder/j['output']).with_suffix('.json')))
    try:
        cutout,_=v.cutout(v.rgba(folder/j['output']))
        gain,offset,fit=v.fit(ref,cutout,keep_native_upper=True)
        scale=tr['scale']
        aligned=v.warp(cutout,gain/scale,(offset-np.array(tr['shift']))/scale)
    except ValueError as err:
        return dict(item,rejected=str(err),strict=False)
    item.update(fit=fit['fit_after_px']/scale,rejected_roof=fit.get('generated_roof_rejected',False))
    return compose(item,aligned,label)

def evaluate(folder,kind='canonical',ids=None):
    m=q.read(folder/'manifest.json')
    assert m['checkpoint_sha256']==q.EXPECTED and m['seed']==42 and m['num_inference_steps']==40
    label=kind+'_'+folder.name
    results={}
    for j in m['jobs']:
        i=j['raw']
        if ids is not None and i not in ids:
            continue
        if not (folder/j['output']).with_suffix('.json').exists():
            continue
        dest=A/'scores'/label/f'{i:03}.json'
        if dest.is_file():
            row=q.read(dest)
            assert q.sha(folder/j['output'])==row['output_sha256'] and q.sha((folder/j['output']).with_suffix('.json'))==row['proof_sha256']
            if 'path' in row:
                assert q.sha(A/row['path']/'a20.png')==row['actor_sha256']
                assert q.sha(A/row['path']/'delete_a9.png')==row['sha256']
        else:
            row=score(folder,j,kind,label)
            save(dest,row)
            print('SCORE',label,i,row['strict'],row.get('rejected',''),flush=True)
        results[i]=row
    return results

def read_rgb(row):
    return e.load(folder(row)/'delete_a9.png','RGB')

def describe(seq):
    if not seq:
        return None
    return dict(mean=float(np.mean(seq)),p95=float(np.percentile(seq,95)),peak=float(np.max(seq)),n=len(seq))

def measure(rows):
    last={}
    pairs=[]
    for i,r in sorted(rows.items()):
        if i<56 or 'path' not in r:
            continue
        im=read_rgb(r)
        patch=im[183:205,220:262]
        data=dict(patch=patch,box=e.fixed(im))
        if i>=57:
            data.update(body=e.body_crop(im,i),alpha=e.body_crop(t.premultiplied(v.rgba(folder(r)/'a20.png')),i)[20:40,:,3]>.5)
        if last and i==last['raw']+1:
            pair=dict(raw=i,patch=e.mae(patch,last['patch']),fixed=e.mae(data['box'],last['box']))
            if 'body' in last:
                aa,bb=last['alpha'],data['alpha']
                pair.update(aligned=e.mae(data['body'],last['body']),iou=float(np.sum(aa&bb)/max(1,np.sum(aa|bb))),
                    control=e.ROWS[i]['donor'] and e.ROWS[i-1]['donor'])
            pairs.append(pair)
        last=dict(data,raw=i)
    return pairs

def stats(pairs):
    target=[r for r in pairs if 101<=r['raw']<=103]
    allpairs=[r for r in pairs if 'aligned' in r]
    return dict(boundary=next((r['patch'] for r in pairs if r['raw']==57),None),
        body=describe([r['aligned'] for r in allpairs]),control=describe([r['aligned'] for r in allpairs if r['control']]),
        fixed=describe([r['fixed'] for r in allpairs]),target=describe([r['aligned'] for r in target]),
        target_iou=float(np.mean([r['iou'] for r in target])) if target else None,
        stress={str(i):next((r['aligned'] for r in allpairs if r['raw']==i),None) for i in (99,103,104,173)})

def judge(rows,ids,full=False):
    assert sorted(rows)==sorted(ids)
    pre={i:source(i) for i in sorted(set(ids)|{56}) if i>=56}
    post={**rows,56:pre[56]}
    before,after=measure(pre),measure(post)
    b,a=stats(before),stats(after)
    bad=[i for i,r in rows.items() if i>=57 and not strict(r)]
    errors=[]
    if bad:
        errors.append('frame')
    if len(before)!=len(after):
        errors.append('missing')
    if not a['body'] or a['body']['p95']>G['p95_aligned'] or a['body']['peak']>G['max_aligned']:
        errors.append('temporal')
    if a['boundary'] is None or a['boundary']>G['boundary_56_57']:
        errors.append('boundary')
    if not a['target'] or a['target']['n']!=3 or a['target']['mean']>G['max_target_mean'] or a['target_iou']<G['min_target_iou']:
        errors.append('target')
    if (full and (not a['control'] or a['control']['n']!=26)) or (a['control'] and a['control']['mean']>b['control']['mean']+G['stable_control_allowance']):
        errors.append('stable_control')
    if full and (len(after)!=142 or len(set(r.get('sha256') for r in rows.values()))!=len(rows)):
        errors.append('coverage')
    return dict(passed=not errors,errors=errors,bad=sorted(bad),before=b,after=a,before_pairs=before,after_pairs=after,
                kinds={kind:sum(r['kind']==kind for r in rows.values()) for kind in sorted(set(r['kind'] for r in rows.values()))})

def select(rows):
    for i,r in sorted(rows.items()):
        assert i<57 or strict(r)
        dst=A/'selected'/f'{i:03}'
        info=dict(r,**invariant(i),risk_before=bool(e.ROWS[i]['risk']) if i>=57 else None,
                    risk_after=bool(e.risk(r['features'])) if i>=57 else None)
        for f,k in [('delete_a9.png','sha256'),('a20.png','actor_sha256')]:
            src=folder(r)/f
            assert q.sha(src)==r[k]
            q.link(src,dst/f)
        if (dst/'provenance.json').exists():
            assert q.read(dst/'provenance.json')==info
        else:
            save(dst/'provenance.json',info)
    print('SELECTED',len(rows),flush=True)

if __name__=='__main__':
    pilot=evaluate(P/'canonical_inputs')
    assert sorted(pilot)==sorted(PILOT)
    for entry in q.read(P/'canonical.json')['outputs']:
        assert entry['composite_sha256']==pilot[entry['raw']]['sha256']
    for i in range(199):
        invariant(i)
    report=judge(pilot,PILOT)
    print(report['errors'],report['after'],flush=True)
    save(A/'pilot_audit.json',report)
