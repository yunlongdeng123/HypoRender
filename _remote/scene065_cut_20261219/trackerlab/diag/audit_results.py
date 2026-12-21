"""Only small numerical evidence leaves the server. Build the interactive report's source."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
T=D.parent
J=T.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def summarize():
    files={}
    def load(p):
        files[p.relative_to(J).as_posix()]=sha(p)
        return read(p)
    archived=load(T/'scores_gpu.json')
    idx=load(T/'inputs.json')
    pixels=load(D/'pixels.json')
    preflight=load(D/'precheck.json')
    assert preflight['index']==pixels['index']==archived['index']==sha(T/'inputs.json')
    for k,digest in {**preflight['code'],**preflight['receipts']}.items():assert sha(D/k)==digest
    enc=load(D/'encoder.json')
    shifts=load(D/'shift.json')
    ranges=load(D/'range_probe.json')
    refs=load(D/'real.json')
    parser=load(D/'real_parser.json')
    assert refs['camera_pairs']==162 and sum(len(r)*2 for r in parser['image_sha256'].values())==48
    observations=load(D/'inspection.json')
    for item in observations.values():
        assert item['sha256']==sha(J/item['path'])
    variants={r['name']:r for r in pixels['rows'] if r['raw']==75}
    assert variants['copy']['variant']['bgr']==variants['actual']['variant']['bgr']
    assert [r['raw'] for r in idx['frames']]==list(range(0,96,5))
    records={}
    total=0
    for name in ('sd','vad'):
        cold=load(D/('cold_'+name+'.json'))
        hist=load(D/('history_'+name+'.json'))
        held=load(D/('heldout_'+name+'.json'))
        assert cold['weight']==hist['weights']==held['weights']
        for src in (cold['code'],hist['files'],held['files']):
            assert all(sha(D/k)==v for k,v in src.items())
        assert cold['stimuli']==hist['source']==sha(D/'pixels.json') and held['inputs']==sha(D/'real.json')
        assert len(held['rows'])==8 and [x['raw'] for x in hist['trace'][:3]]==[60,65,70]
        assert [x['raw'] for x in held['rows']]==[44,44,54,54,84,84,114,114]
        assert [x['arm'] for x in held['rows']]==['real','native']*4
        for a,b in zip(held['rows'][::2],held['rows'][1::2]):
            assert a['bgr']!=b['bgr'] and a['raw']==b['raw']
            for alias in a['matches']:
                region=next(q for q in refs['steps'] if q['raw']==a['raw'])[alias]
                assert any(region['box_rays'][k]>0 and v['px']>=100 for k,v in region['mask'].items())
        for r in hist['trace'][:3]:assert r['bgr']==idx['frames'][r['raw']//5]['variants']['actual']['bgr']
        for r in cold['rows']+hist['trace'][3:]:
            source=variants.get(r['name'],variants['actual'])
            assert r['raw']==75 and r['bgr']==source['variant']['bgr']
            if name=='vad' and 'temporal' in r:
                assert r['temporal']['layers']==6
                assert r['temporal']['history']==(not r['name'].startswith('without_bev'))
                assert r['temporal']['split']==r['name'].endswith('split')
        assert hist['trace'][3]['a17']==hist['trace'][-1]['a17']
        assert hist['restore']['max_plan_m']==0
        total+=len(cold['rows'])+len(hist['trace'])+len(held['rows'])
        records[name]=dict(cold={x['name']:x for x in cold['rows']},
            short={x['name']:x['a17'] for x in hist['trace'][3:]},restore=hist['restore'],held=held['rows'])
    assert total==43
    assert all(a['bgr']==b['bgr'] for a,b in zip(records['sd']['held'],records['vad']['held']))
    for model in ['uniad','vad']:
        assert enc['inputs']==pixels['index']
        assert all(r['any_front_camera_cells']==r['cells'] and sum(r['visible_cells_per_camera'][1:])==0 for r in enc[model]['frames'])
    prior=archived['uniad_archived']
    arms={k:v['actual']['frames'] for k,v in [('uniad',prior),('vad',archived['new']['vad']),('sd',archived['new']['sparsedrive'])]}
    summary=dict(fork=load(T/'gpu20/fork.json')['stats'],hashes=files,new_cpu_forwards=total,new_gpu_forwards=0,
        cpu=records,prior=arms,prior_nine=dict(uniad=prior['nine075'],vad=archived['new']['vad']['nine']['frames'][15],
            sd=archived['new']['sparsedrive']['nine']['frames'][15]),
        layers={k:enc[k]['frames'] for k in ('uniad','vad')},
        shift={k:shifts[k]['rows'] for k in ('uniad','vad')},
        pixels={k:{x:v[x] for x in ['mae','rms','p99']} for k,v in variants.items()},
        range_projections=[[r['raw'],r['name'],r['gap_m'],r['projection']['front']['fraction']] for r in ranges['rows']],
        counts=preflight['counts'],planned=preflight['synthetic_routes'])
    return summary
if __name__=='__main__':
    assert __debug__
    out=summarize()
    p=D/'evidence.json'
    payload=(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n').encode()
    if p.exists():assert payload==p.read_bytes()
    else:p.write_bytes(payload)
    print(out['new_cpu_forwards'],sha(p))
