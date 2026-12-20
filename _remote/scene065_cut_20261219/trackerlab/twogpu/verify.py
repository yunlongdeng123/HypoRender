"""Post-hoc comparison for the two model families. Never touch shared score files."""
import hashlib
import json
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
T=D.parent
J=T.parent
def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,data):
    tmp=p.with_suffix('.new')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def verify_local():
    man=read(D/'receipt.json')
    assert man['ok'] and man['index']==sha(T/'inputs.json')
    assert all(sha(D/p)==key for p,key in man['files'].items())
    print('Verified',len(man['files']),sha(D/'receipt.json'))

def main(ticket):
    import numpy as np
    sys.path[:0]=[str(T),str(T/'stp3')]
    import benchmark
    from score import a17
    sc=benchmark.world.Scene()
    idx=read(T/'inputs.json')
    path=J/idx['case']/'rollout.json'
    assert sha(path)==idx['rollout']
    states=read(path)['states']
    preflight=read(T/'preflight.json')
    assert sha(T/'inputs.json')==preflight['code']['trackerlab/inputs.json']
    trials=['3_probe','6_probe','3_sequence','actual','nine','clean']
    runs={t:read(D/ticket/(t+'.json')) for t in trials}
    assert len({(a['boot'],a['device']) for a in runs.values()})==1
    assert all(a['ok'] and 0<a['peak_allocated_MiB']<=a['peak_reserved_MiB']<=7168 for a in runs.values())
    vad={}
    outputs={}
    cpu_check=read(T/'vad/cpu_check.json')
    vinputs=read(T/'vad/input_check.json')
    for arm in trials[3:]:
        p=T/'vad/out'/(arm+'.json')
        d=read(p)
        assert d['arm']==arm and d['complete'] and d['runtime']['device']=='cuda' and not d['has_native_ids']
        assert d['model']==cpu_check['model'] and d['model']['sha256']==preflight['weights']['vad']['sha256']
        assert d['input_sha256']==sha(T/'vad/input_check.json')
        outputs[arm]=d['steps']
        assert all(len(r['tracks'])==100 and all(x['id'] is None for x in r['tracks']) for r in d['steps'])
        assert max(r['reserved_MiB'] for r in d['steps'])<=7168
        record=benchmark.score('vad',d['steps'],arm,idx,sc,states,False)
        previous=0
        for a,b in zip(outputs['actual'],outputs[arm]):
            if a['bgr']!=b['bgr']:
                break
            assert a['plan']==b['plan'] and a['tracks']==b['tracks']
            previous+=1
        assert previous==dict(actual=20,nine=15,clean=12)[arm]
        obs=vinputs['steps'][arm]
        for ref,test in zip(vinputs['steps']['actual'],obs):
            assert ref['rig_can_sha256']==test['rig_can_sha256']
            assert (ref['image_sha256']==test['image_sha256'])==(ref['raw']<previous*5)
        vad[arm]=dict(source=str(p.relative_to(T)),sha256=sha(p),model=d['model']['sha256'],
                     identical_input_boxes_plan_prefix=previous,**record)
        print(arm,record['late']['hits'],record['frames'][15]['score'])
    write(D/'vad_gpu.json',vad)
    groups={}
    masks={}
    prefix=T/'stp3'
    for name in trials[:3]:
        p=prefix/f'cuda_original_actual_{name}.json'
        q=prefix/f'cpu_stream_actual_{name}.json'
        gpu=read(p)
        cpu=read(q)
        assert gpu['ok'] and gpu['strict'] and gpu['model_state_entries']==1117
        assert gpu['inputs']==cpu['inputs']==sha(T/'inputs.json')
        assert gpu['checkpoint']==preflight['weights']['stp3']['sha256']
        assert gpu['args']['device']=='cuda' and gpu['args']['batch']=='original'
        assert gpu['args']['arm']=='actual' and gpu['args']['cams']==int(name[0])
        assert all(sha(prefix/k)==v for k,v in gpu['code'].items())
        scores=read(p.with_name(p.stem+'_score.json'))
        components=read(p.with_name(p.stem+'_components.json'))
        assert scores['sha256']==components['sha256']==sha(p)
        expected=[45,60,75,95] if name.endswith('probe') else list(range(10,96,5))
        assert all([r['raw'] for r in trial['steps']]==expected for trial in [gpu,cpu,scores,components])
        comp=[]
        masks[name]={}
        for step,ref,s,c in zip(gpu['steps'],cpu['steps'],scores['steps'],components['steps']):
            r=step['raw']
            assert step['input']==ref['input']
            roi,_,_=a17(sc,idx['frames'][r//5],states[r])
            for rec in (step,ref):
                assert sha(prefix/rec['path'])==rec['sha256']
            with np.load(prefix/step['path']) as g, np.load(prefix/ref['path']) as f:
                m=g['vehicle']
                assert m.shape==(200,200) and np.isfinite(g['scores']).all()
                assert m.sum()==step['vehicle'] and m[roi].sum()==s['vehicle_hit']
                assert (m|g['pedestrian'])[roi].sum()==s['hit']
                assert sum(v['hit'] for v in c['components'])==s['vehicle_hit']
                masks[name][r]=m
                comp.append(dict(raw=r,output_sha256=step['sha256'],vehicle_total=int(m.sum()),
                    vehicle_forward=int(m[100:].sum()),vehicle_ahead=int(m[100:160,88:112].sum()),
                    vehicle_rear=int(m[:100].sum()),cpu_gpu_xor=int(np.sum(m^f['vehicle'])),
                    cpu_gpu_xor_a17=int(np.sum((m^f['vehicle'])[roi])),
                    cpu_gpu_max_prob_difference=round(float(np.max(np.abs(g['scores']-f['scores']))),6),
                    occupancy=s,components=c['components']))
        groups[name]=dict(source=str(p.relative_to(T)),sha256=sha(p),cpu_source_sha256=sha(q),
                          model=gpu['checkpoint'],steps=comp)
    pair=[]
    for a,b in zip(groups['3_probe']['steps'],groups['6_probe']['steps']):
        r=a['raw']
        assert a['output_sha256']==groups['3_sequence']['steps'][r//5-2]['output_sha256']
        roi,_,_=a17(sc,idx['frames'][r//5],states[r])
        xor=masks['3_probe'][r]^masks['6_probe'][r]
        pair.append(dict(raw=r,total=[a['vehicle_total'],b['vehicle_total']],
                    ahead=[a['vehicle_ahead'],b['vehicle_ahead']],rear=[a['vehicle_rear'],b['vehicle_rear']],
                    changed_total=int(xor.sum()),changed_ahead=int(xor[100:160,88:112].sum()),
                    changed_a17=int(xor[roi].sum())))
    write(D/'stp3_gpu.json',dict(groups=groups,pairs=pair))
    write(D/'runs.json',runs)
    print('3 vs 6',pair)
    for name,run in groups.items():
        print(name,'total xor',sum(r['cpu_gpu_xor'] for r in run['steps']),
              'a17 xor',sum(r['cpu_gpu_xor_a17'] for r in run['steps']))
    files=['limited.py','run.sh','verify.py','stp3_gpu.json','vad_gpu.json','runs.json','README.md']
    write(D/'receipt.json',dict(ok=True,index=sha(T/'inputs.json'),preflight=sha(T/'preflight.json'),
        stp3_windows=26,vad_steps=56,shared_benchmark_sha256=sha(T/'benchmark.py'),
        peak_reserved_MiB=max(a['peak_reserved_MiB'] for a in runs.values()),
        files={k:sha(D/k) for k in files}))
    verify_local()

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    if sys.argv[1:] == ['--local']:
        verify_local()
    else:
        main(sys.argv[1])
