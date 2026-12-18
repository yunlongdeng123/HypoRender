"""Freeze the actual source tree and the split before any real forward."""
import hashlib,json,os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'S1_front3_vehicle_box_only_20261210'
RUNTIME=ROOT/'runtime'
PIN='1fc45a3740df8af7f91ce537af4865ba6033dde231caf64533c32b2054d61ce6'
OLD='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as stream:
        for b in iter(lambda:stream.read(2**20),b''):h.update(b)
    return h.hexdigest()

def spec():
    if sha(BASE/'checks/front3_contract.json')!=PIN:raise ValueError('S1 lineage')
    if json.loads((BASE/'extension40/selected.json').read_bytes())['sha256']!=OLD:raise ValueError('baseline')
    return dict(scene='065',track='hwjbzpqVKF5st6Cw21qCyg',render_tag=1031,init='raw_train_only',
        inherited_updates=0,seed=0,frames=199,fit_times=160,holdout='raw % 5 == 4',calibrated_views=597,
        passage=['R:0-2000','SH domain:2001-5000','stop'],smoke_seconds=600,old_compare_only=OLD,
        probes=[38,51,58,77],sequence=[48,64],heldout_probe=39,review_a27=[182,184,189,192],
        weights=dict(rgb=.08,owner=.025,spill=.004,regularizer=.003,temporal=.002),
        loss_schedule='G1 vehicle losses and independent sparse pedestrian objective',
        checkpoint='s1.person31.v1',autostart=False,qwen=False,recam=False,
        train_sha=sha(ROOT/'observations/train.npz'),poses_sha=sha(ROOT/'observations/poses.npz'),
        edge_train=sha(ROOT/'occlusion/extra_train.npz'),edge_review=[136,138,140,176],edge_val=139,
        code={str(p.relative_to(ROOT)):sha(p) for folder in ['core','initial','evaluation','observations']
              for p in sorted((ROOT/folder).glob('*.py'))})

def files():
    items=[RUNTIME/name for name in ['config_C.json','protocol.json','evidence/actor_roster.json',
                                     'evidence/shadow_evidence.json','inputs/transform_matrix.txt']]
    for folder in ('code','base_code','engine'):items.extend((RUNTIME/folder).rglob('*.py'))
    for folder in ('core','initial','observations','evaluation'):items.extend((ROOT/folder).glob('*.py'))
    items.extend((RUNTIME/'inputs').glob('*.ply'))
    items.extend(ROOT/'occlusion'/name for name in ('audit.py','extra_train.npz','extra_val.npz'))
    items.extend(ROOT/name for name in ['assemble.py','launch.py','cpu_check.py','initial/gate.json','initial/road_replay.json',
                  'observations/train.npz','observations/poses.npz','observations/val.npz',
                  'observations/metrics.json','observations/audit.json'])
    return {str(f.relative_to(ROOT)):sha(f) for f in sorted(items)}

def seal():
    index=files()
    key=hashlib.sha256(json.dumps(index,sort_keys=True).encode()).hexdigest()
    (RUNTIME/'manifest.json').write_text(json.dumps(dict(binding=key,files=index),indent=2))
    return dict(binding=key,files=len(index),contract=spec())

def verify():
    record=json.loads((RUNTIME/'manifest.json').read_bytes())
    actual=files()
    if record['files']!=actual or record['binding']!=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest():
        raise RuntimeError('runtime or input changed, rebuild before smoke')
    if json.loads((RUNTIME/'protocol.json').read_bytes())['pedestrian']!=spec():raise ValueError('protocol')
    return record['binding']

def verify_launch(cli):
    key=verify()
    out=Path(cli.output).resolve()
    if out.parent.parent!=ROOT/'runs' or cli.method not in ('R','SH') or not cli.checkpoint_only:
        raise ValueError('use launch.py in a new attempt')
    if not (out.parent/'active.lock').exists() or os.environ.get('PED31_RUN')!=key:
        raise RuntimeError('missing supervisor')
    if cli.phase in ('formal','warmup'):
        proof=json.loads((out.parent/'smoke_passed.json').read_bytes())
        if proof['binding']!=key or proof['seconds']<600 or cli.until>5000:raise ValueError('smoke required')
    if cli.resume:
        path=Path(cli.resume).resolve()
        if path.parent.parent!=out.parent or sha(path)!=json.loads(Path(str(path)+'.json').read_bytes())['sha256']:
            raise ValueError('checkpoint source')
    elif cli.method!='R' or cli.phase not in ('smoke','warmup'):raise ValueError('start R from step zero')
