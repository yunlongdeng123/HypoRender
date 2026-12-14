"""Serial GPU job entry: fresh fixed-reference smoke, exact cold replay, and full199."""
from pathlib import Path
import argparse, copy, json, os, subprocess, sys, time
import numpy as np
from PIL import Image
import pipeline as p

HERE=p.HERE

def status(phase,**kw):p.write(HERE/'state.json',dict(phase=phase,checkpoint_sha256=p.EXPECTED,unix=time.time(),pid=os.getpid(),**kw))
def records(root):
    rows=[]
    if not (root/'manifest.json').is_file():return rows
    for j in p.read(root/'manifest.json')['jobs']:
        r=(root/j['output']).with_suffix('.json')
        if r.is_file():
            v=p.read(r)
            if v.get('status')=='prediction_complete':rows.append(v)
    return rows
def infer(root,limit):
    result=subprocess.run([p.PY,'-Bu',str(HERE/'pipeline.py'),'infer','--root',str(root),'--limit',str(limit)],env=p.environment(),check=False)
    if result.returncode==75:
        receipt=p.read(HERE/'yield_receipt.json');assert receipt['status']=='yielded' and receipt['checkpoint_sha256']==p.EXPECTED
        status('COOPERATIVE_YIELDED',yield_id=receipt['id'],exit_code=75,semantic_or_method_failure=False)
        ledger();raise SystemExit(75)
    result.check_returncode()
def subset(source,dest,raws):
    dest.mkdir(exist_ok=True)
    manifest=copy.deepcopy(p.read(source/'manifest.json'))
    manifest['jobs']=[j for j in manifest['jobs'] if j['raw'] in raws]
    manifest['frame_ids']=[raw for raw in manifest['frame_ids'] if raw in raws]
    for j in manifest['jobs']:p.link(source/j['primary'],dest/j['primary'])
    for raw in manifest['frame_ids']:
        for f in (source/f'assets/{raw:03d}').iterdir():p.link(f,dest/f'assets/{raw:03d}'/f.name)
    for rel in manifest['references'].values():p.link(source/rel,dest/rel)
    p.write(dest/'manifest.json',manifest)
    return manifest
def pixel(a,b):
    with Image.open(a) as x,Image.open(b) as y:
        assert x.mode==y.mode and x.size==y.size
        return int(abs(np.asarray(x).astype('i2')-np.asarray(y).astype('i2')).max())
def merge_predictions(source):
    run=HERE/'run';m=p.read(source/'manifest.json')
    for j in m['jobs']:
        a=source/j['output'];b=run/j['output']
        if not a.is_file():continue
        p.link(a,b)
        rec=p.read(a.with_suffix('.json'));rec['logical_budget']='engineering_smoke_reused_as_final_exact_call';rec['generated_here']=False;rec['reused_from']=str(a)
        rec['engineering_original_seconds']=rec.get('seconds',0);rec['seconds']=0
        p.write(b.with_suffix('.json'),rec)
    for raw in m['frame_ids']:p.compose_frame(run,raw)
    p.delivery()
def ledger():
    value={}
    for name in ('smoke','smoke_replay','smoke_extension','run'):
        rows=records(HERE/name)
        value[name]=dict(completed_calls=len(rows),actual_new_calls=sum(r.get('generated_here',True) for r in rows),actual_new_steps=sum(r['num_steps'] for r in rows if r.get('generated_here',True)),seconds=sum(r.get('seconds',0) for r in rows),peak_reserved_gib=max((r.get('peak_reserved_gib',0) for r in rows),default=0))
    p.write(HERE/'inference_ledger.json',dict(checkpoint_sha256=p.EXPECTED,sections=value,training_updates=0,power_actions=0));return value

def smoke():
    status('SMOKE_PREPARING')
    m=p.prepare();assert {1,56,57,119}.issubset(m['frame_ids'])
    sm=HERE/'smoke';subset(HERE/'run',sm,[1,57,119])
    status('SMOKE_FIRST4');infer(sm,4)
    assert len(records(sm))>=4
    p.write(HERE/'smoke_saved_state.json',dict(checkpoint_sha256=p.EXPECTED,records=[dict(raw=r['job']['raw'],layer=r['job']['layer'],sha256=p.sha(sm/r['job']['output']),effective_call=r['effective_call']) for r in records(sm)],process_can_resume=True))
    status('SMOKE_PROCESS_RESTORE');infer(sm,2);assert len(records(sm))==6
    replay=HERE/'smoke_replay';subset(sm,replay,[1])
    status('SMOKE_COLD_REPLAY');infer(replay,2)
    parity={layer:dict(max_pixel_error=pixel(sm/p.prediction('C',layer,1),replay/p.prediction('C',layer,1)),byte_equal=p.sha(sm/p.prediction('C',layer,1))==p.sha(replay/p.prediction('C',layer,1))) for layer in ('static','a20')}
    assert all(v['max_pixel_error']==0 and v['byte_equal'] for v in parity.values()),parity
    elapsed=sum(r.get('seconds',0) for root in (sm,replay) for r in records(root))
    if elapsed<600:
        # Cover the genuine historical ROI/full boundary using additional real
        # same-contract calls. The extra cost is explicit; no pointless sleep.
        extra=HERE/'smoke_extension';subset(HERE/'run',extra,[56]);status('SMOKE_BOUNDARY_EXTENSION');infer(extra,2)
        elapsed+=sum(r.get('seconds',0) for r in records(extra))
    assert elapsed>=600,('Actual model calls below600sec',elapsed)
    # Source35K layers were saved; restore a fresh native runtime and replay all
    # representative arrays, not just the displayed RGB, before the long queue.
    status('SMOKE_NATIVE_LAYER_COLD_RESTORE')
    subprocess.run(['/root/autodl-tmp/envs/drivingeditor/bin/python','-Bu',str(HERE/'export_layers.py'),'--replay'],check=True)
    native_errors={}
    for raw in (0,1,56,57,119,198):
        left=HERE/f'layers/{raw:03d}/layers_float32.npz';right=HERE/f'layers_replay/{raw:03d}/layers_float32.npz'
        with np.load(left) as x,np.load(right) as y:
            assert x.files==y.files
            err=max(float(abs(x[k]-y[k]).max(initial=0)) for k in x.files);assert err==0,(raw,err)
            native_errors[str(raw)]=err
    for source in (sm,HERE/'smoke_extension'):
        if (source/'manifest.json').exists():merge_predictions(source)
    # A next-stage input is an actual final deleteA9 composite, never the observed image.
    nextstage=[]
    for raw in (1,57,119):
        path=HERE/f'run/exports/C/{raw:03d}/delete_a9.png'
        with Image.open(path) as im:im.load();assert im.size==(480,320)
        rec=p.read(path.parent/'provenance.json');assert not rec['contains_observed_rgb'] and not rec['raw119_anchor_bypass']
        nextstage.append(dict(raw=raw,path=str(path),sha256=p.sha(path),source_size=[480,320],next_stage='ReCam source and condition use this identical final composite'))
    led=ledger();quality=[dict(raw=r,actor=p.read(HERE/f'run/exports/C/{r:03d}/provenance.json')['actor']) for r in (1,57,119)]
    result=dict(status='complete',passed=True,checkpoint_sha256=p.EXPECTED,actual_model_seconds=elapsed,model_call_cold_replay=parity,native_full_array_cold_replay=native_errors,saved_state='qwen/smoke_saved_state.json',process_restore=True,next_stage_inputs=nextstage,engineering_ledger=led,quality=quality,human_verdict=None,scientific_quality='pending',training_updates=0,power_actions=0)
    p.write(HERE/'smoke_complete.json',result);status('SMOKE_COMPLETE')

def all_frames():
    assert p.read(HERE/'smoke_complete.json')['passed']
    assert p.read(HERE/'source_integrity.json')['passed']
    m=p.prepare();assert m['frame_ids']==list(range(199))
    assert p.read(HERE/'layers_full_complete.json')['checkpoint_sha256']==p.EXPECTED
    while True:
        rows=records(HERE/'run');done={(r['job']['raw'],r['job']['layer']) for r in rows}
        pending=[j for j in m['jobs'] if not j['bypass'] and (j['raw'],j['layer']) not in done]
        status('FORMAL_QWEN',completed_predictions=len(done),remaining_predictions=len(pending),complete_frames=len(list((HERE/'run/exports/C').glob('*/provenance.json'))));ledger()
        if not pending:break
        infer(HERE/'run',min(12,len(pending)))
    result=p.delivery();assert result['status']=='complete'
    images=[r for r in result['rows'] if r['stage']=='delete_qwen'];assert [r['raw'] for r in images]==list(range(199))
    p.write(HERE/'all_complete.json',dict(status='complete',checkpoint_sha256=p.EXPECTED,frames=199,manifest='qwen/delivery_manifest.json',manifest_sha256=p.sha(HERE/'delivery_manifest.json'),ledger=ledger(),training_updates=0,power_actions=0,human_verdict=None));status('COMPLETE')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['smoke','all']);ap.add_argument('--spec-revision',default='cooperative-yield-v1');a=ap.parse_args()
    try:smoke() if a.mode=='smoke' else all_frames()
    except Exception as e:
        import traceback
        status('FAILED',error=repr(e),traceback=traceback.format_exc());ledger();raise
