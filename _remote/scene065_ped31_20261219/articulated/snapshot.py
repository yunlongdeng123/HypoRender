"""Compute a compact, read-only receipt on the training host. No tensor transfers."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
attempt = Path(sys.argv[1]).resolve(strict=True)
job = attempt.parents[1]
assert attempt.parent.name == 'runs' and job.parent == root.parent
retry=attempt/'recovery.json'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ledger(run):
    path = run/'steps.jsonl'
    if not path.is_file():
        return dict(updates=0, step=None)
    rows = [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b'\n')]
    if not rows:
        return dict(updates=0,step=None)
    stats = [r['stats'] for r in rows if r['stats'].get('ped_pixels',0)>0]
    last = rows[-1]
    expected = {'r_smoke':1, 'r_replay':601, 'sh_transition':2001, 'r_formal':1, 'sh_5k':2001}
    if retry.is_file() and run.parent==attempt:
        expected['r_formal']=read(retry)['step']+1
        if (attempt/'segments.json').is_file():
            for segment in read(attempt/'segments.json')['segments']:
                expected[segment['directory']]=segment['start']+1
    assert all(math.isfinite(r['loss']) and r['raw']%5!=4 and
               r['step']==expected[run.name]+i for i,r in enumerate(rows))
    assert all(math.isfinite(v['ped_grad_norm']) for v in stats)
    rec = dict(updates=len(rows),step=last['step'],loss=last['loss'],person_updates=len(stats),
        peak_mib=max(r['memory_peak_mib'] for r in rows), reserved_mib=max(r['memory_reserved_mib'] for r in rows),
        seconds=last['training_iteration_wall_seconds'], gpu_seconds=last['training_cuda_event_seconds'],
        last_static=last['static_points'],last_dynamic=last['dynamic_points'],
        unique_observations=len(set((r['raw'],r['camera_name']) for r in rows)),heldout_draws=0,
        color_updates=sum(v['ped_rgb_n']>0 for v in stats),gradient_peak=max([v['ped_grad_norm'] for v in stats],default=None))
    if (run/'last_checkpoint.json').is_file():
        ck=read(run/'last_checkpoint.json')
        rec.update(saved_step=ck['step'],saved_sha256=ck['sha256'])
    return rec


build = read(job/'checks/build.json')
assert build['binding']==read(job/'runtime/manifest.json')['binding']
cpu = read(job/'checks/cpu.json')
assert cpu['binding']==build['binding'] and cpu['status']=='CPU_CHECKS_PASSED'
status = read(attempt/'status.json')
runs = {k:ledger(attempt/k) for k in ('r_smoke','r_replay','sh_transition','r_formal','sh_5k') if (attempt/k).is_dir()}
recovery = read(retry) if retry.is_file() else None
previous = attempt
if recovery:
    assert recovery['binding']==build['binding'] and recovery['previous'].isdecimal()
    previous=attempt.parent/recovery['previous']
    assert digest(previous/'r_formal/steps.jsonl')==recovery['old_log_sha']
    assert digest(attempt/'smoke_passed.json')==recovery['smoke_sha']
    for stage in ('r_smoke','r_replay','sh_transition'):
        runs[stage]=ledger(previous/stage)
formal = sum(v['updates'] for k,v in runs.items() if k in ('r_formal','sh_5k'))
if recovery:
    formal+=recovery['step']
segments=read(attempt/'segments.json') if (attempt/'segments.json').is_file() else None
if segments:
    assert segments['binding']==build['binding']
    formal=segments['effective']
    for seg in segments['segments']:
        label=seg['directory']
        assert label.startswith(('r_formal','sh_5k')) and '/' not in label
        runs[label]=ledger(attempt/label)
        if 'exit_code' not in seg and not (attempt/'failed.json').exists():
            formal=max(formal,seg['start']+runs[label]['updates'])
smoke = sum(v.get('seconds',0) for k,v in runs.items() if k in ('r_smoke','sh_transition'))
phase = {'r_smoke':'整场训练短测','r_replay':'冷恢复重放','sh_transition':'阶段切换与评价',
         'r_formal':'正式训练','sh_5k':'正式训练 · 阴影优化',None:'整场 5K 评估' if status.get('finished') else '等待运行'}[status.get('running')]
proof = read(attempt/'smoke_passed.json') if (attempt/'smoke_passed.json').is_file() else None
if status.get('waiting')=='GPU':
    phase='已保存 · 等待同卡任务释放显存'
if (attempt/'failed.json').is_file():
    phase='运行中断 · 等待复核'
if proof:
    assert proof['binding']==build['binding'] and proof['seconds']>=600
assert not formal or proof
data=dict(review=None,train=dict(step=formal,phase=phase,smoke_seconds=smoke,
    restored=True if proof else None,updated=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M UTC+8')),
    provenance=dict(job=job.name,attempt=attempt.name,build=build,smoke=proof,stages=runs,
                    old_model='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33',
                    cpu={k:cpu[k] for k in ('training_times','canonical_points','render_modes','raw_delete_recover',
                                             'holdout_loss_blocked','translation_error_m','initialized_state_reload')},
                    cpu_sha256=digest(job/'checks/cpu.json'), snapshot_sha256=digest(Path(__file__))))
if recovery:
    data['provenance']['recovery']=recovery
if segments:
    data['provenance']['segments']=segments
frames=read(job/'observations/metrics.json')['frames']
unsupported=read(root/'body600.json')['unsupported']
gaps=[(145,162),(180,198)]
assert unsupported==[r for a,b in gaps for r in range(a,b+1)]
data['gaps']=[]
for lo,hi in gaps:
    group=frames[lo:hi+1]
    assert all(x['present'] and not x['seeds'] and not x['supervision'] for x in group)
    assert all(x['views']['front']['centre_blocked'] for x in group)
    assert all(x['views'][side]['status']=='outside_fov' for x in group for side in ('front_left','front_right'))
    data['gaps'].append(dict(first=lo,last=hi,blocked_centres=len(group),
        in_box=sum(x['within_box'] for x in group),
        behind_actors=sum(x['views']['front'].get('blocked_by_actor',0) for x in group)))
data['provenance']['observation_index']=digest(job/'observations/metrics.json')
for k in ('fit4','fit17','fitall','probe4','probe17'):
    path=root/k/'metrics.json'
    if k in build['receipts']:
        assert digest(path)==build['receipts'][k]
    data[k]=read(path)
    if k=='fitall':
        data[k].pop('rows')
    if k in ('fit4','probe4','probe17'):
        data[k]['preview_sha256']=digest(root/k/'preview.jpg')
for filename in ('body600','body1000','body1200','body5000','layer_edit'):
    path=root/(filename+'.json')
    if path.is_file():
        record=read(path)
        assert record['binding']==build['binding']
        data[filename]=record
if (attempt/'formal.json').is_file():
    data['provenance']['formal']=read(attempt/'formal.json')
    assert formal==5000 and data['provenance']['formal']['binding']==build['binding']
review=next((name for name in ('review5k','key5k') if (root/name/'summary.json').is_file()),None)
if review:
    data['review']=read(root/review/'summary.json')
    data['review_folder']=review
    assert data['review']['step']==5000 and data['review']['attempt']==attempt.name
elif proof and (root/'review2k/summary.json').is_file():
    data['engineering']=read(root/'review2k/summary.json')
    assert data['engineering']['run']=='sh_transition' and data['engineering']['attempt']==previous.name
if segments:
    saved=max([recovery['step']]+[runs[x['directory']].get('saved_step',0) for x in segments['segments']
              if runs[x['directory']].get('saved_step',0)<=formal])
    data['train'].update(saved=saved,cadence=segments['source']['cadence'])
data['state']='failed' if (attempt/'failed.json').exists() else ('complete' if data['review'] and
    data.get('layer_edit') else 'active' if (attempt/'active.lock').exists() else 'evaluating')
print(json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')))
