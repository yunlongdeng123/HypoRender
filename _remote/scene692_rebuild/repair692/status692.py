"""Compact read-only status for one immutable 692 queue. Contains no input frames."""
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone
P=Path(__file__).resolve().parent
JOB='job-20261221T151810Z-scene692-full-repair'


def get(x):
    f=P/x
    return json.loads(f.read_bytes()) if f.is_file() else {}


def snapshot():
    stage=get('dispatch/state.json')
    job=Path('/root/.local/state/compshare/jobs')/JOB
    alive=(Path('/proc')/str(stage.get('pid',0))/'cwd')
    try:
        live=(alive.resolve(strict=True) in (P,P.parent) and b'queue692.py' in (alive.parent/'cmdline').read_bytes()
              and (job/'boot_id').read_text().strip()==Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except OSError:
        live=False
    exitcode=(job/'exit_code')
    h=hashlib.sha256((P/'plan692.json').read_bytes()).hexdigest()
    detail=dict(updated=datetime.now(timezone.utc).isoformat(),job=JOB,live=live,plan=h,
        exit_code=int(exitcode.read_text()) if exitcode.exists() else None,
        phase=stage.get('phase','pending'),stage=stage.get('stage'),mode=stage.get('mode'),
        native=get('native_progress.json').get('rows',0),qwen=get('qwen_progress.json').get('completed',0),
        qwen_mode=get('qwen_progress.json').get('mode'),q_smoke=get('qwen_smoke.json').get('cuda_s'),
        r_smoke=get('recam_state/smoke.json').get('cuda_s'),recam=0,formal_windows=0,
        archives=[k for k in ('native','qwen','recam','decision') if get('archive/'+k+'.json').get('verified')])
    for name in ('native','qwen','recam'):
        if (P/name/'manifest.json').exists():
            detail[name]=len(get(name+'/manifest.json')['rows'])
    a=get('recam_state/active.json')
    if a:
        windows=list((Path(a['root'])/'formal').glob('*/complete.json'))
        detail['formal_windows']=len(windows)
        x=get('recam_state/progress.json')
        if x.get('folder'):
            progress=get(Path(x['folder'])/'progress.json')
            detail['window']=[x['window'],len(progress.get('calls',[])),x['steps'],x['group']]
    accepted=get('acceptance.json')
    if accepted:
        detail['acceptance']={k:accepted[k] for k in ['summary','checks','passed','failed','improved_views','matched']}
    detail['driving']=get('drive/progress.json').get('stage')
    scores=get('drive/summary.json')
    if scores.get('verified'):
        detail['policies']={m:{a:{k:b[k] for k in ('log_ade_m','log_fde_m','candidate_nearby','scored')}
                               for a,b in v['arms'].items()} for m,v in scores['results'].items()}
    return detail


if __name__=='__main__':
    print(json.dumps(snapshot(),ensure_ascii=True,allow_nan=False))
