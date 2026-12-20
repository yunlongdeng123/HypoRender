"""Make a lightweight CPU probe receipt. Object assignment is performed by ../benchmark.py."""
from pathlib import Path
import hashlib
import json
import math
import statistics

D = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    path = D/'out/cpu-probe_actual.json'
    run = json.loads(path.read_text())
    assert run['stage']=='independent_frames' and run['complete'] and run['arm']=='actual'
    assert run['runtime']['device']=='cpu'
    assert run['input_sha256']==sha(D/'input_check.json')
    assert run['model']==json.loads((D/'cpu_check.json').read_text())['model']
    inputs = json.loads((D.parent/'inputs.json').read_text())['frames']
    assert [s['raw'] for s in run['steps']]==[45,60,75,95]
    rows = []
    for s in run['steps']:
        frame = inputs[s['raw']//5]
        assert s['bgr']==s['bgr_sha256']==frame['variants']['actual']['bgr']
        assert s['timestamp_us']==frame['timestamp_us']
        assert len(s['plan'])==6 and all(len(x)==2 and all(map(math.isfinite,x)) for x in s['plan'])
        for det in s['tracks']:
            assert len(det['box'])==9 and all(map(math.isfinite,det['box']))
            assert 0<=det['score']<=1 and det['id'] is None and 0<=det['label']<10
        rows.append(dict(raw=s['raw'],bgr=s['bgr'],timestamp_us=s['timestamp_us'],
                         plan=s['plan'],decoded=len(s['tracks']),
                         car_count=sum(d['label']==0 for d in s['tracks']),
                         elapsed_s=round(s['elapsed_s'],3),peak_rss_kib=s['peak_rss_kib']))
    durations = [s['elapsed_s'] for s in rows]
    summary = dict(model='VAD-Base', checkpoint_sha256=run['model']['sha256'],
                   execution=run['runtime'], stage=run['stage'], history_reset_each_frame=True,
                   complete=True, inputs_sha256=sha(D.parent/'inputs.json'),
                   output_sha256=sha(path), output_path=str(path.relative_to(D)),
                   axes=run['axes'],dt_s=run['dt_s'],steps=rows,
                   forward_count=len(rows),gpu_forward_count=0,
                   elapsed_s=sum(durations),median_s=statistics.median(durations),
                   peak_rss_kib=max(s['peak_rss_kib'] for s in rows))
    (D/'cpu_probe.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')
    print('VAD CPU probes', len(rows), summary['elapsed_s'], summary['peak_rss_kib'])


if __name__=='__main__':
    main()
