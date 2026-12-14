"""Render both signs of the speed control, then validate and export front-view clips."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from media import SHA, sha, store, Publisher, KEEP

HERE = Path(__file__).resolve().parent
PINS = {'minus': 'd9815c22e7c5785905448c1575a27d318a8a9086060463dda7509e635d204ed8',
        'plus': '9ecd959c166237b2f69f46d0332a45418746d7e7266e562897a344ecfb9219b6'}
PEAK = {'minus': -.5, 'base': 0., 'plus': .5}

def read(path):
    return json.loads(path.read_bytes())

def plan(key):
    p = HERE / (key+'.json')
    assert sha(p) == PINS[key]
    d = read(p)
    assert d['checkpoint_sha256'] == SHA and d['summary']['swept_min_bound_m'] > 0
    assert abs(d['rows'][28]['a9_speed_delta_mps'] - PEAK[key]) < 1.e-6
    assert abs(d['rows'][198]['a9_longitudinal_delta_m'] - PEAK[key]*1.92) < .001
    return d

def render(root):
    from capture_one import Native, sig, dump
    from speed import render_kwargs
    start = time.monotonic()
    reference = root / 'native/a9_speed/front/complete.json'
    baseline = read(reference)
    engine = Native()
    assert engine.checkpoint == baseline['checkpoint'] == SHA and len(baseline['rows']) == 199
    controls = {key: plan(key)['rows'] for key in PINS}
    records = {key: [] for key in controls}
    plans = {key: plan(key) for key in controls}
    for i in range(199):
        b = engine.render(i, 1)
        ref = baseline['rows'][i]
        assert b['gold_max_error'] == 0 and ref['base'] == sig(b['rgb']) and ref['raw'] == i
        assert np.allclose(np.add(*(p[i]['a9_delta_map_m'] for p in controls.values())), 0, atol=1.e-9)
        for key in PINS:
            params = render_kwargs(plans[key], i)
            assert params == {'actor': 'a9', 'move': controls[key][i]['a9_delta_map_m']}
            obj = engine.render(i, 1, **params)
            assert obj['timestamp'] == b['timestamp'] and obj['checkpoint'] == SHA
            assert all(np.array_equal(obj[k], b[k]) for k in ('T_map_camera', 'K'))
            changed = int(np.any(obj['rgb'] != b['rgb'], axis=2).sum())
            if i <= 10:
                assert changed == 0 and np.array_equal(obj['owner'], b['owner'])
            p = root / 'profiles' / key / f'raw{i:03d}.png'
            records[key].append(dict(raw=i, sha256=dump(p, obj['rgb']), rgb=sig(obj['rgb']),
                                     changed=changed, pixels=int((obj['owner']==10).sum())))
        if i % 25 == 0:
            print(i, round(time.monotonic()-start, 2), flush=True)
    assert engine.check(119, 1) == 0
    for key, rows in records.items():
        assert sum(w['changed']>0 for w in rows) >= 180
        store(root/'profiles'/key/'complete.json',
              dict(checkpoint=SHA, method='native', case='a9_speed', camera='front',
                   plan_sha256=PINS[key], script_sha256=sha(Path(__file__)), training=0,
                   renderer_sha256=sha(HERE/'native.py'), origin_sha256=sha(reference), rows=rows))
    print('PROFILE_RENDER_OK', round(time.monotonic()-start, 2), flush=True)

def publish(root):
    dest = root/'profile_review'
    dest.mkdir(parents=True,exist_ok=True)
    pub = Publisher(root, dest, KEEP, HERE/'speed.json')
    base = read(root/'review/manifest.json')['cases']['a9_speed']['videos']['base']['front']
    result = []
    for key, peak in PEAK.items():
        p = plan('minus' if key=='base' else key)
        if key == 'base':
            item = base
        else:
            path = root/'profiles'/key/'complete.json'
            doc = pub.evidence(path)
            assert doc['script_sha256']==sha(Path(__file__)) and doc['checkpoint']==SHA
            assert doc['origin_sha256']==sha(root/'native/a9_speed/front/complete.json')
            assert doc['plan_sha256']==PINS[key] and doc['renderer_sha256']==sha(HERE/'native.py')
            rows = doc['rows']
            assert [v['raw'] for v in rows]==list(range(199))
            item = pub.asset(path,'native',[(path.parent/f"raw{v['raw']:03d}.png",v['sha256']) for v in rows],
                             [v['rgb'] for v in rows])
        sequence = [dict(raw=i, speed_mps=v['a9_speed_mps'] if peak==0 else v['a9_edited_speed_mps'],
                         delta_m=0 if peak==0 else v['a9_longitudinal_delta_m']) for i,v in enumerate(p['rows'])]
        result.append(dict(id=key, label={'minus':'减速','base':'原速','plus':'加速'}[key],
                           rows=sequence, peak_mps=peak, path=item['path'], clip=item,
                           plan_sha256=PINS.get(key), full_frame_changes=None if peak==0 else sum(w['changed']>0 for w in rows)))
    assert len({v['path'] for v in result})==3 and len(pub.files)==2
    store(dest/'manifest.json',dict(checkpoint=SHA, camera='front', method='native', fps=10, frames=199,
                                    variants=result, files=list(pub.files.values())))
    print('PROFILE_MEDIA_OK', [v['full_frame_changes'] for v in result])

def receive():
    from receive import ART, PAGE, fetch, store as put
    import hashlib
    base = 'single/r2/profile_review/'
    payload = dict(fetch([base+'manifest.json']))[base+'manifest.json']
    doc = json.loads(payload)
    folder = ART.parent/'single/media'
    assert doc['checkpoint']==SHA and [v['id'] for v in doc['variants']]==list(PEAK)
    assert len(doc['files'])==2 and doc['frames']==199 and doc['fps']==10 and doc['method']=='native'
    import re
    for item in doc['files']:
        assert re.fullmatch('videos/[0-9a-f]{64}\\.mp4',item['path'])
        path = folder/item['path']
        if not path.exists() or sha(path)!=item['sha256']:
            blob = dict(fetch([base+item['path']]))[base+item['path']]
            assert hashlib.sha256(blob).hexdigest()==item['sha256']
            put(path,blob)
    for v in doc['variants']:
        assert v['plan_sha256']==PINS.get(v['id']) and v['peak_mps']==PEAK[v['id']]
        assert sha(folder/v['path'])==v['clip']['sha256'] and v['clip']['frames']==199
        assert [r['raw'] for r in v['rows']]==list(range(199))
    page=PAGE/'single'
    assert doc['variants'][1]['clip']==read(page/'checks/manifest.json')['cases']['a9_speed']['videos']['base']['front']
    put(page/'checks/profiles.json',payload)
    put(page/'profiles.js',b'window.sceneProfiles='+payload.strip()+b';\n')
    print('Published and verified',[(v['id'],v['rows'][28],v['rows'][-1]) for v in doc['variants']])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['render','publish','receive'])
    parser.add_argument('root',type=Path,nargs='?',default=Path('single/r2'))
    args=parser.parse_args()
    if args.mode=='receive':
        receive()
    else:
        {'render':render,'publish':publish}[args.mode](args.root.resolve(strict=True))
