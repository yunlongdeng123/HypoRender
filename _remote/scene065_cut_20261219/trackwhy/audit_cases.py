"""Re-audit scene-065, without loading a model. Run in the experiment environment."""
import sys
from pathlib import Path
import numpy as np
import cv2

D = Path(__file__).resolve().parent
J = D.parent
U = J / 'uniad'
sys.path.insert(0, str(J))
import world
from world import read, h, write
from review import check_tracks

WEIGHT = '0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990'
CASES = ['native115', 'clean115', 'diff115', 'gate115']
CAMS = ['front', 'front_right', 'front_left']
cv2.setNumThreads(1)

def sha(p):
    return h(p.read_bytes())

def pack_xy(x):
    return np.round(x, 5).tolist()

def positions(scene, r):
    i = r['raw']
    T = scene.rear(i, r['actors']['ego'])
    A = T[:2, :2] @ np.array([[0., 1.], [-1., 0.]])
    poses = dict(scene.log[i], **r['actors'])
    return {n: (np.array(p[:2]) - T[:2, 3]) @ A for n, p in poses.items()
            if n != 'ego' and scene.dims[i][n][0] > 2.}

def classify(scene, r):
    """Compare every reported box, even low-confidence or non-car outputs."""
    xy = positions(scene, r)
    truth = xy['a17']
    candidates = []
    for t in r['uniad']['tracks']:
        p = np.asarray(t['box'][:2])
        nearest = min(xy, key=lambda n: np.linalg.norm(p-xy[n]))
        err = np.linalg.norm(p-truth)
        candidates.append(dict(id=t['id'], label=t['label'], score=t['score'], error_m=float(err),
                               delta=pack_xy(p-truth), nearest=nearest))
    candidates.sort(key=lambda t: t['error_m'])
    cars = [t for t in candidates if t['label']==0 and t['nearest']=='a17']
    def pick(thr, dist):
        return max((t for t in cars if t['error_m']<=dist and t['score']>=thr),
                   key=lambda a: (a['score'],a['id']), default=None)
    picked = pick(.30, 2.5)
    baseline = check_tracks(scene, r['raw'], r)['match']
    assert (picked is None)==(baseline is None)
    if picked:
        assert picked['id']==baseline[1] and abs(picked['error_m']-baseline[-1])<1e-5
        case='match'
    elif pick(0., 2.5):
        case='below_review_score'
    elif pick(.30, 5.):
        case='center_error'
    elif not candidates or candidates[0]['error_m']>5.:
        case='no_box_5m'
    elif candidates[0]['nearest']!='a17':
        case='other_vehicle_nearest'
    else:
        case='wrong_class_or_multiple'
    return dict(xy=pack_xy(truth),status=case,match_id=picked['id'] if picked else None,
                any_2p5=bool(pick(0.,2.5)),at_3m=bool(pick(.30,3.)),count=len(candidates),
                nearest_box=candidates[0] if candidates else None,ids=[t['id'] for t in candidates])

def audit_pixels(folder, r):
    f = folder / ('raw%03d'%r['raw'])
    sensor = read(f/'sensor.json')
    assert sensor['actors']==r['actors'] and r['sensor']['receipt']==sha(f/'sensor.json')
    frames=[]
    for k in CAMS:
        p = f/(k+'.png')
        key=sensor['views'][k]['sha256']
        if k=='front' and r['uniad'].get('diffused_front'):
            p=f/'recam.png'
            key=r['uniad']['diffused_front']
        assert sha(p)==key, p
        im=cv2.imread(str(p))
        assert im.shape==(320,480,3)
        frames.append(cv2.resize(im,(1600,900)).tobytes())
    digest=h(b''.join(frames))
    assert digest==r['uniad']['bgr_sha256']
    return sensor

def gate_counterparts(s, meta):
    base=J/'work/native115/L1'
    seq=read(base/'rollout.json')['states']
    matched={}
    for mode in ['both','stay']:
        p=U/('gate_'+mode+'.json')
        source=read(p)
        assert source['init']['weight']==WEIGHT
        assert source['rollout_sha256']==sha(base/'rollout.json')
        assert source['code_sha256']==sha(U/'track_gate.py')
        meta[mode]=sha(p)
        matched[mode]=source['steps']
    result=[]
    for a,b in zip(matched['stay'],matched['both']):
        i=a['raw']
        assert i==b['raw']
        assert a['input_sha256']==b['input_sha256']==seq[i]['uniad']['bgr_sha256']
        if i<65: continue
        assert a['id0']==b['id0'] and not a['active'] and b['active']
        assert 0 not in a['motion_ids'] and 0 in b['motion_ids']
        assert b['id0_track']['id']==0 and b['id0_track']['label']==0
        assert b['dist_m']<2.5
        target=dict(seq[i], uniad=dict(tracks=[b['id0_track']]))
        assert classify(s,target)['any_2p5']
        delta=np.linalg.norm(np.subtract(b['plan'],a['plan']),axis=1)
        result.append(dict(raw=i,score=b['id0'][0],error_m=b['dist_m'],motion_stay=a['motion_ids'],
                           motion_both=b['motion_ids'],plan_delta_m=pack_xy(delta)))
    return result

def logged(s, meta):
    p=U/'road_pair_raw.json'
    r=read(p)
    report=read(U/'road_pair.json')
    assert r['init']['weight']==WEIGHT and sha(p)==report['source_sha']
    meta['log_raw']=sha(p)
    out={}
    for name in ['actual','native']:
        rows=[]
        for model,g in zip(r[name],report['rows']):
            i=model['raw']
            assert i==g['raw'] and model['bgr_sha256']==g[name]['bgr']
            trace=classify(s,dict(raw=i,actors=s.log[i],uniad=model))
            m=g[name]['matches']['a17']
            assert (m['match'] is None)==(trace['match_id'] is None)
            rows.append(dict(raw=i,center_cams=m['center_cams'],**trace))
        assert len(rows)==20
        out[name]=rows
    return out

def paired(seq,meta):
    bundle=J/'work/diff115/paired_replay/matched.json'
    p=read(bundle)
    assert p['source']==sha(J/'work/diff115/L1/rollout.json') and p['frozen']
    assert p['committed_actions']==0
    meta['paired']=sha(bundle)
    out={}
    for key,steps in p['arms'].items():
        out[key]=[]
        for a in steps:
            i=a['raw']
            assert a['pose_state']==seq[i]['state']
            if key=='repaired' or i<60: assert a['rgb']==seq[i]['uniad']['bgr_sha256']
            if i>=60:
                out[key].append(dict(raw=i,match=a['match']))
    for name in ('pe121','glass121'):
        f=J/'occ'/(name+'_paired.json')
        g=read(f)
        meta[name]=sha(f)
        assert g['model']==WEIGHT and g['source']==p['source'] and g['applied_actions']==0
        out[name]=[]
        for e in g['comparisons']:
            i=e['raw']
            assert e['history_reproduced']==i//5 and all(a['pose']==seq[i]['state'] for a in e['arms'].values())
            out[name].append(dict(raw=i,arms={k:dict(match=v['match'],hit=v['hit'],total=v['total'])
                                                    for k,v in e['arms'].items()}))
    return out

def main():
    s=world.Scene()
    data={};meta={'code':sha(Path(__file__)), 'world':sha(J/'world.py'),'review':sha(J/'review.py')}
    traces=read(J/'occ/coverage.json')
    count=0
    for branch in CASES:
        folder=J/'work'/branch
        checks=read(folder/'export/checks.json')
        for arm,ref in sorted(checks['cases'].items()):
            root=folder/arm
            key=branch+'/'+arm
            episode=read(root/'rollout.json')
            assert sha(root/'rollout.json')==ref['rollout_sha']
            assert read(root/'driver.json')['weight']==WEIGHT
            assert episode['collision']==ref['hit']
            if key=='diff115/L1':
                arms=paired(episode['states'],meta)
            inner=None
            if key in ('native115/L1','native115/base'):
                f=U/('track_'+arm+'.json')
                inner=read(f)
                assert inner['weight']==WEIGHT and inner['rollout_sha256']==ref['rollout_sha']
                assert inner['filter_score']==.35 and inner['miss']==5
                assert sha(U/'trace_track.py')==inner['trace_sha256']
                meta[arm]=sha(f)
            masks=None
            if branch in traces and arm=='L1':
                f=J/'occ'/(branch+'_capture.json')
                masks=read(f)
                assert sha(f)==traces[branch]['capture'] and masks['source']==ref['rollout_sha']
                meta['occ_'+branch]=sha(f)
            steps=[]
            for r in episode['states']:
                if 'plan' not in r: continue
                i=r['raw']
                assert i==len(steps)*5
                sensor=audit_pixels(root,r)
                count+=1
                t=classify(s,r)
                v=sensor['views']['front']
                b=v['owner_boxes']['a17']
                t.update(raw=i,gap_m=round(r['gap_m'],5),bgr=r['uniad']['bgr_sha256'],roi=b,
                         bottom_margin_px=320-b[-1] if b else None,px=r['sensor']['px']['a17'])
                if branch=='gate115':
                    t['motion']=r['uniad']['motion_ids']
                    assert sorted(t['motion'])==sorted(t['ids'])
                if inner and i<=95:
                    step=inner['steps'][i//5]
                    assert step['raw']==i and t['bgr']==step['input_sha256']
                    if step['best']:
                        t['best_before_filter']={k:step['best'][k] for k in
                          ('q','before','after','score','d','sleep','active','topk','kept')}
                if masks:
                    q=masks['steps'][i//5]
                    stats=traces[branch]['stats'][i//5]
                    assert q['raw']==i==stats['raw'] and t['bgr']==q['bgr']
                    assert t['count']==q['occ_queries']==q['tracks']
                    t['occ']={k:stats[k] for k in ('hit','total','peak')}
                steps.append(t)
            assert len(steps)==ref['uniad']
            data[key]=dict(source=ref['rollout_sha'],controllers=episode['controllers'],
                           collision=ref['hit'],steps=steps)
    gates=gate_counterparts(s,meta)
    log=logged(s,meta)
    summary={}
    for key,cs in data.items():
        items=[t for t in cs['steps'] if 65<=t['raw']<=95]
        summary[key]=dict(matched=[t['raw'] for t in items if t['status']=='match'],
                          no_box_5m=[t['raw'] for t in items if t['status']=='no_box_5m'],
                          match_ignore_score=[t['raw'] for t in items if t['any_2p5']],
                          match_radius3=[t['raw'] for t in items if t['at_3m']])
        print(key,summary[key],flush=True)
    report=dict(model=WEIGHT,sha256=meta,pixel_verified=count,cases=data,summary=summary,
                frozen_gate=gates,log=log,paired=arms,new_model_calls=0)
    write(D/'audit.json',report)
    print('VERIFY',count,'decision triplets',len(data),'cases',sha(D/'audit.json'))

if __name__=='__main__':main()
