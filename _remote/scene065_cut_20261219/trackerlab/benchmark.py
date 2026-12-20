"""Post-hoc only. Check camera bytes and history before consulting any object position."""
from pathlib import Path
import sys,math,json,hashlib,argparse
import numpy as np
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J))
import world
from world import read
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def validate(rows,arm,idx,probe=False):
    times=[45,60,75,95] if probe else list(range(0,76 if arm=='nine' else 96,5))
    require([s['raw'] for s in rows]==times,'wrong tick set or order')
    for i,row in zip(times,rows):
        digest=idx['frames'][i//5]['variants'][arm]['bgr']
        require(row.get('bgr_sha256',row.get('bgr'))==digest,'camera digest mismatch')
        p=np.asarray(row['plan'])
        require(p.shape==(6,2) and np.isfinite(p).all(),'invalid plan')
        for a in row['tracks']:
            require(len(a['box'])>=7 and np.isfinite(a['box']).all() and 0<=a['score']<=1,'invalid box')
            require(isinstance(a['label'],int) and (a['id'] is None or isinstance(a['id'],int)),'invalid class/id')

def actors(sc,r):
    i=r['raw']
    T=sc.rear(i,r['actors']['ego'])
    A=T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
    return {n:(np.array(p[:2])-T[:2,3])@A for n,p in dict(sc.log[i],**r['actors']).items()
            if n!='ego' and sc.dims[i][n][0]>2.}

def classify(step,xy):
    target=xy['a17']
    names=list(xy)
    centers=np.stack(list(xy.values()))
    cars=[]
    for a in step['tracks']:
        if a['label']!=0:continue
        b=np.asarray(a['box'][:2])
        if names[np.argmin(np.sum((centers-b)**2,axis=1))]!='a17':continue
        cars.append((float(np.linalg.norm(b-target)),a))
    near=[(d,t) for d,t in cars if d<=2.5]
    chosen=max(near or cars,key=lambda z:(z[1]['score'],-z[0]),default=None)
    d,a=chosen if chosen else (None,None)
    hit=bool(near and a['score']>=.30)
    nearest=min(cars,key=lambda z:z[0],default=None)
    ident=a['id'] if a and a['id'] is not None and a['id']>=0 else None
    return dict(raw=step['raw'],hit=hit,within=bool(near),
        score=round(a['score'],6) if a else None,error_m=round(d,5) if a else None,
        id=ident if hit else None,candidate_id=ident if near else None,
        nearest_m=round(nearest[0],5) if nearest else None,
        nearest_xy=np.round(nearest[1]['box'][:2],5).tolist() if nearest else None,
        nearest_score=round(nearest[1]['score'],6) if nearest else None,
        hit_3m=any(e<=3.0 and q['score']>=.30 for e,q in cars),
        forward_05s=round(step['plan'][0][1],5))
def metrics(rows,ids):
    good=[s for s in rows if s['hit']]
    keys=[s['id'] for s in good if s['id'] is not None]
    return dict(n=len(rows),hits=len(good),hits_3m=sum(s['hit_3m'] for s in rows),within=sum(s['within'] for s in rows),
        same_id=(len(keys)==len(rows) and len(set(keys))==1) if ids else None,
        misses=[s['raw'] for s in rows if not s['hit']],
        id_hits=len(keys) if ids else None,
        thresholds={str(g):sum(s['within'] and s['score']>=g for s in rows) for g in [.1,.2,.3,.4]},
        mean_error_m=round(sum(s['error_m'] for s in good)/len(good),4) if good else None)
def score(name,rows,arm,idx,scene,states,probe):
    validate(rows,arm,idx,probe)
    scored=[classify(s,actors(scene,states[s['raw']])) for s in rows]
    ids=name!='vad' and not probe
    return dict(all=metrics(scored,ids),late=metrics([s for s in scored if s['raw']>=60],ids),
                frames=scored)
def check_negatives(rows,idx):
    for bad in [rows[:-1],rows[1:]+rows[:1],rows[:15]+rows[14:15]+rows[16:],rows[:-1]+[dict(rows[-1],bgr_sha256='0'*64)]]:
        try:validate(bad,'actual',idx)
        except ValueError:pass
        else:raise RuntimeError('sequence validation failed open')
    xy={'a17':np.array([1.,10.]),'a3':np.array([2.,10.])}
    for x,s,k,hit in [(1,.9,0,True),(1,.25,0,False),(2,.99,0,False),(1,.9,2,False),(-5,.99,0,False)]:
        r=classify(dict(raw=75,tracks=[dict(box=[x,10],score=s,label=k,id=0)],plan=[[0,1]]),xy)
        require(hit==r['hit'],'matching negative')
    return 9

def run(device):
    assert __debug__
    idx=read(D/'inputs.json')
    root=J/idx['case']
    require(sha(root/'rollout.json')==idx['rollout'],'world changed')
    sc=world.Scene()
    states=read(root/'rollout.json')['states']
    a=read(J/'trackwhy/audit.json')['cases']['diff115/L1']['steps']
    u=read(J/'trackwhy/gpu_recam.json')
    require(u['source']==idx['rollout'] and u['verified_steps']==20,'model source')
    rows=[dict(raw=r['raw'],plan=r['plan'],tracks=r['uniad']['tracks'],bgr_sha256=r['uniad']['bgr_sha256'])
          for r in states if 'plan' in r]
    tests=check_negatives(rows,idx)
    actual=score('uniad',rows,'actual',idx,sc,states,False)
    for s,e,g in zip(actual['frames'],a,u['steps']):
        require(e['raw']==s['raw']==g['raw'] and s['id']==e['match_id']==g['emitted']['match_id'],'UniAD audit')
        require(g['bgr']==e['bgr']==rows[s['raw']//5]['bgr_sha256'],'historical camera mismatch')
        q=g['id0']
        s.update(roi=e['roi'],visible_px=e['px'][1],occ=[g['occ']['hit'],g['occ']['cells']],
                 query_score=round(q['score'],6) if q else None,query_error=round(q['error_m'],5) if q else None)
    m=J/'trackwhy/matched075.json'
    require(sha(m)==idx['matched'],'alternative changed')
    alt=read(m)['arms']['nine']['result']
    require(alt['bgr']==idx['frames'][15]['variants']['nine']['bgr'] and alt['raw']==75,'alternate pixels')
    out=dict(index=sha(D/'inputs.json'),code=sha(Path(__file__)),negative_tests=tests,
             criteria=dict(center_m=2.5,score=.30,label=0,nearest='a17',axes='right_forward'),
             uniad_archived=dict(actual=actual,nine075=dict(score=alt['id0']['score'],error_m=alt['id0']['error_m'],
                 id=alt['emitted']['match_id'],occ=[alt['occ']['hit'],alt['occ']['cells']]),
                 model=u['model'],source=sha(J/'trackwhy/gpu_recam.json')),new={})
    for name in ('sparsedrive','vad','uniad'):
        for arm in ('actual','nine','native','clean','probe'):
            probe=arm=='probe'
            if probe and (device!='cpu' or name!='vad'):continue
            if name=='vad':
                path=D/'vad/out'/('cpu-probe_actual.json' if probe else ('cpu-replay_' if device=='cpu' else '')+arm+'.json')
            elif name=='sparsedrive':
                path=D/name/(device+'_'+arm+'.json')
            elif device=='gpu':
                path=D/('uniad_gpu_'+arm+'.json')
            else:continue
            if not path.is_file():continue
            run=read(path)
            if not run['complete']:continue
            key='actual' if probe else arm
            require(run.get('arm',run.get('variant'))==key,'variant mismatch')
            if name=='vad':
                require(run['input_sha256']==sha(D/'vad/input_check.json'),'VAD input metadata')
                weight=run['model']['sha256']
            else:
                require(run['inputs_sha256']==out['index'],'index mismatch')
                weight=run['weights_sha256']
            r=score(name,run['steps'],key,idx,sc,states,probe)
            if name=='sparsedrive':
                for c,step in zip(r['frames'],run['steps']):
                    c['forward_05s']=round(step['plan'][0][1]-run['lidar_to_common'][1][3],5)
            r.update(source=str(path.relative_to(D)),sha256=sha(path),model=weight,mode=device)
            out['new'].setdefault(name,{})[arm]=r
    for name,groups in out['new'].items():
        if 'actual' in groups and 'nine' in groups:
            unchanged=groups['actual']['frames'][:15]==groups['nine']['frames'][:15]
            groups['nine']['prefix_equal_to_raw070']=unchanged
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--read',choices=['cpu','gpu'],default='cpu',help='read archived outputs only')
    a=p.parse_args()
    o=run(a.read)
    target=D/('scores_'+a.read+'.json')
    temp=target.with_suffix('.new')
    temp.write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
    temp.replace(target)
    for name,arms in [('uniad',o['uniad_archived']),*o['new'].items()]:
        for k,s in arms.items():
            if isinstance(s,dict) and 'late' in s:print(name,k,s['late'],s['frames'][-1 if k=='nine' else 2 if k=='probe' else 15])
