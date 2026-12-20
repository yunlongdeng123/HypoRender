"""Pin the RGB-only observations of the original L1 trajectory; labels never enter the detector."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
J=HERE.parent
sys.path.insert(0,str(J))
from reuse import native, MODEL, L
from world import Scene, write

CV_ORDER=('front','front_right','front_left')
TICKS=list(range(0,96,5))
SOURCES=('actual','native','clean','nine')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def require(ok,why):
    if not ok:
        raise ValueError(why)

def image(p,digest):
    require(p.is_absolute() and J in p.resolve().parents and sha(p)==digest,'PNG mismatch '+str(p))
    x=cv2.imread(str(p),cv2.IMREAD_COLOR)
    require(x.shape==(320,480,3) and x.dtype==np.uint8,'camera dimensions')
    return x

def triplet(paths):
    h=hashlib.sha256()
    out={}
    for k in CV_ORDER:
        path,key=paths[k]
        img=image(path,key)
        buf=cv2.resize(img,(1600,900),interpolation=cv2.INTER_LINEAR).tobytes()
        h.update(buf)
        out[k]=dict(path=str(path.relative_to(J)),sha256=key,bgr=hashlib.sha256(buf).hexdigest())
    return dict(views=out,bgr=h.hexdigest())

def original_recam(i):
    d=L/f'raw{i:03}'
    v=read(d/'diffusion.json')
    require(v['ok'] and v['raw']==i and v['source_condition']=='same','wrong ReCam')
    require(v['inputs']==list(range(i-16,i+1)) and (v['length'],v['steps'],v['readout'],v['seed'])==(121,12,68,0),'causal context')
    require(v['input_sha256']==[sha(L/f'raw{t:03}/front.png') for t in v['inputs']],'history hash')
    require(v['output']==str(d/'recam.png'),'service output')
    return d/'recam.png',v['sha256']

def nine_rgb(nine):
    path=J/'recamguard/runs/prefix075/nine'
    p=path/'receipt.json'
    require(nine['receipt_sha256']==sha(p),'nine receipt')
    a=read(p)
    require(a['request']['arm']=='nine' and (a['grid'],a['steps'],a['seed'])==(121,12,0),'nine formula')
    y,=a['outputs']
    require(y['raw']==y['latest_input']==75 and not y['uses_future'] and y['position']==68,'raw075')
    require(y['sha256']==nine['sha256'] and Path(nine['path'])==path/'raw075.png','raw075 file')
    seq=a['request']['inputs']
    require([r['raw'] for r in seq]==list(range(59,76)),'window')
    for r in seq:
        i=r['raw']
        ref=L/f'raw{i:03}/front.png'
        src=ref if i<67 else J/f'cutgate/short/admitted/raw{i:03}/front.png'
        if i>=67:
            q=read(src.parent/'receipt.json')
            require(q['raw']==i and q['approved'] and not q['reject'] and q['output_sha256']==sha(src),'Qwen')
        require(Path(r['condition'])==ref and r['condition_sha256']==sha(ref),'condition')
        require(Path(r['source'])==src and r['source_sha256']==sha(src),'source')
    return path/'raw075.png',y['sha256']

def collect():
    if not __debug__:
        raise ValueError('must not run with -O')
    cv2.setNumThreads(1)
    rollout=L/'rollout.json'
    matched=J/'trackwhy/matched075.json'
    require(sha(rollout)=='f06d636b67a9dc8108ebc369e43fe2526e21cbfebb33e42ea4e07ade4a8c0069','episode changed')
    require(sha(matched)=='3a40b893eb000383c2ece3980b6532f76d5dee3625cd22ec7abfd484816ca637','matched trial changed')
    nine=read(matched)['arms']['nine']['intervention']
    alt=nine_rgb(nine)
    sc=Scene()
    records=[s for s in read(rollout)['states'] if 'plan' in s]
    require([s['raw'] for s in records]==TICKS,'decision history')
    rows=[]
    for order,s in enumerate(records):
        i=s['raw']
        d=L/f'raw{i:03}'
        sensor=d/'sensor.json'
        require(sha(sensor)==s['sensor']['receipt'],'sensor digest')
        v=read(sensor)
        require(v['raw']==i and v['ok'] and v['checkpoint']==MODEL and set(v['views'])==set(CV_ORDER),'sensor')
        require(v['actors']['ego']==s['actors']['ego'],'ego pose')
        cams={};clean={};base={}
        for k in CV_ORDER:
            c=v['views'][k]
            cams[k]={a:c[a] for a in ('K','T_map_camera','exposure_s')}
            p=d/(k+'.png')
            require(str(p)==c['path'],'camera')
            clean[k]=(p,c['sha256'])
            base[k]=(native(d,k),c['native_sha256'])
        actual=dict(clean)
        if i>=60:
            actual['front']=original_recam(i)
        change=dict(actual)
        if i==75:
            change['front']=alt
        variants={k:triplet(q) for k,q in zip(SOURCES,(actual,base,clean,change))}
        require(variants['actual']['bgr']==s['uniad']['bgr_sha256'],'actual BGR mismatch '+str(i))
        if i<=75:
            require(variants['nine']['bgr']==nine['pixels'][order],'matched BGR mismatch '+str(i))
        require((variants['nine']['bgr']!=variants['actual']['bgr'])==(i==75),'intervention leak')
        rows.append(dict(raw=i,timestamp_us=v['timestamp_us'],sensor_sha256=sha(sensor),
            T_map_ego=sc.rear(i,s['actors']['ego']).tolist(),speed=s['speed'],yaw_rate=s['rate'],
            rig=cams,variants=variants))
    require(all(490000<=y['timestamp_us']-x['timestamp_us']<=510000 for x,y in zip(rows,rows[1:])),'cadence')
    return dict(schema='trackerlab-1',code=sha(Path(__file__)),base='scene065_cut_20261219',
        rollout=sha(rollout),checkpoint=MODEL,matched=sha(matched),case='work/diff115/L1',
        bgr_order=CV_ORDER,bgr_size=[1600,900],png_size=[480,320],actual_recam=list(range(60,96,5)),
        nine_replacement_raw=75,nine_source_qwen=list(range(67,76)),matched_bgr_steps=16,
        actual_bgr_steps=20,frames=rows)

if __name__=='__main__':
    data=collect()
    write(HERE/'inputs.json',data)
    print('Bound',len(data['frames']),'ticks, all three camera streams; actual 20/20 and nine 16/16')
