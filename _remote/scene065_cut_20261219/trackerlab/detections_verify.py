"""Verify frozen detector observations with Python's standard library only.

On the host run --full to check the PNGs, SSDLite weight bytes and both full
sets of detections. Without options, check the distribution's small files and
the consistency of the receipt, without requiring media, weights or PyTorch.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUTPUT=HERE/'detections_checks.json'
WEIGHTS=Path('/root/.cache/torch/hub/checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth')
PIN='a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'
TICKS=list(range(0,96,5))
PROBE=[45,60,75,95]
CAMS=['front','front_right','front_left']
ARMS=['actual','native','clean','nine']
CASES=ARMS+[a+'480' for a in ARMS]
BUILDS={'':('2.7.1+cu126','0.22.1+cu126'),'_v017':('2.2.2+cu118','0.17.2+cu118')}

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def h(blob):return hashlib.sha256(blob).hexdigest()
def sha(path):return h(path.read_bytes())
def read(path):return json.loads(path.read_bytes())
def encode(doc):
    return (json.dumps(doc,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n').encode()

def sources(check_pixels):
    m=read(HERE/'inputs.json')
    require(m['code']==sha(HERE/'inputs.py') and m['bgr_order']==CAMS and m['png_size']==[480,320],'input code')
    require([row['raw'] for row in m['frames']]==TICKS,'ticks')
    pngs={}
    for row in m['frames']:
        v=row['variants']; i=row['raw']
        require(set(v)==set(ARMS) and set(row['rig'])==set(CAMS),'sensors or cases')
        require((v['actual']!=v['nine'])==(i==75),'single intervention')
        for variant in v.values():
            require(set(variant['views'])==set(CAMS),'camera')
            for view in variant['views'].values():
                name=view['path']
                require(not Path(name).is_absolute() and '..' not in Path(name).parts,'relative path')
                require(pngs.setdefault(name,view['sha256'])==view['sha256'],'ambiguous image')
        for k in CAMS:
            actual=v['actual']['views'][k]
            require((actual!=v['clean']['views'][k])==(k=='front' and i>=60),'ReCam assignment')
            require((actual!=v['nine']['views'][k])==(k=='front' and i==75),'changed other cameras')
    if check_pixels:
        require(sha(WEIGHTS)==PIN,'SSDLite COCO weight hash')
        require(sha(ROOT/m['case']/'rollout.json')==m['rollout'],'original episode')
        require(sha(ROOT/'trackwhy/matched075.json')==m['matched'],'intervention')
        for name,key in pngs.items():
            p=ROOT/name
            require(ROOT in p.resolve().parents and sha(p)==key,name)
        for row in m['frames']:
            require(sha(ROOT/m['case']/('raw%03d'%row['raw'])/'sensor.json')==row['sensor_sha256'],'sensor')
    return dict(inputs=sha(HERE/'inputs.json'),inputs_code=m['code'],detector=sha(HERE/'detections.py'),
        checker=sha(Path(__file__)),weights_sha256=PIN,unique_paths=len(pngs),
        uniad_bgr_actual=m['actual_bgr_steps'],uniad_bgr_nine=m['matched_bgr_steps'],
        bgr_size=m['bgr_size'],order=CAMS,ticks=TICKS,probe=PROBE)

def summarize():
    bound=sources(True)
    versions=[];reference=None
    for suffix,build in BUILDS.items():
        results=[]
        for sample,ticks,calls in [('_probe',PROBE,24),('',TICKS,90)]:
            path=HERE/('detections'+suffix+sample+'.json')
            d=read(path)
            require(d['model']=='ssdlite320_mobilenet_v3_large' and d['weights_sha256']==PIN,'model')
            require(d['index_sha256']==bound['inputs'] and d['code']==bound['detector'],'binding')
            require(d['camera']=='front' and d['class_id']==3 and d['score_floor']==.05,'output labels')
            require(d['device']=='cpu' and (d['torch'],d['torchvision'])==build,'device or build')
            require(set(d['cases'])==set(CASES) and d['actual_calls']==calls,'case or count')
            for seq in d['cases'].values():
                require([r['raw'] for r in seq]==ticks,'index')
                for r in seq:
                    for l,t,u,b,s in r['boxes']:
                        require(0<=l<u<=480 and 0<=t<b<=320 and .05<=s<=1,'invalid box')
            if sample:
                probe=d['cases']
            else:
                require(d['verified_probe']==results[0]['sha256'],'probe binding')
                for key,rows in d['cases'].items():
                    require([r for r in rows if r['raw'] in PROBE]==probe[key],'probe output')
                if reference is None:
                    reference=d['cases']
                require(encode(d['cases'])==encode(reference),'version mismatch')
            results.append(dict(name=path.name,sha256=sha(path),cpu_calls=calls,boxes_hash=h(encode(d['cases']))))
        versions.append(dict(torch=build[0],torchvision=build[1],results=results))
    stats={}
    for name,rows in reference.items():
        stats[name]=dict(all_count=sum(len(r['boxes']) for r in rows),
            car_count_at_030=[sum(b[-1]>=.30 for b in r['boxes']) for r in rows],
            max_car_score=[round(max((b[-1] for b in r['boxes']),default=0.),7) for r in rows])
    return dict(sources=bound,versions=versions,detector_only=True,score_floor=.05,frame_box_stats=stats,
        cpu_calls=sum(r['cpu_calls'] for v in versions for r in v['results']),gpu_calls=0,versions_exact=True)

def verify_small(doc):
    require(doc['sources']==sources(False),'changed input manifest or code')
    require(doc['detector_only'] and doc['gpu_calls']==0 and doc['score_floor']==.05,'scope')
    v=doc['versions']
    require([(x['torch'],x['torchvision']) for x in v]==list(BUILDS.values()),'builds')
    require(doc['versions_exact'] and all(v[0]['results'][i]['boxes_hash']==v[1]['results'][i]['boxes_hash'] for i in (0,1)),'box hash')
    require(doc['cpu_calls']==sum(r['cpu_calls'] for x in v for r in x['results'])==228,'CPU count')
    require(set(doc['frame_box_stats'])==set(CASES),'case names')
    for s in doc['frame_box_stats'].values():
        require(len(s['car_count_at_030'])==len(s['max_car_score'])==len(TICKS),'frame count')
        require(sum(s['car_count_at_030'])<=s['all_count'],'box count')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--write',action='store_true')
    g.add_argument('--full',action='store_true')
    opt=p.parse_args()
    if opt.write:
        data=summarize()
        verify_small(data)
        if not OUTPUT.exists():
            with OUTPUT.open('xb') as f:f.write(encode(data))
        require(OUTPUT.read_bytes()==encode(data),'immutable receipt conflicts')
    receipt=read(OUTPUT)
    verify_small(receipt)
    if opt.full:
        require(receipt==summarize(),'full summary mismatch')
    print('OK',('full' if opt.write or opt.full else 'summary'),sha(OUTPUT))
