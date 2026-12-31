"""Run-independent score contract. All three inputs are JSON arrays.
Metadata rows: actor, raw, camera, pixels_480, speed_mps (nullable), region_hash,
xyxy. Prediction records need the same key, mask, box, pixel count, target_lpips.
Supply a frozen roster and grid, including sub-threshold rows if available.
"""
from collections import defaultdict
from hashlib import sha256
import argparse,json,math
from pathlib import Path
def index(rows):
    keyed={}
    for r in rows:
        k=(r['actor'],r['raw'],r['camera'])
        if k in keyed:raise ValueError('Duplicate '+repr(k))
        keyed[k]=r
    return keyed
def evaluate(grid,trial,ref,minimum=128,speed=4.,front='CAM_FRONT',side='CAM_FRONT_LEFT'):
    if minimum<1 or not math.isfinite(speed) or speed<0 or front==side:raise ValueError('Invalid thresholds or cameras')
    idx=index(grid);a=index(trial);b=index(ref)
    for r in idx.values():
        if not isinstance(r['pixels_480'],int) or r['pixels_480']<0:raise ValueError('Pixel count')
    support={k for k,r in idx.items() if r['pixels_480']>=minimum}
    if not support:raise ValueError('No eligible observations')
    if any(not support.issubset(x) or not set(x).issubset(idx) for x in (a,b)):
        raise ValueError('Score key mismatch')
    groups=defaultdict(list)
    seal=[]
    for k in sorted(support):
        r=idx[k];actor,t,cam=k
        for z in (a[k],b[k]):
            if any(r[n]!=z[n] for n in ('pixels_480','region_hash','xyxy')) or not r['region_hash']:
                raise ValueError('Support mismatch '+repr(k))
            if not math.isfinite(z['target_lpips']):raise ValueError('Nonfinite score')
        v=r['speed_mps']
        if v is not None and (not math.isfinite(v) or v<0):raise ValueError('Invalid speed')
        seal.append([*k,r['pixels_480'],r['region_hash'],r['xyxy'],v])
        x=a[k]['target_lpips'];y=b[k]['target_lpips']
        row=(actor,x,y)
        groups['all'].append(row)
        if v is None:groups['unknown_speed'].append(row)
        elif v>=speed:
            groups['motion'].append(row)
            groups['motion/'+cam].append(row)
            if cam==side:
                name='paired' if (actor,t,front) in support else 'unpaired'
                groups[name].append(row)
                groups[name+'/'+str(actor)].append(row)
            else:name=None
            if name!='unpaired':groups['motion_rest'].append(row)
        else:groups['slow'].append(row)
    def aggregate(rows):
        actors=defaultdict(list)
        for who,x,y in rows:actors[who].append(x-y)
        n=len(rows)
        diff=[x-y for _,x,y in rows]
        return dict(n=n,actors=len(actors),wins=sum(d<0 for d in diff),net=math.fsum(diff),
              positive=math.fsum(max(d,0) for d in diff),mean=math.fsum(diff)/n if n else None,
              actor_mean=math.fsum(math.fsum(u)/len(u) for u in actors.values())/len(actors) if n else None)
    for name in ('motion','unpaired','paired','motion_rest','unknown_speed'):groups.setdefault(name,[])
    out={key:aggregate(rows) for key,rows in groups.items()}
    all_moving=out['motion'];part=out['unpaired']
    # A signed ratio is unstable around zero. Preserve raw sums and gross share.
    return dict(support_sha256=sha256(json.dumps(seal,separators=(',',':')).encode()).hexdigest(),
        settings=dict(minimum=minimum,speed=speed,front=front,side=side),groups=out,
        net_share=part['net']/all_moving['net'] if abs(all_moving['net'])>1e-10 else None,
        positive_share=part['positive']/all_moving['positive'] if all_moving['positive']>1e-10 else None)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['grid','trial','reference']:ap.add_argument(n,type=Path)
    ap.add_argument('--minimum',type=int,default=128)
    ap.add_argument('--speed',type=float,default=4.)
    ap.add_argument('--front',default='CAM_FRONT')
    ap.add_argument('--side',default='CAM_FRONT_LEFT')
    x=ap.parse_args()
    print(json.dumps(evaluate(*[json.loads(f.read_bytes()) for f in (x.grid,x.trial,x.reference)],
        x.minimum,x.speed,x.front,x.side),allow_nan=False,sort_keys=True))
