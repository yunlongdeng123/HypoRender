"""Freeze the a17 cut-in observations. No model loads for inventory or the four saved masks."""
from pathlib import Path
import sys, hashlib, json, os, tempfile
import numpy as np
from PIL import Image

D=Path(__file__).resolve().parent
J=D.parent
F=J/'fullq'
E='work/diff115/L1'
BASE=J/E
MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
PROBE=[45,60,75,95]
STAGES=dict(probe=PROBE,short=list(range(67,84)),episode=list(range(10,99)))
def need(value,why):
    if not value: raise ValueError(why)
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(p):
    return json.loads(Path(p).read_bytes())
def save(p,data,mutable=False):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    buf=(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    if not mutable and p.exists():
        need(p.read_bytes()==buf,'stale receipt '+str(p))
        return
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(buf)
    os.replace(f.name,p)
def stem(i): return 'raw%03d'%i
def maskpath(i,k='front'): return F/'masks'/stem(i)/(k+'.npz')
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def observation(i):
    src=BASE/stem(i)
    sensor=src/'sensor.json'
    r=read(sensor)
    need(r['raw']==i and r['ok'] and not r['diffusion'] and r['checkpoint']==MODEL,'observation')
    need(set(r['views'])=={'front_left','front','front_right'},'rig')
    for k,v in r['views'].items():
        img=src/(k+'.png')
        need(Path(v['path'])==img and sha(img)==v['sha256'],f'{i} {k} image')
        need((v['owner_px']['a17']>0)==(k=='front'),'changed visibility, audit all cameras')
    return r
def validate(i,k,z,view):
    for a,b in [('depth','depth'),('rgb','native_rgb'),('owner','owner')]:
        need(digest(z[a])==view[b+'_sha256'],f'{i} {k} {a}')
    need((z['owner']==18).sum()==view['owner_px']['a17'],'owner')
def masks(stage,render=False):
    ctx=None
    for i in STAGES[stage]:
        s=observation(i)
        for k,v in s['views'].items():
            p=maskpath(i,k)
            if not p.exists() and render:
                if ctx is None:
                    sys.path.insert(0,str(J/'sensor'))
                    import probe_masks as pm
                    ctx=pm.s.init()
                z=pm.layers(ctx,dict(raw=i,actors=s['actors']),k)
                validate(i,k,z,v)
                p.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
                    np.savez(f,**z)
                os.replace(f.name,p)
            with np.load(p,allow_pickle=False) as z: validate(i,k,z,v)
        print('mask checked',i,flush=True)
def inventory():
    rows=[]
    for i in STAGES['episode']:
        s=observation(i)
        v=s['views']['front']
        available=[]
        for k,view in s['views'].items():
            if maskpath(i,k).exists():
                with np.load(maskpath(i,k),allow_pickle=False) as z: validate(i,k,z,view)
                available.append(k)
        rows.append(dict(raw=i,sensor_sha256=sha(BASE/stem(i)/'sensor.json'),timestamp_us=s['timestamp_us'],
                   image_sha256=v['sha256'],owner_px=v['owner_px']['a17'],box=v['owner_boxes']['a17'],
                   clipped=v['owner_boxes']['a17'][-1]==320,edited='a17' in s['edited'],
                   mask_cameras=len(available),decision=i%5==0 and i<=95,terminal=i==98))
    need(all(b['timestamp_us']>a['timestamp_us'] for a,b in zip(rows,rows[1:])),'clock')
    need(all(r['edited']==(r['raw']>10) for r in rows),'episode changed')
    save(D/'inventory.json',dict(episode=E,checkpoint=MODEL,side_a17_pixels=0,records=rows,
          stages=STAGES,rendered_views=3*len(rows),masks_ready=sum(x['mask_cameras']==3 for x in rows)),True)
    print(len(rows),'bound, masks',sum(x['mask_cameras']==3 for x in rows),'first touching bottom',next(r['raw'] for r in rows if r['clipped']))
if __name__=='__main__':
    if len(sys.argv)==1: inventory()
    else: masks(sys.argv[1],sys.argv[2:]==['--render'])
