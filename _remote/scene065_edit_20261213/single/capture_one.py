"""Raw-time queries. Verify every held-out variable against the original 35K camera."""
from pathlib import Path
import argparse,hashlib,json,time,sys
from native import Native,gpu
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
CAMS=('front_left','front','front_right')
CASES=['a7_delete','a9_speed','ego_right_1']
def read(p):return json.loads(p.read_bytes())
def save(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_suffix('.part')
    temp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')
    temp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sig(im):return hashlib.sha256(im.tobytes()).hexdigest()
def dump(path,image):
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():Image.fromarray(image).save(path,compress_level=2)
    with Image.open(path) as im: assert np.array_equal(np.asarray(im),image),str(path)
    return sha(path)
def show(tag,owner,alpha):
    mask=(owner==tag)&(alpha>.15)
    y,x=np.where(mask)
    return dict(n=int(len(x)),box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if x.size else None)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('cases',nargs='+',choices=CASES)
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    root=args.out.resolve()
    plan=ROOT/'speed.json'
    speed=read(plan)['rows'] if set(args.cases)-{'a7_delete'} else None
    pins={n:sha(ROOT/n) for n in ('native.py','capture_one.py','../gpu_backend.py','../registry.json','../candidates.json')}
    if speed:pins['speed.json']=sha(plan)
    registry=read(ROOT.parent/'registry.json')['aliases']
    assert registry['a7']['tag']==8 and registry['a9']['tag']==10
    n=Native()
    sequence=[0,20,50,70,103,119,150,198] if args.probe else list(range(199))
    for case in args.cases:
        for cam in (1,0,2):
            rows=[]
            folder=root/case/CAMS[cam]
            binding=dict(case=case,camera=CAMS[cam],checkpoint=n.checkpoint,pins=pins,probe=args.probe)
            meta=folder/'binding.json'
            if meta.exists():assert read(meta)==binding
            else:save(meta,binding)
            for i in sequence:
                key=f'raw{i:03}'
                entry=folder/key
                b=n.render(i,cam)
                tags=(8,10,21)
                catalog={str(k):show(k,b['owner'],b['alpha']) for k in tags}
                if speed:assert speed[i]['raw']==i
                kw={'actor':'a7','remove':True} if case=='a7_delete' else (
                    {'actor':'a9','move':speed[i]['a9_delta_map_m']} if case=='a9_speed'
                    else {'shift':speed[i]['ego_right_map_m']})
                layers=(case=='a7_delete' and (catalog['8']['n']>0 or args.probe)) or (case=='a9_speed' and cam==1 and i in (0,10,20,40,70,103,119,198))
                x=n.render(i,cam,**kw,layers=layers)
                assert np.array_equal(x['K'],b['K']) and x['timestamp']==b['timestamp']
                assert np.allclose(x['T_map_camera'][:3,3]-b['T_map_camera'][:3,3],kw.get('shift',[0,0,0]),rtol=0,atol=1.e-8)
                assert np.array_equal(x['T_map_camera'][:3,:3],b['T_map_camera'][:3,:3])
                if case=='a7_delete':assert not np.any(x['owner']==8)
                if case=='ego_right_1':assert abs(np.linalg.norm(kw['shift'])-1)<1.e-5
                if i in [0,20,70,103,150,198]:assert n.check(i,cam)==0
                changes=np.any(b['rgb']!=x['rgb'],axis=2)
                files={k+'.png':dump(entry/(k+'.png'),v) for k,v in {'base':b['rgb'],'native':x['rgb'],
                      'owner':x['owner'],'base_owner':b['owner']}.items()}
                if layers:
                    files['static.png']=dump(entry/'static.png',gpu._display(x['static_rgb']))
                    path=entry/'layers.npz'
                    maps={k:x[k] for k in ('static_alpha','static_visible','rgb_linear','depth','alpha')}
                    if not path.exists():np.savez_compressed(path,**maps)
                    with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in maps.items())
                    files[path.name]=sha(path)
                t=dict(raw=i,edit=kw,exposure=x['timestamp'],gold_error=b['gold_max_error'],rgb=sig(x['rgb']),
                       base=sig(b['rgb']),source=catalog,target={str(k):show(k,x['owner'],x['alpha']) for k in tags},
                       camera=x['T_map_camera'].tolist(),K=x['K'].tolist(),changed=int(changes.sum()),files=files,
                       shadow_effect=int(np.count_nonzero(b['shadow']!=x['shadow'])),closure=x.get('closure_error'))
                if (entry/'receipt.json').exists():assert read(entry/'receipt.json')==t
                else:save(entry/'receipt.json',t)
                rows.append(t)
                if args.probe or i%20==0:print(case,CAMS[cam],i,'a7',catalog['8'],'diff',t['changed'],flush=True)
            assert len(rows)==len(sequence) and len({r['base'] for r in rows})>1
            save(folder/'complete.json',dict(binding,rows=rows,training=0))
            print('VERIFIED',case,CAMS[cam],len(rows),sum(r['source']['8']['n'] for r in rows),flush=True)
if __name__=='__main__':main()
