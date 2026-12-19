"""Causal a17 vehicle-only Qwen Turbo probe, using existing live sensor observations.
No privileged future image. Any rejection keeps the selected native/clean observation.
"""
from pathlib import Path
from hashlib import sha256
import io
import json
import sys

import cv2
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
J=HERE.parent
W=J.parent
SENSOR=J/'sensor'
M=W/'scene065_edit_20261213/metric'
P=M/'progressive'
AB=W/'qwen_turbo_ab_20261215'
S=W/'S1_front3_vehicle_box_only_20261210'
sys.path[:0]=[str(P),str(AB)]
from lateral_qwen_vehicle import foreground
import trial

MODEL='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
DIMS=(576,384)
PROMPT=('Restore only the dark metallic blue-gray four-door sedan shown from behind in image one. '
        'Keep its exact silhouette, apparent size, rear viewing angle, orientation and position. '
        'Use image two only for the appearance of the same vehicle. Preserve both red tail lights, '
        'the rear windshield and the dark paint. No legible text on the plate. Preserve the uniform '
        'neutral gray background. Do not add a street, shadows, cars, lights, people or objects.')

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def digest(im):
    return sha256(np.ascontiguousarray(im).tobytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def store(path,data):
    if path.exists():
        assert path.is_file() and not path.is_symlink() and path.read_bytes()==data,path
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            f.write(data)

def save(path,obj):
    store(path,(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n').encode())

def png(path,im):
    b=io.BytesIO()
    Image.fromarray(im).save(b,'PNG')
    store(path,b.getvalue())

def load_image(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))

def vehicle_canvas(rgb,mask):
    y,x=np.where(mask)
    assert len(x)>100,'Too little visible a17 area'
    u=(x.min()+x.max()+1)//2
    v=(y.min()+y.max()+1)//2
    m=int(np.ceil(max((x.max()-x.min()+1)/3,(y.max()-y.min()+1)/2)*1.23/2))*2
    rect=[int(u-3*m//2),int(v-m),int(u+3*m//2),int(v+m)]
    assert 0<=rect[0]<rect[2]<=rgb.shape[1] and 0<=rect[1]<rect[3]<=rgb.shape[0],'Partial visibility'
    canvas=np.where(mask[...,None],rgb,127).astype('uint8')
    return np.array(Image.fromarray(canvas).crop(rect).resize(DIMS,Image.Resampling.LANCZOS)),rect

def reference(tag):
    # Fixed pre-intervention reference. Only requests >= raw010 may use it.
    config=read(S/'config_C.json')
    source=Path(config['front3_views'])
    assert sha(source)==config['front3_views_sha256']
    v=next(v for v in read(source) if v['raw']==10 and v['camera']=='CAM_FRONT')
    for name in ('image','instance'):
        assert sha(Path(v[name]))==v['input_sha256'][name]
    base=SENSOR/'clean_probe/raw010/native/sensor.json'
    record=read(base)
    assert record['edited']==[] and record['checkpoint']==MODEL and record['raw']==10
    target=record['views']['front']
    with np.load(SENSOR/'masks/raw010/front.npz',allow_pickle=False) as f:
        owner=f['owner']
    assert digest(owner)==target['owner_sha256']
    with Image.open(v['instance']) as im:
        labels=np.array(im)
    mask=(labels==tag)&(owner==tag)
    frame=load_image(v['image'])
    ref,box=vehicle_canvas(frame,mask)
    return ref,dict(reference_raw=10,reference_camera='front',visible_px=int(mask.sum()),crop=box,
                    mask_sha256=digest(mask),image_sha256=sha(Path(v['image'])),
                    annotation_sha256=sha(Path(v['instance'])),original_render_receipt=sha(base))

def current(record,mask_file,tag):
    sensor=read(record)
    assert sensor['raw']>=10 and sensor['checkpoint']==MODEL and sensor['ok'] and not sensor['diffusion']
    view=sensor['views']['front']
    source=Path(view['path'])
    assert source.parent==record.parent and sha(source)==view['sha256']
    rgb=load_image(source)
    assert digest(rgb)==view['rgb_sha256']
    with np.load(mask_file,allow_pickle=False) as f:
        owner=f['owner']
    assert digest(owner)==view['owner_sha256'] and view['owner_px']['a17']==int((owner==tag).sum())
    mask=owner==tag
    frame,rect=vehicle_canvas(rgb,mask)
    weights=np.minimum(1.,cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)/2.)
    weights=np.rint(weights*255).astype('uint8')
    assert not weights[~mask].any()
    return frame,weights,dict(raw=sensor['raw'],camera='front',crop=rect,visible=int(mask.sum()),
                             source=str(source),receipt=str(record),receipt_sha256=sha(record),
                             source_sha256=sha(source),owner_sha256=digest(owner),
                             kind='visible_35k_owner_neutral_canvas',mask_sha256=digest(weights))

def prepare(folder,records):
    assert sha(AB/'trial.py')=='3d19b9990bf1515ba6f9fd74da330b945c27ea4335538bfeb6bfd16c7e039284'
    assert sha(P/'tri_qwen_kernel.py')=='1ec68f400aa340ae4c985186a9e3189acb1d0c13c2260c08e193c7ef3b6a2150'
    assert sha(P/'lateral_qwen_vehicle.py')=='b76c16f88f6659f017f84c8c13c01817e3d6b861c381ad15f2a1e7ac4ab2707d'
    plan,model,receipt=trial.config('turbo','pair01')
    assert plan['checkpoint_sha256']==MODEL and plan['num_inference_steps']==8
    assert plan['history_disabled'] and not plan['compose_after_prediction'] and plan['seed']==42
    assets=read(receipt)['files']
    assert all((model/a['file']).stat().st_size==a['bytes'] for a in assets)
    track=read(M/'candidates.json')['aliases']['a17']
    tag=read(W/'hugsim_alignment_20261206/data/actor_mapping.json')['track_to_owner'][track]
    assert tag==18
    if records is None:
        jobs=[(SENSOR/'clean_probe'/('raw%03d'%i)/'sensor.json',
               SENSOR/'masks'/('raw%03d'%i)/'front.npz') for i in (10,28,35,45)]
    else:
        jobs=[(Path(a['sensor']),Path(a['mask'])) for a in read(records)]
    assert jobs and all(record.is_absolute() and J in record.resolve().parents and
                        mask.is_absolute() and J in mask.resolve().parents for record,mask in jobs)
    ref,reference_meta=reference(tag)
    refpath=folder/'a17_fixed.png'
    png(refpath,ref)
    plan['references']={'a17':refpath.name}
    plan['jobs']=[]
    plan['model_recipe']['input_source']='Visible target owner on neutral background, before vehicle diffusion'
    seen=set()
    for record,mask in jobs:
        primary,weights,proof=current(record,mask,tag)
        raw=proof['raw']
        assert raw not in seen
        seen.add(raw)
        stem='raw%03d'%raw
        img=folder/(stem+'.png')
        w=folder/(stem+'_support.png')
        proofpath=folder/(stem+'.json')
        png(img,primary);png(w,weights)
        save(proofpath,dict(**proof,reference=reference_meta))
        plan['jobs'].append(dict(group='C',window='a17'+stem,raw=raw,layer='a17',primary=img.name,
                                 prompt=PROMPT,output='groups/C/a17/'+stem+'.png',bypass=None,
                                 new_source_binding=dict(camera='front',fixed_reference_sha256=sha(refpath),
                                                         input_sha256=sha(img),proof=sha(proofpath))))
    save(folder/'manifest.json',plan)
    save(folder/'source.json',dict(model_revision=read(receipt)['revision'],receipt_sha256=sha(receipt),
                                    model_files_stat_checked=len(assets),weights_readback=False,
                                    code_sha256=sha(Path(__file__)),fixed_reference=reference_meta,
                                    actors=['a17'],camera='front',raws=sorted(seen),canvas=DIMS))
    print('prepared',folder,sorted(seen))

def finish(folder):
    plan=read(folder/'manifest.json')
    assert read(folder/'source.json')['code_sha256']==sha(Path(__file__))
    out=[]
    for job in plan['jobs']:
        raw=job['raw']
        stem='raw%03d'%raw
        binding=job['new_source_binding']
        f=folder/(stem+'.json')
        assert sha(f)==binding['proof']
        proof=read(f)
        assert sha(Path(proof['receipt']))==proof['receipt_sha256']
        assert sha(Path(proof['source']))==proof['source_sha256']
        assert sha(folder/job['primary'])==binding['input_sha256']
        assert sha(folder/plan['references']['a17'])==binding['fixed_reference_sha256']
        pred=folder/job['output']
        r=read(pred.with_suffix('.json'))
        assert r['job']==job and r['status']=='prediction_complete' and r['num_steps']==8
        assert r['effective_call']['seed']==42 and r['runtime']['sample_sigmas']==trial.SIGMAS
        assert max(abs(t-1000*s) for t,s in zip(r['timesteps'],trial.SIGMAS,strict=True))<.001
        before=load_image(Path(proof['source']))
        with Image.open(folder/(stem+'_support.png')) as m:
            weights=np.array(m)
        assert digest(weights)==proof['mask_sha256']
        with Image.open(pred) as im:
            x,y,u,v=proof['crop']
            assert im.size==DIMS
            crop=np.array(im.convert('RGB').resize((u-x,v-y),Image.Resampling.LANCZOS))
        region=np.s_[y:v,x:u]
        target=weights[region]>0
        layer,check=foreground(crop,target)
        alpha=(weights[region].astype(float)/255*layer)[...,None]
        result=before.copy()
        if check['accepted']:
            result[region]=np.rint(before[region]*(1-alpha)+crop*alpha).clip(0,255).astype('uint8')
        changed=(result!=before).any(axis=2)
        assert not changed[weights==0].any()
        dst=folder/'completed'/stem/'front.png'
        png(dst,result)
        out.append(dict(raw=raw,path=str(dst),sha256=sha(dst),rgb_sha256=digest(result),
                        generated_prediction_sha256=sha(pred),shape=check,
                        applied=bool(changed.any()),outside_changes=0,changed_px=int(changed.sum()),
                        seconds=r['seconds'],reference_raw=10,steps=r['num_steps']))
    save(folder/'summary.json',dict(outputs=out,applied=sum(r['applied'] for r in out)))
    print('applied',sum(r['applied'] for r in out),'/',len(out))

if __name__=='__main__':
    folder=(HERE/sys.argv[2]).resolve()
    assert folder.parent==HERE
    if sys.argv[1]=='prepare':
        prepare(folder,Path(sys.argv[3]) if len(sys.argv)>3 else None)
    elif sys.argv[1]=='finish':
        finish(folder)
    else:
        raise ValueError('expected prepare or finish')
