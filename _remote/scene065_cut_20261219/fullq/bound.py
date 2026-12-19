"""Frozen a17 cut-in pilot. The two alternatives differ only by the PE rewriting stage."""
from pathlib import Path
import sys
import numpy as np
import cv2
from PIL import Image

D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'qlook'))
import a17 as q

RAWS=(45,60,75,95)
PROMPT=('Restore only the visible portion of the dark metallic blue-gray sedan in image one. '
        'Preserve the exact silhouette, size, rear viewing angle, orientation and position. '
        'Use image two only for the same vehicle’s paint, rear window and other visible details. '
        'If the vehicle is cropped by the bottom edge preserve the crop exactly, do not reveal the missing parts. '
        'Preserve the plain neutral gray background. No legible text, road, shadows, pedestrians or other objects.')

def canvas(rgb,mask):
    y,x=np.where(mask)
    assert len(x)>100
    m=int(np.ceil(max((x.max()-x.min()+1)/3,(y.max()-y.min()+1)/2)*1.23/2))*2
    h,w=mask.shape
    assert 2*m<=h and 3*m<=w
    a=int(np.clip((x.min()+x.max()+1)//2-3*m//2,0,w-3*m))
    b=int(np.clip((y.min()+y.max()+1)//2-m,0,h-2*m))
    box=[a,b,a+3*m,b+2*m]
    assert mask[b:b+2*m,a:a+3*m].sum()==mask.sum()
    frame=np.where(mask[...,None],rgb,127).astype('uint8')
    return np.array(Image.fromarray(frame).crop(box).resize(q.DIMS,Image.Resampling.LANCZOS)),box

def prepare(folder):
    plan,model,receipt=q.trial.config('turbo','pair01')
    assert plan['checkpoint_sha256']==q.MODEL and plan['seed']==42 and plan['num_inference_steps']==8
    assert plan['history_disabled'] and not plan['compose_after_prediction']
    tid=q.read(q.M/'candidates.json')['aliases']['a17']
    tag=q.read(q.W/'hugsim_alignment_20261206/data/actor_mapping.json')['track_to_owner'][tid]
    assert tag==18
    ref,reference=q.reference(tag)
    fixed=folder/'a17_fixed.png'
    q.png(fixed,ref)
    plan.update(references={'a17':fixed.name},jobs=[])
    plan['model_recipe']['input_source']='Visible a17 body in the synchronized 35K view on neutral gray'
    for i in RAWS:
        stem='raw%03d'%i
        record=J/'work/diff115/L1'/stem/'sensor.json'
        sensor=q.read(record)
        assert sensor['ok'] and sensor['raw']==i and sensor['checkpoint']==q.MODEL and not sensor['diffusion']
        for key,v in sensor['views'].items():
            with np.load(D/'masks'/stem/(key+'.npz'),allow_pickle=False) as arr:
                for k in ('owner','depth','rgb'):
                    assert q.digest(arr[k])==v[('native_rgb' if k=='rgb' else k)+'_sha256']
                assert (arr['owner']==tag).sum()==v['owner_px']['a17']
                if key=='front':
                    mask=arr['owner']==tag
                else:
                    assert v['owner_px']['a17']==0,'Unexpected second visible view'
        v=sensor['views']['front']
        src=Path(v['path'])
        rgb=q.load_image(src)
        assert src.parent==record.parent and q.sha(src)==v['sha256'] and q.digest(rgb)==v['rgb_sha256']
        img,crop=canvas(rgb,mask)
        alpha=np.rint(255*np.minimum(1.,cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)/2.)).astype('uint8')
        primary=folder/(stem+'.png')
        q.png(primary,img)
        q.png(folder/(stem+'_support.png'),alpha)
        proof=folder/(stem+'.json')
        q.save(proof,dict(source=str(src),source_sha256=q.sha(src),receipt=str(record),receipt_sha256=q.sha(record),
                          reference=reference,crop=crop,mask_sha256=q.digest(alpha),clipped=bool(mask[-1].any()),
                          owner_pixels={k:o['owner_px']['a17'] for k,o in sensor['views'].items()}))
        binding=dict(camera='front',fixed_reference_sha256=q.sha(fixed),input_sha256=q.sha(primary),proof=q.sha(proof))
        prompt=PROMPT
        if folder.name=='pe':
            pefile=D/'prompts'/(stem+'.json')
            pe=q.read(pefile)
            assert pe['inputs']==[q.sha(primary),q.sha(fixed)] and pe['request']==PROMPT and pe['raw']==i
            prompt=pe['answer']['rewritten_prompt']
            binding['pe_sha256']=q.sha(pefile)
        plan['jobs'].append(dict(group='C',window='a17'+stem,raw=i,layer='a17',primary=primary.name,
                                 prompt=prompt,output='groups/C/a17/'+stem+'.png',bypass=None,new_source_binding=binding))
    q.save(folder/'manifest.json',plan)
    print('prepared',folder,RAWS)

def finish(folder):
    prepare(folder)
    plan=q.read(folder/'manifest.json')
    out=[]
    for j in plan['jobs']:
        raw=j['raw']
        stem='raw%03d'%raw
        rec=q.read(folder/(stem+'.json'))
        src=Path(rec['source'])
        assert q.sha(src)==rec['source_sha256']
        rgb=q.load_image(src)
        pred=folder/j['output']
        result=q.read(pred.with_suffix('.json'))
        assert result['status']=='prediction_complete' and result['job']==j
        assert result['num_steps']==8 and len(result['timesteps'])==8 and result['effective_call']['seed']==42
        assert np.allclose(result['timesteps'],np.asarray(q.trial.SIGMAS)*1000,atol=.001,rtol=0)
        assert result['runtime']['sample_sigmas']==q.trial.SIGMAS
        x,y,u,v=rec['crop']
        with Image.open(folder/(stem+'_support.png')) as m:
            weights=np.array(m)
        assert q.digest(weights)==rec['mask_sha256']
        with Image.open(pred) as im:
            assert im.size==q.DIMS
            crop=np.array(im.convert('RGB').resize((u-x,v-y),Image.Resampling.LANCZOS))
        region=np.s_[y:v,x:u]
        foreground,quality=q.foreground(crop,weights[region]>0)
        a=(weights[region]/255.*foreground)[...,None]
        front=rgb.copy()
        if quality['accepted']:
            front[region]=np.rint((1-a)*front[region]+a*crop).clip(0,255).astype('uint8')
        changed=(rgb!=front).any(axis=2)
        assert not changed[weights==0].any()
        dest=folder/'completed'/stem/'front.png'
        q.png(dest,front)
        out.append(dict(raw=raw,shape=quality,clipped=rec['clipped'],owner_pixels=rec['owner_pixels'],
                        path=str(dest),source_sha256=q.sha(src),sha256=q.sha(dest),rgb_sha256=q.digest(front),
                        prediction_sha256=q.sha(pred),changed_px=int(changed.sum()),applied=bool(changed.any()),
                        outside_changes=0,seconds=result['seconds'],peak_reserved_gib=result['peak_reserved_gib'],
                        prompt=j['prompt'],binding=j['new_source_binding'],reference_raw=10,steps=result['num_steps']))
        print(stem,quality,changed.sum(),flush=True)
    q.save(folder/'summary.json',dict(source='work/diff115/L1',actor='a17',experiment=folder.name,
           checkpoint=q.MODEL,source_code_sha256=q.sha(Path(__file__)),seed=42,model=plan['model_recipe']['model'],
           revision=plan['model_recipe']['revision'],outputs=out,applied=sum(r['applied'] for r in out)))

if __name__=='__main__':
    action,case=sys.argv[1:]
    assert case in ('fixed','pe')
    {'prepare':prepare,'finish':finish}[action](D/case)

