"""Same image scale as canonical, crop centered only on the current image's alpha bbox."""
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

import canonical as c
from temporal import OUT, SOURCE, q, v
from evaluate import NATIVE, ROOTS, recompose, composer, fixed, body_crop, mae

CONTROL=OUT/'matched_inputs'
ROOTS['matched']=OUT/'matched'


def prepare():
    base=q.read(OUT/'canonical_inputs/manifest.json')
    control=deepcopy(base)
    control['task_id']='matched_magnification_current_alpha_box'
    ref=control['references']['a20']
    q.link(SOURCE/ref,CONTROL/ref)
    for j in control['jobs']:
        raw=j['raw']
        scale=j['diagnostic_transform']['scale']
        im=Image.fromarray(NATIVE[raw])
        x0,y0,x1,y1=im.getchannel('A').getbbox()
        center=np.array([x0+x1,y0+y1])*.5
        extent=np.array([240.,160.])/scale
        box=np.concatenate([center-extent,center+extent])
        assert box[0]<=x0 and box[1]<=y0 and box[2]>=x1 and box[3]>=y1
        target=CONTROL/j['primary']
        target.parent.mkdir(exist_ok=True,parents=True)
        crop=im.resize((480,320),Image.Resampling.LANCZOS,box=tuple(box))
        if target.is_file():
            assert np.array_equal(v.rgba(target),np.array(crop))
        else:
            crop.save(target)
        shift=(.5-box[:2])*scale-.5
        j['diagnostic_transform']=dict(scale=scale,shift=shift.tolist(),box=box.tolist(),center_alpha_bbox=center.tolist(),
              original_primary_sha256=q.sha(SOURCE/j['primary']))
        j['new_source_binding']['primary_sha256']=q.sha(target)
    if (CONTROL/'manifest.json').exists():
        assert q.read(CONTROL/'manifest.json')==control
    else:
        q.write(CONTROL/'manifest.json',control)
    return control


def wait_ready():
    deadline=time.monotonic()+1250
    while not (OUT/'canonical.json').exists():
        pid=q.read(OUT/'canonical_launch.json')['pid']
        if not (Path('/proc')/str(pid)).exists() or time.monotonic()>deadline:
            raise RuntimeError('Canonical worker unavailable')
        time.sleep(4)


def evaluate(schema):
    _,p=composer()
    observed={}
    results=[]
    reference=q.read(OUT/'canonical.json')
    for j in schema['jobs']:
        raw=j['raw']
        path=CONTROL/j['output']
        record=q.read(path.with_suffix('.json'))
        actual=record['effective_call']
        base=q.read((SOURCE/j['output']).with_suffix('.json'))['effective_call']
        for field in ('prompt','seed','sampling','ordered_images','num_inference_steps','model_recipe'):
            assert actual[field]==base[field]
        assert actual['actual_image_metadata'][1]==base['actual_image_metadata'][1]
        params=j['diagnostic_transform']
        pair=next(r for r in reference['outputs'] if r['raw']==raw)
        assert params['scale']==pair['transform']['scale']
        item=dict(raw=raw,transform=params,output_sha256=q.sha(path),seconds=record['seconds'])
        results.append(item)
        try:
            cutout,_=v.cutout(v.rgba(path))
            gain,off,fit=v.fit(v.rgba(CONTROL/j['primary']),cutout,keep_native_upper=True)
            adjusted=v.warp(cutout,gain/params['scale'],(off-np.array(params['shift']))/params['scale'])
            actor,protection=v.keep_source_upper(NATIVE[raw],adjusted)
            assert protection['max_rgba_error_protected_upper']==0
        except ValueError as exc:
            item['rejected']=str(exc)
            continue
        item.update(recompose(p,raw,actor,'matched'))
        item.update(fit_after_native_px=fit['fit_after_px']/params['scale'],roof_rejected=fit.get('generated_roof_rejected',False))
        frame=Image.open(ROOTS['matched']/f'{raw:03}/delete_a9.png')
        preview=ROOTS['matched']/f'matched_{raw:03}.png'
        frame.crop((175,158,300,256)).save(preview)
        item['preview']=dict(name=preview.name,sha256=q.sha(preview),bytes=preview.stat().st_size)
        observed[raw]=(fixed(np.array(frame)),body_crop(np.array(frame),raw))
        print('RESULT',raw,item['residual_risk'],flush=True)
    pairs=[dict(raw=i,fixed=mae(observed[i-1][0],observed[i][0]),aligned=mae(observed[i-1][1],observed[i][1]))
           for i in sorted(observed) if i-1 in observed]
    q.write(OUT/'matched.json',dict(original_checkpoint=q.EXPECTED,outputs=results,pairs=pairs,steps=schema['num_inference_steps'],
          seed=schema['seed'],fixed_reference=q.sha(CONTROL/schema['references']['a20']),source_sha256=q.sha(Path(__file__)),
          shared_runner_sha256=q.sha(Path(c.__file__))))
    print('MATCHED_COMPLETE',flush=True)


if __name__=='__main__':
    manifest=prepare()
    print('SCALE_CONTROL_READY',flush=True)
    wait_ready()
    c.CANONICAL=CONTROL
    c.infer()
    evaluate(manifest)
