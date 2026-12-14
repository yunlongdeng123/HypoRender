"""Small paired probe of the fixed-reference editor in canonical lamp coordinates."""
from copy import deepcopy
from pathlib import Path
import fcntl
import os
import subprocess
import time
import traceback

import numpy as np
from PIL import Image

from temporal import OUT, JOB, q, v, MANIFEST, JOBS, SOURCE, assets, features
from evaluate import ROOTS, NATIVE, risk, composer, recompose, body_crop, fixed, mae

FRAMES = (101,102,57,64,71,100,103)
CANONICAL = OUT/'canonical_inputs'
ROOTS['canonical']=OUT/'canonical'
REFERENCE = q.read(SOURCE/'exports/C/056/provenance.json')['actor']['registration']['input_lamps']
TARGET = np.array(REFERENCE)
assert q.read(assets(56)/'input_mapping.json')['branch']=='roi'


def prepare():
    m=deepcopy(MANIFEST)
    m.update(jobs=[],frame_ids=sorted(FRAMES),task_id='canonical_A20_probe')
    ref=m['references']['a20']
    q.link(SOURCE/ref,CANONICAL/ref)
    for raw in FRAMES:
        job=deepcopy(JOBS[raw])
        lamps,_=v.landmarks(NATIVE[raw])
        scale=float(np.ptp(TARGET[:,0])/np.ptp(lamps[:,0]))
        shift=TARGET.mean(0)-scale*lamps.mean(0)
        path=CANONICAL/job['primary']
        path.parent.mkdir(exist_ok=True,parents=True)
        # Use an associated-alpha Lanczos resize with a floating-point source box.
        origin=(-shift-.5)/scale+.5
        box=np.concatenate([origin,origin+np.array([480.,320.])/scale])
        original=Image.fromarray(NATIVE[raw])
        b=original.getchannel('A').getbbox()
        assert b[0]>=box[0] and b[1]>=box[1] and b[2]<=box[2] and b[3]<=box[3],(raw,b,box)
        image=original.resize((480,320),Image.Resampling.LANCZOS,box=tuple(box))
        if path.exists():
            assert np.array_equal(np.array(image),v.rgba(path))
        else:
            image.save(path)
        job['diagnostic_transform']=dict(scale=scale,shift=shift.tolist(),box=box.tolist(),source_raw_lamps=lamps.tolist(),
            target_lamps=REFERENCE,original_primary_sha256=q.sha(SOURCE/job['primary']))
        job['new_source_binding']['primary_sha256']=q.sha(path)
        assert q.sha(CANONICAL/ref)==job['new_source_binding']['fixed_reference_sha256']
        m['jobs'].append(job)
    if (CANONICAL/'manifest.json').exists():
        assert q.read(CANONICAL/'manifest.json')==m
    else:
        q.write(CANONICAL/'manifest.json',m)
    print('READY',FRAMES,flush=True)
    return m


def infer():
    deadline=time.monotonic()+1500
    while time.monotonic()<deadline:
        state=q.read(OUT/'gpu_state.json')['status']
        if state=='complete':
            break
        if state=='failed':
            raise RuntimeError('primary GPU test requires recovery')
        time.sleep(4)
    else:
        raise TimeoutError('First pilot not complete')
    model='/root/autodl-tmp/models/Qwen/Qwen-Image-2.1'
    cmd=[q.PY,'-Bu','-m','motion_proj.worldsim_v9.reference_inference','--run',str(CANONICAL),
         '--group','C','--limit',str(len(FRAMES)),'--model',model,'--model-receipt',model+'/download_receipt_20261201.json','--cap-gib','27']
    with (JOB/'queue/gpu.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        assert not active.strip(),('busy',active)
        subprocess.run(cmd,env=q.environment(),check=True,timeout=1300,pass_fds=(lock.fileno(),))


def score(manifest):
    _,p=composer()
    outputs=[]
    views={}
    for job in manifest['jobs']:
        raw=job['raw']
        pred=CANONICAL/job['output']
        information=q.read(pred.with_suffix('.json'))
        official=q.read((SOURCE/job['output']).with_suffix('.json'))['effective_call']
        actual=information['effective_call']
        for key in ('prompt','seed','sampling','ordered_images','num_inference_steps','model_recipe'):
            assert actual[key]==official[key],key
        assert actual['actual_image_metadata'][1]==official['actual_image_metadata'][1]
        item=dict(raw=raw, seconds=information['seconds'], peak_gib=information['peak_reserved_gib'],
                  transform=job['diagnostic_transform'], output_sha256=q.sha(pred))
        outputs.append(item)
        try:
            cutout,matte=v.cutout(v.rgba(pred))
            ref=v.rgba(CANONICAL/job['primary'])
            gain,offset,fit=v.fit(ref,cutout,keep_native_upper=True)
            scale=item['transform']['scale']
            shift=np.array(item['transform']['shift'])
            aligned=v.warp(cutout,gain/scale,(offset-shift)/scale)
            actor,upper=v.keep_source_upper(NATIVE[raw],aligned)
            assert upper['max_rgba_error_protected_upper']==0
        except ValueError as exc:
            item['rejected']=str(exc)
            continue
        item.update(recompose(p,raw,actor,'canonical'))
        item['fit_after_native_px']=fit['fit_after_px']/scale
        item['roof_rejected']=fit.get('generated_roof_rejected',False)
        im=np.array(Image.open(ROOTS['canonical']/f'{raw:03}/delete_a9.png'))
        views[raw]=(fixed(im),body_crop(im,raw))
        preview=OUT/'canonical'/f'canonical_{raw:03}.png'
        Image.fromarray(im).crop((175,158,300,256)).save(preview)
        item['preview']=dict(name=preview.name,sha256=q.sha(preview),bytes=preview.stat().st_size)
        print('RESULT',raw, item['residual_risk'],item['features'],flush=True)
    pairs=[dict(raw=i,fixed=mae(views[i-1][0],views[i][0]),aligned=mae(views[i-1][1],views[i][1]))
           for i in sorted(views) if i-1 in views]
    q.write(OUT/'canonical.json',dict(outputs=outputs,pairs=pairs,reference_raw=56,original_checkpoint=q.EXPECTED,
        fixed_reference=q.sha(CANONICAL/manifest['references']['a20']),seed=manifest['seed'],steps=manifest['num_inference_steps'],
        source_sha256=q.sha(Path(__file__))))
    print('CANONICAL_COMPLETE',flush=True)


if __name__=='__main__':
    try:
        schema=prepare()
        infer()
        score(schema)
    except Exception:
        print(traceback.format_exc(),flush=True)
        raise
