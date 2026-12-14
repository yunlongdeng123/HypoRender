"""Offline A20 temporal pilot for S1. Keep the canonical outputs read only."""
from pathlib import Path
from copy import deepcopy
import fcntl
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent
JOB = OUT.parents[1]
Q = JOB / 'qwen'
SOURCE = Q / 'run'
REPLAY = OUT / 'soft'
PROBE = (101, 102, 97, 98, 99, 100, 96, 103, 111, 112, 113)
sys.path.insert(0, str(Q))
import pipeline as q

sys.path.insert(0, str(q.DUAL / 'vehicle'))
v = q.module('vehicle_temporal', q.DUAL / 'vehicle/process.py')
MANIFEST = q.read(SOURCE/'manifest.json')
JOBS = {j['raw']:j for j in MANIFEST['jobs'] if j['layer']=='a20'}
assert MANIFEST['checkpoint_sha256'] == q.EXPECTED
assert MANIFEST['seed'] == 42 and MANIFEST['num_inference_steps'] == 40


def assets(raw):
    return SOURCE / f'assets/{raw:03d}'


def export(raw):
    return SOURCE / f'exports/C/{raw:03d}'


def coordinates(native):
    lamps, _ = v.landmarks(native)
    center = lamps.mean(axis=0)
    scale = np.ptp(lamps[:, 0])
    yy, xx = np.ogrid[:320, :480]
    x = (xx-center[0])/scale
    y = (yy-np.interp(xx, lamps[:,0], lamps[:,1]))/scale
    return x, y, lamps


def features(actor, native):
    u, y, lamps = coordinates(native)
    band = (abs(u)<.44) & (y>.04) & (y<.34)
    gap = (abs(u)<.24) & (y>.33) & (y<.46)
    tires = (abs(u)>.36) & (abs(u)<.5) & (y>.32) & (y<.46)
    alpha = actor[:,:,3]/255.
    bright = (actor[band,:3].mean(-1)>80) & (alpha[band]>.75)
    return dict(bright=float(bright.mean()),gap=float(alpha[gap].mean()),tires=float(alpha[tires].mean()),
                span=float(np.ptp(lamps[:,0])), lamps=lamps.tolist())


def audit(raw):
    job = JOBS[raw]
    p = q.read(export(raw)/'provenance.json')
    assert p['raw']==raw and p['checkpoint_sha256']==q.EXPECTED
    assert not p['old_generated_RGB_reused'] and not p['raw119_anchor_bypass']
    assert q.sha(export(raw)/'a20.png') == p['output_sha256']['a20.png']
    assert q.sha(SOURCE/job['output']) == p['prediction_sha256']['a20']
    assert q.sha(SOURCE/job['primary']) == job['new_source_binding']['primary_sha256']
    src = p['actor']
    row = dict(raw=raw, source=job['source_layer'], native_fallback='registration' not in src,
               preserve_upper=bool(src.get('same_frame_upper_preservation')), risk=False, donor=False)
    if row['native_fallback'] or job['source_layer']!='a20':
        return row
    native = v.rgba(assets(raw)/'native_a20_rgba.png')
    assert np.array_equal(native, v.rgba(SOURCE/job['primary']))
    feat = features(v.rgba(export(raw)/'a20.png'), native)
    fit = src['registration']['fit_after_px']
    row.update(feat,fit=fit, risk=feat['bright']>.18 or feat['gap']>.78,
               donor=feat['bright']<.03 and feat['gap']<.55 and feat['tires']>.65 and fit<1.)
    return row


def candidate_set(rows, raw):
    target = rows[raw]
    pool = [j for j, r in enumerate(rows) if 0<abs(j-raw)<=15 and r['donor']
            and abs(np.log(r['span']/target['span']))<=np.log(1.1)]
    left = [j for j in pool if j<raw][-3:]
    right = [j for j in pool if j>raw][:3]
    if not left or not right or len(left+right)<3:
        return []
    return left+right


def aligned(native, j):
    img = v.rgba(SOURCE/JOBS[j]['output'])
    cut, _ = v.cutout(img)
    scale, offset, check = v.fit(native, cut)
    if check['fit_after_px']>1 or check['heldout_roof_after_px']>3:
        raise ValueError('registration uncertainty')
    return v.warp(cut,scale,offset)


def premultiplied(rgba):
    pixels = rgba.astype('f4')/255
    pixels[...,:3] *= pixels[...,3:]
    return pixels


def mix_prior(native, candidates, strength):
    x, y, _ = coordinates(native)
    # Freeze the original input above the lamps, including both red lenses.
    edge = np.clip((y-.02)/.08,0,1) * np.clip((.68-abs(x))/.12,0,1) * np.clip((.62-y)/.1,0,1)
    weight = strength*edge[:,:,None]
    consensus = np.median(np.stack([premultiplied(a) for a in candidates]),axis=0)
    prior = gaussian_filter(consensus,(1.6,1.6,0))
    sample = premultiplied(native)
    blended = sample*(1-weight)+prior*weight
    alpha = blended[:,:,3:]
    blended[:,:,:3] = np.divide(blended[:,:,:3],alpha,out=np.zeros_like(blended[:,:,:3]),where=alpha>0)
    scaled = np.rint(blended.clip(0,1)*255).astype('uint8')
    scaled[edge==0] = native[edge==0]
    scaled[scaled[...,3]==0] = native[scaled[...,3]==0]
    assert not (scaled[edge==0] != native[edge==0]).any()
    return scaled


def prepare():
    rows = [audit(i) for i in range(199)]
    for row in rows:
        if 'span' in row:
            row['candidates'] = candidate_set(rows, row['raw'])
    q.write(OUT/'screen.json',rows)
    schema = deepcopy(MANIFEST)
    schema.update(jobs=[], frame_ids=sorted(PROBE), task_id='temporal_soft_a20_pilot',
                  diagnostic='offline bidirectional frozen C consensus in first condition', history_disabled=False)
    for raw in PROBE:
        target = deepcopy(JOBS[raw])
        native = v.rgba(SOURCE/target['primary'])
        neighbors = rows[raw]['candidates']
        assert neighbors, (raw, rows[raw])
        pool = []
        for j in neighbors:
            try:
                pool.append((j,aligned(native,j)))
            except ValueError:
                continue
        ids = [i for i,_ in pool]
        assert len(ids)>=3 and min(ids)<raw<max(ids), (raw, ids)
        primary = mix_prior(native,[a for _,a in pool],.25)
        path = REPLAY/target['primary']
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():
            assert np.array_equal(v.rgba(path), primary)
        else:
            Image.fromarray(primary).save(path)
        target['prior'] = dict(donors=ids, strength=.25, sigma=1.6,
                               native_input_sha256=q.sha(SOURCE/target['primary']),
                               changed_pixels=int(np.any(primary!=native,axis=-1).sum()))
        target['new_source_binding']['primary_sha256'] = q.sha(path)
        for key in ('native_a20_rgba.png','original_object_postprocess.json','input_mapping.json'):
            q.link(assets(raw)/key,path.parent/key)
        schema['jobs'].append(target)
        print('soft',raw,ids,flush=True)
    ref = schema['references']['a20']
    q.link(SOURCE/ref,REPLAY/ref)
    assert all(q.sha(REPLAY/ref)==j['new_source_binding']['fixed_reference_sha256'] for j in schema['jobs'])
    if (REPLAY/'manifest.json').exists():
        assert q.read(REPLAY/'manifest.json')==schema
    else:
        q.write(REPLAY/'manifest.json',schema)


def run_gpu():
    model = '/root/autodl-tmp/models/Qwen/Qwen-Image-2.1'
    cmd = [q.PY,'-Bu','-m','motion_proj.worldsim_v9.reference_inference','--run',str(REPLAY),
           '--group','C','--limit',str(len(PROBE)),'--model',model,
           '--model-receipt',model+'/download_receipt_20261201.json','--cap-gib','27']
    with (JOB/'queue/gpu.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        assert not gpu.strip(), ('busy',gpu)
        q.write(OUT/'gpu_state.json', dict(status='sampling',pid=os.getpid(),time=time.time(),raws=list(PROBE)))
        subprocess.run(cmd,env=q.environment(),timeout=2100,pass_fds=(lock.fileno(),),check=True)
    result = []
    for raw in PROBE:
        path = REPLAY / JOBS[raw]['output']
        info = q.read(path.with_suffix('.json'))
        call = info['effective_call']
        orig = q.read((SOURCE / JOBS[raw]['output']).with_suffix('.json'))['effective_call']
        for key in ('seed','num_inference_steps','sampling','ordered_images','prompt','model_recipe'):
            assert call[key]==orig[key],key
        assert info['num_steps']==40 and call['actual_image_metadata'][1]==orig['actual_image_metadata'][1]
        result.append(dict(raw=raw,sha256=q.sha(path),seconds=info['seconds'],peak_gib=info['peak_reserved_gib'],
                           prior=info['job']['prior']))
    q.write(OUT/'gpu_state.json',dict(status='complete',calls=result,updated=time.time(),model_sha=q.EXPECTED))


if __name__=='__main__':
    try:
        prepare()
        run_gpu()
    except Exception as exc:
        q.write(OUT/'gpu_state.json',dict(status='failed',error=repr(exc),at=time.time()))
        raise
