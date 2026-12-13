"""Segment selection, native 35K recomposition, and measurement without ReCam."""
from itertools import groupby
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from temporal import (OUT, JOB, Q, SOURCE, REPLAY, PROBE, JOBS, assets, export, q, v,
                      features, aligned, coordinates, premultiplied)
sys.path.insert(0, str(OUT.parent / 'raw103_gpu_20261212'))
from remote_cpu_audit import composer, render, processed, load

ROWS = q.read(OUT/'screen.json')
assert len(ROWS)==199
NATIVE = {i:v.rgba(assets(i)/'native_a20_rgba.png') for i in range(57,199)}
ROOTS = {'baseline':SOURCE, 'hard':OUT/'hard', 'soft':OUT/'soft_evaluation'}
BOX = (348,312,471,368)


def risk(feat):
    return feat['bright']>.18 or feat['gap']>.78


def mae(im1, im2):
    return float(np.abs(im1.astype(float)-im2.astype(float)).mean())


def fixed(rgb):
    x0,y0,x1,y1=BOX
    return processed(rgb)[y0:y1,x0:x1]


def body_crop(im, raw):
    # Resample each frame to its own lamp coordinate system.
    lamps = np.array(ROWS[raw]['lamps'])
    x0, y0 = lamps.mean(0)
    span = np.ptp(lamps[:,0])
    x = x0 + np.linspace(-.59,.59,96)*span
    y = np.interp(x,lamps[:,0],lamps[:,1])[None,:] + np.linspace(.02,.52,40)[:,None]*span
    coords = (y, np.broadcast_to(x, y.shape))
    return np.stack([map_coordinates(layer, coords, order=1) for layer in im.transpose(2,0,1)],axis=-1)


def measure_consensus(raw, images):
    samples = np.stack([body_crop(premultiplied(image),raw) for image in images])
    distance = np.abs(samples[:,None]-samples[None,:]).mean(axis=(2,3,4))
    return distance.mean(axis=1)


def pick_segments():
    segments=[]
    for state, group in groupby(ROWS,key=lambda r:r['risk']):
        if not state:
            continue
        seq=list(group)
        ids=[s['raw'] for s in seq]
        common=sorted(set.intersection(*(set(r['candidates']) for r in seq)))
        item=dict(raws=ids,candidates=common,selected=None)
        segments.append(item)
        if len(common)<3 or min(common)>=min(ids) or max(common)<=max(ids):
            item['reason']='insufficient_two_sided_anchors'
            continue
        valid={}
        for candidate in common:
            try:
                valid[candidate] = [aligned(NATIVE[i],candidate) for i in ids]
            except ValueError:
                continue
        if len(valid)<3 or min(valid)>=min(ids) or max(valid)<=max(ids):
            item['reason']='insufficient_reliable_registrations'
            continue
        distances = [measure_consensus(i,[frames[t] for frames in valid.values()]) for t,i in enumerate(ids)]
        scores = np.mean(distances,axis=0)
        anchor = list(valid)[int(np.argmin(scores))]
        item.update(valid=list(valid), distance=scores.tolist())
        predicted = []
        for i, transformed in zip(ids, valid[anchor]):
            source = NATIVE[i] if ROWS[i]['preserve_upper'] else v.rgba(export(i)/'a20.png')
            result, report = v.keep_source_upper(source,transformed)
            assert report['max_rgba_error_protected_upper']==0
            feat = features(result,NATIVE[i])
            if risk(feat) or feat['tires']<.65:
                break
            predicted.append(result)
        if len(predicted)!=len(ids):
            item['reason']='residual_risk_or_tire_loss'
            continue
        item['selected']=anchor
        for i,image in zip(ids,predicted):
            folder=ROOTS['hard']/f'{i:03}'
            folder.mkdir(exist_ok=True, parents=True)
            Image.fromarray(image).save(folder/'a20.png')
    return segments


def recompose(p,raw,actor,mode):
    original=export(raw)
    native=Q/f'layers/{raw:03}'
    proof=q.read(original/'provenance.json')
    assert q.sha(native/'layers_float32.npz')==proof['source_layers_sha256']
    bg=SOURCE/f'groups/C/02_background/raw{raw:03}.png'
    assert q.sha(bg)==proof['prediction_sha256']['static']
    delta=p.road.aligned_delta(load(bg,'RGB'),load(assets(raw)/'static_model.png','RGB'),(480,320))
    static=p.road.rgb8(native/'static.png').astype('f8')/255.
    with np.load(native/'layers_float32.npz',allow_pickle=False) as data:
        z=dict(data)
    old=NATIVE[raw]
    pub=v.rgba(original/'a20.png')
    baseline,_=render(p,z,native,pub,old,static,delta)
    assert np.array_equal(baseline,load(original/'delete_a9.png','RGB'))
    assert q.sha(original/'delete_a9.png')==proof['output_sha256']['delete_a9.png']
    output,_=render(p,z,native,actor,old,static,delta)
    union=(pub[:,:,3]>0) | (actor[:,:,3]>0) | (old[:,:,3]>0)
    changed=np.any(baseline!=output,axis=2)
    assert not changed[~union].any()
    dest=ROOTS[mode]/f'{raw:03}'
    dest.mkdir(exist_ok=True,parents=True)
    Image.fromarray(actor).save(dest/'a20.png')
    Image.fromarray(output).save(dest/'delete_a9.png')
    feat=features(actor,old)
    return dict(raw=raw, baseline_exact=True, changed=int(changed.sum()), outside_union=0, features=feat,
                residual_risk=risk(feat), composite_sha256=q.sha(dest/'delete_a9.png'))


def image_of(mode,raw,changed):
    folder=ROOTS[mode]/f'{raw:03}' if raw in changed else export(raw)
    return load(folder/'delete_a9.png','RGB')


def evaluate_pairs(mode,changed):
    metrics=[]
    last=None
    for i in range(57,199):
        im=image_of(mode,i,changed)
        aligned_patch=body_crop(im,i)
        region=fixed(im)
        if last is not None:
            metrics.append(dict(raw=i, fixed=mae(region,last[0]), aligned=mae(aligned_patch,last[1]),
                                touched=i in changed or i-1 in changed))
        last=(region,aligned_patch)
    return metrics


def hard_eval():
    segments=pick_segments()
    q.write(OUT/'segments.json',segments)
    _,p=composer()
    outputs=[]
    for segment in segments:
        if segment['selected'] is None:
            continue
        print('SEGMENT',segment['raws'],'from',segment['selected'],flush=True)
        for raw in segment['raws']:
            actor=v.rgba(ROOTS['hard']/f'{raw:03}/a20.png')
            outputs.append(recompose(p,raw,actor,'hard'))
    changed=[r['raw'] for r in outputs]
    before=evaluate_pairs('baseline',[])
    after=evaluate_pairs('hard',changed)
    q.write(OUT/'hard.json',dict(outputs=outputs,segments=segments,before=before,after=after))
    print('HARD_DONE',len(outputs),flush=True)


def soft_eval():
    gpu=q.read(OUT/'gpu_state.json')
    assert gpu['status']=='complete'
    _,p=composer()
    alt=OUT/'registered_against_native'
    outputs=[]
    for raw in sorted(PROBE):
        for key in ('native_a20_rgba.png','original_object_postprocess.json','input_mapping.json','a20_model.png'):
            q.link(assets(raw)/key,alt/f'assets/{raw:03}'/key)
        job=JOBS[raw]
        q.link(REPLAY/job['output'],alt/job['output'])
        try:
            actor, reg=q.register(alt,raw)
        except ValueError as exc:
            outputs.append(dict(raw=raw,rejected=str(exc)))
            continue
        info=recompose(p,raw,actor,'soft')
        info.update(registration_error=reg['registration']['fit_after_px'])
        outputs.append(info)
        print('SOFT_RESULT',raw,info['residual_risk'],round(info['features']['bright'],3),round(info['features']['gap'],3),flush=True)
    edited=[r['raw'] for r in outputs if 'rejected' not in r]
    after=evaluate_pairs('soft',edited)
    q.write(OUT/'soft.json',dict(outputs=outputs,after=after, gpu=gpu))


if __name__=='__main__':
    if sys.argv[1:]==['--soft']:
        soft_eval()
    else:
        hard_eval()
