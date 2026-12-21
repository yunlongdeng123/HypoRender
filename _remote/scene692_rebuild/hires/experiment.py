"""Three matched 5K continuations of the same 35K state, and direct high-resolution scoring."""
import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from views import HERE, SETS, evaluate, render, view
from density import Density
from network import Bank, loss
from train import atomic, digest, draw, restore, write
from launch import manifest

ROOT = HERE.parent
SOURCE = ROOT / 'continuation/35000/final.pt'
SOURCE_SHA = '82228025d8edbe05f5903fa4293ca11967e80c1387a63bafb6b019121a482c87'
OUTPUT = HERE / 'output'
GROUPS = ('base', 'low', 'high', 'dense')
BUDGET = 5000


def read(path):
    return json.loads(path.read_bytes())


def check_inputs():
    import hashlib
    info = read(SOURCE.with_suffix('.json'))
    assert digest(SOURCE) == info['sha'] == SOURCE_SHA
    assert info['binding'] == manifest()['binding'] and info['step'] == 35000
    assert read(SOURCE.parent / 'archive.json')['verified']
    data = read(HERE / 'data.json')
    assert data['script_sha256'] == digest(HERE / 'highres_data.py')
    samples = data['samples']
    assert sorted(r['n'] for r in samples) == list(range(198))
    for row in samples:
        n = row['n']
        split = 'holdout' if n % 5 == 4 else 'train'
        path = HERE/'prepared'/split/f'{n:03d}.npz'
        assert row['split'] == split and path.stat().st_size == row['bytes'] and digest(path) == row['packet']
    modules = ['highres_data.py','data.json','experiment.py','views.py','density.py']
    cfg = dict(source=info, files={s:digest(HERE/s) for s in modules}, budget=BUDGET)
    cfg['binding'] = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    return cfg


def save(path, model, opt, ctrl, group, binding, rows):
    step = ctrl.last
    data = dict(group=group, binding=binding, step=step, model=model.state_dict(),
                optimizer=opt.state_dict(), density=ctrl.state_dict(model), rows=rows,
                rng=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
    atomic(path, data)
    write(path.with_suffix('.json'), dict(group=group, binding=binding, step=step,
                sha=digest(path), source=SOURCE_SHA, bytes=path.stat().st_size))


def open_model(group, binding, resume=None):
    model = Bank().cuda()
    opt = model.optimizer()
    ctrl = Density(model, enabled=group=='dense')
    if resume is None:
        meta = read(SOURCE.with_suffix('.json'))
        assert meta['sha'] == SOURCE_SHA
        step, _ = restore(SOURCE, model, opt, meta['binding'], 'formal')
        assert step == 35000
        return model, opt, ctrl, []
    meta = read(resume.with_suffix('.json'))
    assert meta['sha'] == digest(resume) and meta['binding'] == binding and meta['group'] == group
    state = torch.load(resume, map_location='cpu', weights_only=False)
    assert state['binding'] == binding and state['group'] == group
    ctrl.load_state_dict(state['density'], model, opt)
    model.load_state_dict(state['model'], strict=True)
    opt.load_state_dict(state['optimizer'])
    random.setstate(state['rng'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])
    assert ctrl.last == meta['step'] == len(state['rows']) == state['step']
    return model, opt, ctrl, state['rows']


def update(model, opt, ctrl, group, i):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    raw, cam = draw(35000+i)
    sample = view(raw, cam, low=group=='low')
    opt.zero_grad(set_to_none=True)
    start.record()
    pred, screen, radii = render(model, sample, need_gradient=ctrl.enabled)
    bg, subject, hits = loss(model, sample, pred)
    actor = list(model.person.parameters())
    grads = None
    if subject is not None:
        grads = torch.autograd.grad(subject, actor, retain_graph=True)
    bg.backward()
    if ctrl.enabled:
        ctrl.observe(screen.grad, radii)
    for j, p in enumerate(actor):
        p.grad = None if grads is None else grads[j]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
    opt.step()
    event = ctrl.step(model, opt, i)
    end.record()
    end.synchronize()
    row = dict(step=i,raw=raw,camera=cam,background=float(bg.detach()),norm=float(norm),hits=hits,
               person=float(subject.detach()) if subject is not None else None,
               cuda_ms=start.elapsed_time(end),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    if event is not None:
        assert event['added'] > 0
        row['growth'] = event
    json.dumps(row,allow_nan=False)
    return row


def log_state(out, group, segment, rows, model, binding):
    write(out/'progress.json', dict(group=group,binding=binding,stage=segment, steps=len(rows),
        static=model.n, gpu_s=sum(x['cuda_ms'] for x in rows)/1000,
        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(group,segment,len(rows),model.n,flush=True)


def smoke_round(path, binding, first, remaining):
    path.mkdir()
    model,opt,ctrl,rows = open_model('dense',binding)
    probe = path/'probe.pt'
    if first:
        evaluate(model,path,'four',images=False)
        evaluate(model,path,'clip',images=False)
    for i in range(1, BUDGET+1):
        rows.append(update(model,opt,ctrl,'dense',i))
        if i%200 == 0:
            log_state(path,'dense','smoke',rows,model,binding)
        if first and i == 412:
            save(probe,model,opt,ctrl,'dense',binding,rows)
        if first and i == 424:
            reference = rows[412:]
            del model,opt,ctrl
            model,opt,ctrl,rows = open_model('dense',binding,probe)
            error = 0.
            for target in reference:
                row = update(model,opt,ctrl,'dense',target['step'])
                assert (target['raw'],target['camera']) == (row['raw'],row['camera'])
                error = max(error,*[abs((target[k] or 0)-(row[k] or 0)) for k in ('background','person')])
                rows.append(row)
            assert error < .002
            write(path/'cold.json',dict(at=412,repeated=12,max_loss_delta=error,
                split_static=model.n, capture=read(probe.with_suffix('.json'))))
        if i >= 477 and i % 20 == 0 and sum(r['cuda_ms'] for r in rows)/1000 >= remaining:
            break
    growth = [x['growth'] for x in rows if 'growth' in x]
    assert growth and model.n > 524960
    evaluate(model,path,'handoff',images=False)
    if first:
        evaluate(model,path,'four',images=False)
        evaluate(model,path,'clip',images=False)
    report = dict(steps=len(rows),seconds=sum(r['cuda_ms'] for r in rows)/1000,
                  growth=growth,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  cold=read(path/'cold.json') if first else None)
    write(path/'done.json',report)
    return report


def smoke(binding):
    probe = OUTPUT/'engineering'
    probe.mkdir(exist_ok=True)
    steps, seconds, reports = 0, 0., []
    while seconds < 600:
        report = smoke_round(probe/str(time.time_ns()),binding,not reports,600-seconds)
        reports.append(report)
        steps += report['steps']
        seconds += report['seconds']
        gc.collect()
        torch.cuda.empty_cache()
    for group in ['high','low']:
        model,opt,ctrl,_ = open_model(group,binding)
        check = update(model,opt,ctrl,group,1)
        assert ctrl.last == 1 and check['cuda_ms'] > 0
        del model,opt,ctrl
    write(OUTPUT/'passed.json',dict(binding=binding,source=SOURCE_SHA,rounds=reports,
        seconds=seconds,steps=steps,replay_updates=12,control_probes=2,next='base'))


def train(group, binding, folder):
    resumes = []
    for name in ['rolling_0.pt','rolling_1.pt','final.pt']:
        path = folder/name
        meta = path.with_suffix('.json')
        if path.is_file() and meta.is_file():
            r = read(meta)
            assert r['binding'] == binding and r['group'] == group
            if digest(path) == r['sha']:
                resumes.append((r['step'],path))
    model,opt,ctrl,rows = open_model(group,binding,max(resumes)[1] if resumes else None)
    if group == 'base':
        return model,rows
    for i in range(ctrl.last+1,BUDGET+1):
        row = update(model,opt,ctrl,group,i)
        rows.append(row)
        if i%200 == 0:
            save(folder/f'rolling_{i//200%2}.pt',model,opt,ctrl,group,binding,rows)
            log_state(folder,group,'training',rows,model,binding)
    assert all((r['raw'],r['camera']) == draw(35000+n) and r['raw']%5!=4
               for n,r in enumerate(rows,1))
    assert len(rows) == BUDGET
    save(folder/'final.pt',model,opt,ctrl,group,binding,rows)
    write(folder/'training.json',dict(steps=len(rows),growth=[x['growth'] for x in rows if 'growth' in x],
          cuda_seconds=sum(r['cuda_ms'] for r in rows)/1000,peak_mib=max(x['peak_mib'] for x in rows),
          person_steps=sum(x['person'] is not None for x in rows)))
    del model,opt,ctrl
    model,_,_,rows = open_model(group,binding,folder/'final.pt')
    return model,rows


def formal(group, binding):
    folder = OUTPUT/group
    folder.mkdir(exist_ok=True)
    if (folder/'ready.json').exists():
        card=read(folder/'ready.json')
        assert card['binding']==binding
        assert all(digest(folder/k)==v for k,v in card['files'].items())
        return
    model,rows = train(group,binding,folder)
    for label in SETS:
        log_state(folder,group,label,rows,model,binding)
        data = evaluate(model,folder,label)
        assert len(data) == 3*len(SETS[label])
    paths = [folder/(k+'.json') for k in SETS] + list(folder.glob('*.png'))
    if group != 'base':
        paths.extend([folder/'training.json',folder/'final.json',folder/'final.pt'])
    assert len(list(folder.glob('*.png'))) == 24
    write(folder/'ready.json',dict(binding=binding,source=SOURCE_SHA,group=group,
        step=35000+len(rows),updates=len(rows),static=model.n,rigid=int(len(model.index)),
        actor=int(len(model.person.rest)),sha=SOURCE_SHA if group=='base' else digest(folder/'final.pt'),
        files={p.name:digest(p) for p in paths}))
    print('complete',group,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['verify','smoke',*GROUPS])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    config=check_inputs()
    if args.stage=='verify':
        write(OUTPUT/'plan.json',config)
        print('verified',config['binding'])
    else:
        assert __debug__ and config==read(OUTPUT/'plan.json') and torch.cuda.is_available()
        key=config['binding']
        if args.stage=='smoke':
            smoke(key)
        else:
            passed=read(OUTPUT/'passed.json')
            assert passed['binding']==key and passed['seconds']>=600
            formal(args.stage,key)
