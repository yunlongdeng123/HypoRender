"""Synthetic validation is sandboxed in preview/. It never creates a trainable teacher cache."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import online_cache as oc


def run(folder):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
        raise RuntimeError("Run on CPU, with Python assertions enabled")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='test_', dir=folder))
    cache = root/'cache'
    records = []
    def rejected(label, fn, kinds=(oc.Invalid,)):
        try:
            fn()
        except kinds as exc:
            records.append([label, type(exc).__name__])
        else:
            raise AssertionError('must refuse '+label)

    def h(x):
        return oc.fingerprint(x.encode())
    def spec(step):
        rgb = np.full((4,6,3), 40 if step == oc.FIRST else 215, np.uint8)
        target = root/f'{step}.png'
        Image.fromarray(rgb).save(target)
        part = root/f'{step}.npz'
        masks = {k:np.full((4,6), k not in ('edit', 'vehicle'), bool) for k in oc.FIELDS}
        masks['static'][0,0] = False
        masks['visible'][0,1] = False
        masks['reliable'][0,2] = False
        masks['vehicle'][0,3] = True
        masks['accepted'][0,4] = False
        np.savez(part, **masks)
        return dict(step=step, origin='synthetic_test', edited=[], seed=7,
                    student_sha256=h(str(step)), teacher_sha256=h('teacher'), world_sha256=h('world'),
                    samples=[dict(raw=78, index=0, camera='CAM_FRONT', input_raws=[76,77,78,80],
                                  pose_sha256=h('calibration'), reference_sha256=h('observed RGB'),
                                  target=str(target), masks=str(part))])
    assert all(oc.due(t) == z for t,z in [(34999,False),(35000,True),(35001,False),(37999,False),(38000,True)])
    pre = spec(5000)
    rejected('before 35K',lambda:oc.publish(cache, dict(pre, origin='real')))
    demo = oc.publish(root/'probe',pre,True)
    assert oc.restore(root/'probe',demo,5000,dry_run=True)['step']==5000
    a,b = spec(35000),spec(38000)
    rejected('synthetic in production',lambda:oc.publish(cache,a))
    rejected('single camera in production',lambda:oc.publish(cache,dict(a,origin='real')))
    tri = dict(a,origin='real',samples=[dict(a['samples'][0],camera=k) for k in oc.CAMERAS])
    rejected('missing checkpoint sidecar',lambda:oc.publish(cache,tri))
    proxy = root/'student.pt'
    proxy.write_bytes(b'unit-test, not a checkpoint')
    Path(str(proxy)+'.json').write_bytes(oc.encode(dict(
        status='COMPLETE_STATE_SAVED',step=5000,sha256=oc.sha(proxy),bytes=proxy.stat().st_size)))
    wrong = dict(tri,student_file=str(proxy),student_sha256=oc.sha(proxy))
    rejected('5K declared as 35K',lambda:oc.publish(cache,wrong))
    rejected('holdout anchor',lambda:oc.publish(cache,dict(a, samples=[
        dict(a['samples'][0],raw=79,input_raws=[79])]),True))
    rejected('held context frame',lambda:oc.publish(cache,dict(a, samples=[
        dict(a['samples'][0],input_raws=[78,79])]),True))
    rejected('edited world',lambda:oc.publish(cache,dict(a,edited=['a3']),True))
    rejected('edited camera',lambda:oc.publish(cache,dict(a,samples=[
        dict(a['samples'][0],edited=['a3'])]),True))
    rejected('off cadence',lambda:oc.publish(cache,dict(a,step=35001),True))
    rejected('tampered teacher',lambda:oc.publish(cache,dict(a,teacher_file=b['samples'][0]['target']),True))
    rejected('tampered pose',lambda:oc.publish(cache,dict(a,samples=[
        dict(a['samples'][0],pose_file=b['samples'][0]['target'])]),True))
    rejected('duplicated view',lambda:oc.publish(cache,dict(a,samples=a['samples']*2),True))
    mp = dict(np.load(a['samples'][0]['masks']))
    for key in ('static','edit'):
        mask = root/(key+'.npz')
        np.savez(mask, **{**mp,key:np.full((4,6),key=='edit',bool)})
        rejected('invalid '+key+' partition',lambda:oc.publish(cache,dict(a,samples=[
            dict(a['samples'][0],masks=str(mask))]),True))
    assert not (cache/'preview/latest.json').exists()
    plan = root/'spec.json'
    plan.write_bytes(oc.encode(a))
    exe = [sys.executable,'-B',str(Path(oc.__file__).resolve())]
    first = json.loads(subprocess.check_output(exe+['publish','--root',str(cache),'--spec',str(plan),'--dry-run']))
    assert first==oc.publish(cache,a,True)
    rejected('absent tri-view review',lambda:oc._audit({'dry_run':False},{}))
    denial=root/'reject.json'
    denial.write_bytes(oc.encode(dict(batch_sha256=oc.fingerprint(oc.encode({'dry_run':False})),
        approved=False,cameras=list(oc.CAMERAS))))
    rejected('negative tri-view review',lambda:oc._audit({'dry_run':False},dict(review_file=str(denial))))
    rejected('preview in production',lambda:oc.restore(cache,first,35000))
    rejected('dry-run gradient applied as trainable',lambda:oc.consume(cache,first,35000,0,None,None,
        raw=78,camera='CAM_FRONT',index=0,pose_sha256=h('calibration')))
    rejected('same step changed seed',lambda:oc.publish(cache,dict(a,seed=3),True))
    rejected('stale student',lambda:oc.publish(cache,dict(b,student_sha256=a['student_sha256']),True))
    rejected('world changed',lambda:oc.publish(cache,dict(b,world_sha256=h('world2')),True))
    rejected('skipped refresh',lambda:oc.publish(cache,dict(b,step=41000),True))
    rejected('expired generation',lambda:oc.restore(cache,first,38000,dry_run=True))
    rejected('future generation',lambda:oc.restore(cache,first,34999,dry_run=True))
    rejected('forged receipt',lambda:oc.restore(cache,dict(first,manifest_sha256=h('tampered')),35000,dry_run=True))
    checkpoint = root/'receipt.json'
    checkpoint.write_bytes(oc.encode(first))
    m1 = oc.restore(cache,first,37999,dry_run=True)
    saved = json.loads(subprocess.check_output(exe+['restore','--root',str(cache),
                       '--receipt',str(checkpoint),'--step','37999','--dry-run']))
    assert m1 == saved
    replace = os.replace
    def crash(a,b):
        if Path(b).name=='latest.json':
            raise OSError('simulated interruption after writing new version')
        return replace(a,b)
    with patch('online_cache.os.replace', crash):
        rejected('interrupted refresh',lambda:oc.publish(cache,b,True),(OSError,))
    assert oc.restore(cache,first,37999,dry_run=True) == m1
    def grad(receipt, step):
        target,mask = oc.load_sample(cache,receipt,step,0,dry_run=True)
        target.requires_grad_(True)
        x=torch.full_like(target,.3,requires_grad=True)
        y=torch.full_like(target,.2,requires_grad=True)
        geometry=torch.ones_like(target,requires_grad=True)
        pred=(x+y)*geometry
        appearance={'static._features_dc':x, 'static._features_rest':y}
        loss,g,n=oc.gradient(pred,target,mask,appearance)
        assert n==19 and not loss.requires_grad and set(g)==set(appearance)
        expected=torch.zeros_like(target)
        expected[:,oc._eligible(mask)]=(1 if step==35000 else -1)/(3*n)
        for z in g.values():
            torch.testing.assert_close(z,expected,rtol=0,atol=2e-8)
        assert all(p.grad is None for p in (geometry,x,y,target))
        rejected('geometry allowlist',lambda:oc.gradient(pred,target,mask,{'static._xyz':geometry}))
        rejected('invalid colors',lambda:oc.gradient(pred*float('nan'),target,mask,appearance))
        pred.mean().backward()
        assert geometry.grad is not None and target.grad is None
        return dict(step=step,n=n,loss=float(loss),dc_grad_sum=float(g['static._features_dc'].sum()))
    g1=grad(first,35000)
    second=oc.publish(cache,b,True)
    m2=oc.restore(cache,second,38000,dry_run=True)
    assert m2['previous_manifest_sha256']==first['manifest_sha256']
    rejected('stale pre-refresh receipt',lambda:oc.restore(cache,first,37999,dry_run=True))
    rejected('old cache consumption',lambda:oc.load_sample(cache,first,37999,0,dry_run=True))
    g2=grad(second,38000)
    p=cache/'preview'/second['manifest_sha256']/'000000.png'
    old=p.read_bytes()
    p.write_bytes(b'corruption')
    rejected('target digest',lambda:oc.load_sample(cache,second,38001,0,dry_run=True))
    rejected('corrupt restart',lambda:oc.restore(cache,second,38001,dry_run=True))
    p.write_bytes(old)
    assert oc.restore(cache,second,38001,dry_run=True)==m2
    assert not (cache/'training/latest.json').exists()
    result=dict(status='passed',dry_run=True,synthetic=True,production_activations=0,
                executable=sys.version.split()[0],torch=str(torch.__version__),
                sources={Path(k).name:oc.sha(k) for k in (oc.__file__, __file__)},
                generation_receipts=[first,second],gradients=[g1,g2],refusals=records,
                directory=str(root),checkpoint_replay=True,interruption_replay=True)
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--work',required=True)
    run(cli.parse_args().work)

