"""Recheck initial person state, held-out projections and review code on the target host."""
import argparse
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

SRC=Path(__file__).resolve().parents[1]
JOB=SRC.with_name(SRC.name+'_lean')
sys.path.insert(0,str(JOB))
from core import spec
import cpu_check
import evaluation


def module(name,path):
    entry=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(entry)
    entry.loader.exec_module(m)
    return m


def delta(x,y,at='',diff=None):
    if diff is None:
        diff=[]
    assert type(x) is type(y),at
    if isinstance(x,dict):
        assert x.keys()==y.keys(),at
        for k in x:
            delta(x[k],y[k],at+'/'+k,diff)
    elif isinstance(x,list):
        assert len(x)==len(y),at
        for i,(a,b) in enumerate(zip(x,y)):
            delta(a,b,at+'/'+str(i),diff)
    elif x!=y:
        assert isinstance(x,float) and at.startswith('/frames/') and at.endswith(('/p90','/median')),at
        assert abs(x-y)<1e-5,(at,x,y)
        diff.append((abs(x-y),at))
    return diff


def run(folder):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and spec.ROOT==JOB
    assert Path(evaluation.__file__).parent==JOB/'evaluation'
    assert Path(cpu_check.__file__).parent==JOB
    assert spec.sha(SRC/'check_shapes.py')=='050015ec75a11937cd8de5a7d46f4de0b63ee012e4403596b77039782724f2e5'
    test=Path('/root/HypoRender/_remote')/SRC.name/'evaluation/test_eval.py'
    assert spec.sha(test)=='e66fa5b79482a532e6fc2e4d58edaf2990bc152620571bc395781e255fab41ff'
    (folder/'checks').mkdir()
    for d in ('initial','observations'):
        (folder/d).symlink_to(JOB/d,target_is_directory=True)
    shapes=module('check_shapes',SRC/'check_shapes.py')
    # All inputs are from the isolated job. Redirect receipts only.
    cpu_check.ROOT=shapes.ROOT=folder
    cpu_check.run()
    shapes.run()
    suite=unittest.defaultTestLoader.loadTestsFromModule(module('evaluation.test_eval',test))
    tests=unittest.TextTestRunner().run(suite)
    assert tests.wasSuccessful() and tests.testsRun==7
    info=dict(binding=spec.verify(),tests_passed=tests.testsRun)
    for name in ('cpu','shapes'):
        path=Path('checks')/(name+'.json')
        v=json.loads((folder/path).read_bytes())
        old=json.loads((SRC/path).read_bytes())
        assert v['binding']==info['binding']
        for k in ['binding','peak_rss_kib']:
            v.pop(k,None)
            old.pop(k,None)
        if name=='cpu':
            assert v==old and not v['optimizer_updates'] and not v['gpu_launches']
            info['cpu_exact_except_binding_and_rss']=True
            info['points']=v['one_sweep_points']
            info['modes']=v['render_modes']
            info['translation_error_m']=v['translation_error_m']
        else:
            errors=delta(old,v)
            info.update(changed_quantiles=len(errors),max_abs_diff_px=max(errors,default=(0,''))[0],
                        pooled_px=v['pooled_px'],measured=v['measured'],holdout=v['holdout'])
        # Keep the original proof on repeat checks. Never overwrite a run or its inputs.
        if not (JOB/path).exists():
            with (JOB/path).open('xb') as f:
                f.write((folder/path).read_bytes())
        prior=json.loads((JOB/path).read_bytes())
        assert prior.pop('binding')==info['binding']
        prior.pop('peak_rss_kib',None)
        delta(prior,v)
    with (folder/'repeat.json').open('x') as f:
        json.dump(info,f,indent=2,allow_nan=False)


if __name__=='__main__':
    if sys.flags.optimize:
        raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder.resolve())
