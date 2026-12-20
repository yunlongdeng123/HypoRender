"""Score raw075 after matched 17-input ReCam experiments. No action or rollout changes."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
from isolated075 import D,J,L,R,U,read,sha,rgb
from summarize_gpu import command

ARMS={'baseline': [],'last':[75],'nine':list(range(67,76))}
TARGET=D/'matched075.json'


def verify_source(arm,item):
    assert arm in ARMS and item['arm']==arm
    p=Path(item['path'])
    assert p.is_absolute() and p==p.resolve() and J in p.parents and sha(p)==item['sha256']
    rc=item['receipt']
    assert isinstance(rc,str) and rc
    if re.fullmatch('[0-9a-f]{64}',rc):
        return rc
    f=Path(rc)
    assert f.is_absolute() and J in f.resolve().parents and f.is_file()
    return sha(f)


def prepare(control):
    sys.path.insert(0,str(R))
    import prefix075
    eligible=prefix075.approved()
    assert isinstance(eligible,dict) and set(eligible)<=set(ARMS)
    arms={}
    for name in ARMS:
        if name not in eligible:continue
        item=eligible[name]
        key=verify_source(name,item)
        pixels=[rgb(i,item) for i in range(0,76,5)]
        assert pixels[:15]==[s['bgr'] for s in control['steps'][:15]]
        arms[name]=dict(item,receipt_sha256=key,pixels=pixels,
                        same_bgr_as_original=pixels[-1]==control['steps'][15]['bgr'])
        print('CPU OK',name,pixels[-1],flush=True)
    if not arms:raise RuntimeError('No approved 17-frame raw075 arms')
    return dict(arms=arms,skipped=[k for k in ARMS if k not in arms],sources=bindings())


def bindings():
    files=[D/'matched075.py',D/'isolated075.py',D/'gpu_recam.json',D/'preflight.json',
           D/'probe.py',D/'summarize_gpu.py',J/'run.py',J/'world.py',L/'rollout.json',
           U/'serve.py',U/'pose101.py',R/'prefix075.py']
    return {str(p.relative_to(J)):sha(p) for p in files}


def delta(base,trial):
    a=base['result'];b=trial['result']
    d=np.asarray(b['plan'])-a['plan']
    disp=np.linalg.norm(d,axis=1)
    return dict(comparison_m=disp.tolist(),first3_max_m=float(max(disp[:3])),
                delta_longitudinal_m=d[:,1].tolist(),delta_accel=trial['first_command']['accel']-base['first_command']['accel'],
                delta_steer=trial['first_command']['steer']-base['first_command']['steer'],
                score_diff_id0=b['id0']['score']-a['id0']['score'] if b['id0'] and a['id0'] else None,
                delta_current_occupied=b['occ']['hit']-a['occ']['hit'])


def evaluate(meta,control):
    import probe as t
    sys.path.insert(0,str(U))
    import serve,pose101,torch
    from audit_pose import rows
    assert bindings()==meta['sources'] and t.scan()==read(D/'preflight.json')['files']
    sc=t.world.Scene()
    seq=read(L/'rollout.json')['states']
    c=dict(ego=seq[75]['actors']['ego'],speed=seq[75]['speed'],dt=seq[76]['time_s']-seq[75]['time_s'],
           accel=seq[74]['applied']['accel'],steer=seq[74]['applied']['steer'])
    orig=control['steps'][15]
    base=dict(result=orig,first_command=command(c,orig['plan']))
    for name in ('accel','steer'):
        assert abs(base['first_command'][name]-seq[75]['applied'][name])<1e-8
    torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
    pose101.activate()
    agent=serve.Agent()
    st=t.install(agent.model.module)
    init=read(L/'driver.json')
    results={}
    for arm,item in meta['arms'].items():
        assert verify_source(arm,item)==item['receipt_sha256']
        reset=agent.reset(init['token'])
        assert all(init[k]==v for k,v in reset.items()) and reset['weight']==t.WEIGHT==control['model']
        exact=[]
        for r,q in rows(sc,L):
            i=q['raw']
            assert i==len(exact)*5 and i<=75
            if i>=60:
                q['views']['front']['path']=item['path'] if i==75 else str(L/f'raw{i:03}/recam.png')
            assert rgb(i,item)==item['pixels'][i//5]
            st.clear();st.update(keep=.35,active=.35)
            out=agent.run(q)
            assert out['bgr_sha256']==item['pixels'][i//5]
            step=t.analyze(sc,r,out,st)
            if i<75 or item['same_bgr_as_original']:
                assert out['tracks']==r['uniad']['tracks'] and step==control['steps'][i//5]
                exact.append(i)
            if i<75:continue
            assert exact==list(range(0,80 if item['same_bgr_as_original'] else 75,5))
            result=dict(intervention=item,qwen_raws=ARMS[arm],exact_history=exact[:15],
                        raw075_reproduced=(75 in exact),result=step,first_command=command(c,step['plan']))
            result['vs_original']=delta(base,result)
            results[arm]=result
            print('scored',arm,step['id0'],step['occ']['hit'],result['first_command'],flush=True)
            break
        assert arm in results
    assert bindings()==meta['sources']
    for name,row in results.items():
        if 'baseline' in results:row['vs_baseline']=delta(results['baseline'],row)
        assert row['intervention']['receipt_sha256']==verify_source(name,row['intervention'])
    report=dict(arms=results,skipped=meta['skipped'],sources=meta['sources'],source_raws=list(range(59,76)),
                latest_source=75,history_17_recam=True,changed_camera='front',changed_policy_ticks=[75],
                single_frame=False,eligible_for_live_use=False,closed_loop=False,applied_actions=0,
                exact_history=list(range(0,75,5)),model=t.WEIGHT,policy_forwards=len(results)*16,
                original=base,control_inputs=c)
    t.write(TARGET,report)


if __name__=='__main__':
    assert __debug__
    control=read(D/'gpu_recam.json')
    assert control['verified_steps']==20 and control['source']==sha(L/'rollout.json')
    assert control['preflight']==sha(D/'preflight.json')
    if sys.argv[1:]==['--internal']:
        evaluate(json.loads(os.environ['MATCHED075']),control)
    else:
        assert sys.argv[1:] in ([],['--gpu'])
        meta=prepare(control)
        if sys.argv[1:]:
            assert not TARGET.exists(), 'Immutable result present'
            env=dict(os.environ,MATCHED075=json.dumps(meta),PYTHONDONTWRITEBYTECODE='1',
                PYTHONPATH=f'{U}/mmdetection3d-1.0.0rc6:{U}/repo',MPLCONFIGDIR=str(D/'mpl'),
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',
                TMPDIR=str(D/'tmp'),NUMBA_CACHE_DIR=str(D/'numba'),XDG_CACHE_HOME=str(D/'cache'))
            exe=str(U/'venv/bin/python')
            os.chdir(U/'repo')
            os.execve(exe,[exe,'-Bu',str(D/'matched075.py'),'--internal'],env)
