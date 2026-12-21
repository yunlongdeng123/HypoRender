"""Paired replay of accepted scene-692 observations. The outer dispatcher owns the GPU lock."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from drive_sensor import (ARMS, DENSE, E, HI, MODELS, OUT, ROOT, TIMES, generated, index, object_hash,
                          prepare, read, require, sha, write)
from drive_score import evaluation_context, summary, trial

CODE=['drive692.py','drive_sensor.py','drive_policy.py','drive_score.py','drive_probe.py']
SHARED=['policy.py','score.py','observation.py','clocks.json','prepare.py','sparsedrive/model_runtime.py']
STEERING={'duration':3.,'Hz':2,'waypoints':6,'warmup':2,'command':2,'sequence':TIMES}
ACCEPT=ROOT/'acceptance.json'


def executable(model):
    p=Path((E/model/'python.txt').read_text().strip())
    require(p.is_file() and os.access(p,os.X_OK),'missing model interpreter')
    return str(p)


def env(gpu):
    return dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                CUDA_VISIBLE_DEVICES='0' if gpu else '', MALLOC_ARENA_MAX='2')


def sources():
    return dict(code={f:sha(ROOT/f) for f in CODE},
                shared={f:sha(E/f) for f in SHARED},
                adapters={m:sha(E/m/'adapter.py') for m in MODELS},
                executables={m:executable(m) for m in MODELS},
                hires=sha(HI/'data.json'),steering=STEERING,checkpoint=DENSE)


def check():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    prepare()
    data=read(OUT/'sensors.json')
    config=sources()
    parser={}
    weights={}
    for m in MODELS:
        subprocess.run([executable(m),'-Bu','drive_policy.py',m,'parser'],cwd=ROOT,env=env(False),
                       check=True,timeout=300)
        path=OUT/(m+'_parser.json')
        parser[m]=read(path)
        require(parser[m]['adapter']==config['adapters'][m] and parser[m]['parser_only'],'parser receipt')
        weights[m]=parser[m]['weights_sha256']
    for n,a,b in zip(TIMES,*(parser[m]['inputs'] for m in MODELS)):
        require(a['raw']==b['raw']==n and a['state_sha256']==b['state_sha256'] and
                a['input_sha256']==b['input_sha256'],'policy input consistency')
    context=evaluation_context()
    require(len(context)==31 and not any(x[0]['log']['contact_s'] is not None for x in context.values()),
            'historical clipping or contact')
    test=dict(steps=[{},{}]+[dict(raw=n,xy=x[3],detections={'pedestrians':[]}) for n,x in context.items()])
    require(trial(test,context)['log_ade_m']==0,'metric consistency')
    receipt=dict(verified=True,contract=config,weights=weights,sensors=sha(OUT/'sensors.json'),
                 parsers={m:sha(OUT/(m+'_parser.json')) for m in MODELS},
                 shapes={m:parser[m]['model_input'] for m in MODELS},
                 samples=39,decisions=37,scored=31,matched_cameras=594,
                 existing_packets=data['existing_packets'],projection_discrepancy=data['pose_error'],
                 history_input_agreement=True,source='measured 960x640 after shutter correction',
                 generated_input=False,policy_forward=False,closed_loop=False)
    write(OUT/'check.json',receipt)
    print('drive check',sha(OUT/'check.json'),flush=True)


def admission():
    a=read(ACCEPT)
    require(a.get('passed') is True and a.get('failed')==[] and len(a['checks'])>0 and
            all(v is True for v in a['checks'].values()), 'visual acceptance is required')
    require(a['source']==DENSE and a['script']==sha(ROOT/'accept692.py') and
            a['metrics_sha256']==sha(ROOT/'metrics.json') and a['geometry_sha256']==sha(ROOT/'geometry692.json'),
            'acceptance changed')
    for k in ['native','qwen','recam']:
        require(a[k+'_manifest_sha256']==sha(ROOT/k/'manifest.json'),'arm changed')
    require(a['overlap_sha256']==sha(ROOT/'recam/overlap.json'),'overlap changed')
    return sha(ACCEPT)


def binding():
    proof=admission()
    pre=read(OUT/'check.json')
    config=sources()
    require(pre['verified'] and config==pre['contract'] and pre['sensors']==sha(OUT/'sensors.json'),
            'sensor contract changed, repeat check')
    for m in MODELS:
        require(pre['parsers'][m]==sha(OUT/(m+'_parser.json')),'parser changed')
    for arm in ARMS[1:]:
        table=index(arm)
        for (n,c) in sorted(table):
            generated(arm,n,c,table)
    hw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version',
                                '--format=csv,noheader'],text=True).strip().splitlines()
    require(len(hw)==1 and hw[0].startswith('GPU-'),'GPU expected')
    return dict(**config,weights=pre['weights'],acceptance=proof,sensors=pre['sensors'],
                preflight=sha(OUT/'check.json'),hardware=hw[0],
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def verify(data,model,arm,contract):
    require(data['binding']==object_hash(contract) and data['device']=='cuda' and
            data['weight_sha256']==contract['weights'][model] and data['model']==model and
            data['arm']==arm and data['seed']==692 and data['cuda_peak_mib']>0,'result metadata')
    require([s['raw'] for s in data['steps']]==TIMES,'incomplete sequence')
    reference=read(OUT/(model+'_parser.json'))
    for i,(s,r) in enumerate(zip(data['steps'],reference['inputs'])):
        require(s['raw']==r['raw'] and s['state_sha256']==r['state_sha256'] and s['history']==(i<2),
                'observation clock')
        if arm=='camera':
            require(s['input_sha256']==r['input_sha256'],'measured RGB mismatch')
        else:
            require(s['input_sha256']!=r['input_sha256'],'generated RGB equals measured')
        x=np.asarray(s['xy'])
        require(x.shape==(6,2) and np.isfinite(x).all(),'planner shape')
        np.testing.assert_allclose(np.asarray(s['native'])-np.asarray(data['offset']),x,rtol=0,atol=1e-6)
        det=s['detections']
        require(len(det['labels'])==len(det['scores'])==len(det['boxes_lidar'])==det['count'],'detections')
        if model=='uniad':
            require(s['can_error']<=.0001 and len(s['pre_optimizer_xy'])==6,'temporal input')


def one(root,contract,tag,model,arm):
    folder=root/tag
    folder.mkdir(exist_ok=True)
    card=folder/'done.json'
    if card.exists():
        receipt=read(card)
        path=folder/receipt['file']
        require(path.parent==folder and receipt['sha']==sha(path),'inference result changed')
        result=read(path)
        verify(result,model,arm,contract)
        return result
    require(admission()==contract['acceptance'],'new acceptance')
    path=folder/(str(time.time_ns())+'.json')
    print('start',tag,path,flush=True)
    write(OUT/'progress.json',dict(binding=object_hash(contract),stage=tag,path=str(path)))
    cmd=[executable(model),'-Bu','drive_policy.py',model,arm,'--binding',str(root/'binding.json'),'--out',str(path)]
    with path.with_suffix('.log').open('xb') as log:
        subprocess.run(cmd,cwd=ROOT,check=True,env=env(True),timeout=420,stdout=log,stderr=subprocess.STDOUT)
    result=read(path)
    verify(result,model,arm,contract)
    write(card,dict(file=path.name,sha=sha(path),binding=object_hash(contract),steps=len(TIMES)))
    print('complete',tag,round(result['elapsed'],2),'seconds',flush=True)
    return result


def smoke(root,contract):
    # Short inference experiment: both complete native histories, real restart and next-arm entry.
    context=evaluation_context()
    stats={}
    for m in MODELS:
        baseline=one(root,contract,'initial_'+m,m,'camera')
        repeat=one(root,contract,'reload_'+m,m,'camera')
        error=max(float(np.linalg.norm(np.array(a['xy'])-b['xy'],axis=1).max())
                  for a,b in zip(baseline['steps'],repeat['steps']))
        require(error<=.05,'cold replay > 5cm')
        follow=one(root,contract,'handoff_'+m,m,'recam')
        first=trial(baseline,context)
        second=trial(follow,context)
        stats[m]=dict(reload_max_m=error,camera_ade=first['log_ade_m'],recam_ade=second['log_ade_m'],
                      peak_mib=max(t['cuda_peak_mib'] for t in (baseline,repeat,follow)),
                      seconds=sum(t['elapsed'] for t in (baseline,repeat,follow)))
    receipt=dict(verified=True,binding=object_hash(contract),models=stats,
                 inputs=6*len(TIMES),complete_histories=6,optimizer_updates=0,next_stage='formal')
    write(root/'passed.json',receipt)
    write(OUT/'passed.json',receipt)
    print('smoke passed',stats,flush=True)


def formal(root,contract):
    gate=read(root/'passed.json')
    require(gate['verified'] and gate['binding']==object_hash(contract) and
            all(gate['models'][m]['reload_max_m']<=.05 for m in MODELS),'smoke gate')
    runs={}
    for m in MODELS:
        runs[m]={a:one(root,contract,'formal_'+m+'_'+a,m,a) for a in ARMS}
    for arm in ARMS:
        a,b=[runs[m][arm] for m in MODELS]
        require(all(x['input_sha256']==y['input_sha256'] for x,y in zip(a['steps'],b['steps'])),
                'policy RGB mismatch')
    require(admission()==contract['acceptance'],'gate changed')
    scores=summary(runs)
    receipts={p.parent.name:dict(path=str(p.parent/read(p)['file']),**read(p))
              for p in sorted(root.glob('*/done.json'))}
    out=dict(**scores,arm_names={'camera':'corrected real','native':'dense 40K','recam':'Qwen + ReCam'},
             verified=True,binding=object_hash(contract),contract=contract,files=receipts,
             smoke_sha256=sha(root/'passed.json'),formal_inputs=234,formal_decisions=222,paired=True,
             missing_views=['BACK','BACK_LEFT','BACK_RIGHT'],optimizer_updates=0)
    write(root/'summary.json',out)
    write(OUT/'summary.json',out)
    write(OUT/'progress.json',dict(binding=object_hash(contract),stage='completed',summary=sha(OUT/'summary.json')))
    print('formal',sha(OUT/'summary.json'),flush=True)


def main(stage):
    require(__debug__,'assertions disabled')
    require(subprocess.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs',
            'required cloud mount')
    OUT.mkdir(exist_ok=True)
    with (OUT/'worker.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='check':
            check()
            return
        contract=binding()
        root=OUT/'runs'/object_hash(contract)
        root.mkdir(exist_ok=True,parents=True)
        path=root/'binding.json'
        if path.exists():
            require(read(path)==contract,'changed run')
        else:
            write(path,contract)
        if stage=='smoke':
            smoke(root,contract)
        else:
            formal(root,contract)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=['check','smoke','formal'])
    main(cli.parse_args().stage)
