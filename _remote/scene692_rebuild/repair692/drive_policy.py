"""Model-environment entry. One immutable image arm per process, including all history."""
import argparse
import importlib.util
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from drive_sensor import (ARMS, E, MODELS, OUT, ROOT, TIMES, digest, index, object_hash,
                          observation, read, require, sha, write)
from policy import SEED, open_model, check_plan


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def extract(result, suffix, matrix):
    def tensor(name):
        arr=result[name+suffix]
        arr=getattr(arr,'tensor',arr)
        arr=arr.detach().cpu().numpy()
        require(np.isfinite(arr).all(), 'nonfinite detector output')
        return arr
    boxes=tensor('boxes_3d')
    scores=tensor('scores_3d').reshape(-1)
    labels=tensor('labels_3d').reshape(-1)
    require(boxes.ndim==2 and boxes.shape[1]>=7 and len(boxes)==len(labels)==len(scores),'detection shape')
    require(((labels>=0)&(labels<10)).all(),'class id')
    selected=np.argsort(-scores,kind='stable')
    ids=None
    for k in ('track_ids','instance_ids'):
        if not suffix and k in result and result[k] is not None:
            ids=tensor(k).reshape(-1)
            require(len(ids)==len(scores),'tracking IDs')
            break
    # Keep all native rows including low-confidence candidates. Metric use is explicit.
    matrix=np.asarray(matrix,dtype=float)
    xyz=boxes[:,:3]@matrix[:3,:3].T+matrix[:3,3]
    return dict(count=len(scores),boxes_lidar=boxes.tolist(),labels=labels.astype(int).tolist(),
                scores=scores.tolist(),centres_ego_xy=xyz[:,:2].tolist(),
                ids=None if ids is None else ids.astype(int).tolist(),
                pedestrians=[int(i) for i in selected if labels[i]==8])


def observe_model(policy, model):
    traces=[]
    if model=='uniad':
        from policy_launcher.uniad.dataparser import LIDAR_TO_EGO_4X4 as matrix
        target=policy.model
    else:
        from policy_launcher.sparsedrive.dataparser import FIXED_LIDAR_TOP_TO_EGO as matrix
        target=policy.native.sparsedrive_model
    original=target.forward
    def forward(*args,**kwargs):
        out=original(*args,**kwargs)
        if model=='uniad':
            frame=out[0]
            current=dict(detections=extract(frame,'_det',matrix),tracks=extract(frame,'',matrix))
        else:
            frame=out[0]['img_bbox']
            current=dict(detections=extract(frame,'',matrix))
        traces.append(current)
        return out
    target.forward=forward
    pre=[]
    if model=='uniad':
        from drive_uniad import trajectory
        head=policy.model.module.planning_head
        old=head.collision_optimization
        require(head.use_col_optim,'UniAD occupancy optimization must match the baseline')
        def before(plan,occ):
            pre.append(trajectory(plan[0].detach().cpu().numpy().copy()))
            return old(plan,occ)
        head.collision_optimization=before
    return traces,pre


def parser_check(model):
    require(not torch.cuda.is_available(), 'CPU parser only')
    folder=E/model
    spec=importlib.util.spec_from_file_location('drive_'+model,folder/'adapter.py')
    adapter=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=adapter
    sys.path.insert(0,str(folder))
    spec.loader.exec_module(adapter)
    if model=='uniad':
        adapter.bootstrap()
        def invoke(img,info):
            x=adapter.parse(img,info,'cpu')
            return x['img'], np.stack(x['img_metas'][0][0]['lidar2img']),x['timestamp']
        weights,expected=adapter.WEIGHT,adapter.SHA
        shape=(1,6,3,900,1600)
    else:
        adapter.check_sources()
        sys.path.insert(0,str(adapter.LAUNCHER))
        from policy_launcher.sparsedrive.dataparser import parse_sparsedrive_obs
        def invoke(img,info):
            x=parse_sparsedrive_obs(img,adapter.convert_info(info))
            return x['img'], x['projection_mat'].numpy(),float(x['timestamp'])
        weights,expected=adapter.CHECKPOINT,adapter.CHECKPOINT_SHA
        shape=(6,3,256,704)
    require(weights.is_file() and sha(weights)==expected,'weight mismatch')
    probes=[]
    sensors=read(OUT/'sensors.json')
    for raw in TIMES:
        images,state,row=observation('camera',raw,None,sensors)
        img,proj,t=invoke(images,state)
        require(tuple(img.shape)==shape and torch.isfinite(img).all().item(),'image tensor')
        require(proj.shape==(6,4,4) and np.isfinite(proj).all(),'projection')
        require(abs(t-state['relative_timestamp'])<.00001,'policy clock')
        probes.append(dict(**row,projection_sha256=digest(proj.tobytes()),timestamp=t))
    for count in (0,1):
        for suffix in ('','_det'):
            case={'boxes_3d'+suffix:torch.zeros((count,9)),'scores_3d'+suffix:torch.ones(count),
                  'labels_3d'+suffix:torch.full((count,),8,dtype=torch.long),'track_ids':torch.arange(count)}
            require(extract(case,suffix,np.eye(4))['pedestrians']==list(range(count)),'collector')
    require(not torch.cuda.is_initialized(),'CPU only')
    write(OUT/(model+'_parser.json'),dict(model=model,weights_sha256=expected,inputs=probes,
          model_input=shape,script=sha(Path(__file__)),adapter=sha(folder/'adapter.py'),
          parser_only=True,torch=str(torch.__version__)))
    print('parser ok',model,len(probes),shape,flush=True)


def run(model, arm, out, binding, limit):
    require(__debug__ and read(ROOT/'acceptance.json').get('passed') is True,'missing acceptance')
    require(binding['acceptance']==sha(ROOT/'acceptance.json') and binding['sensors']==sha(OUT/'sensors.json'),
            'changed acceptance or sensors')
    require(sha(Path(__file__))==binding['code']['drive_policy.py'],'worker changed')
    require(sha(ROOT/'drive_sensor.py')==binding['code']['drive_sensor.py'],'loader changed')
    require(sha(E/model/'adapter.py')==binding['adapters'][model],'model adapter changed')
    require(torch.cuda.device_count()==1 and torch.cuda.is_available(),'one CUDA device required')
    table=index(arm)
    seed()
    sensors=read(OUT/'sensors.json')
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    policy,offset=open_model(model,'cuda')
    traces,pre=observe_model(policy,model)
    init=time.monotonic()-start
    rows=[]
    seed()
    with torch.no_grad():
        for j,raw in enumerate(TIMES[:limit]):
            images,state,row=observation(arm,raw,table,sensors)
            begin=time.monotonic()
            value=policy.predict_action(images,state)
            torch.cuda.synchronize()
            native,xy=check_plan(value,offset)
            require(len(traces)==j+1,'missing native output')
            row.update(history=j<2,native=native.tolist(),xy=xy.tolist(),seconds=time.monotonic()-begin,**traces[j])
            if model=='uniad':
                require(len(pre)==j+1,'planning hook')
                row.update(pre_optimizer_xy=(pre[-1]-offset).tolist(),can_error=policy.pose_error)
            rows.append(row)
            print(model,arm,raw,len(row['detections']['pedestrians']),round(xy[-1,0],3),flush=True)
    result=dict(binding=object_hash(binding),model=model,arm=arm,seed=SEED,steps=rows,
                weight_sha256=binding['weights'][model],offset=offset.tolist(),
                sampling_hz=2,waypoint_s=.5,device='cuda',torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),init_seconds=init,elapsed=time.monotonic()-start,
                cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out,result)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('model',choices=MODELS)
    a.add_argument('arm',choices=ARMS+('parser',))
    a.add_argument('--out',type=Path)
    a.add_argument('--binding',type=Path)
    a.add_argument('--limit',type=int,default=len(TIMES))
    opt=a.parse_args()
    torch.set_num_threads(2)
    if opt.arm=='parser':
        parser_check(opt.model)
    else:
        run(opt.model,opt.arm,opt.out,read(opt.binding),opt.limit)
