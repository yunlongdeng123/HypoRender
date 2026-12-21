"""UniAD diagnostics. CPU by default. The CUDA stage requires an explicit --run."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import score

HEAD = ROOT/'uniad/UniAD_SIM/projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py'
SOLVER = HEAD.with_name('planning_head_plugin')/'collision_optimization.py'
PARSER = ROOT/'uniad/policy_launcher/uniad/dataparser.py'
TRAIN = ROOT/'uniad/UniAD_SIM/projects/configs/stage2_e2e/base_e2e.py'
PINS = {
    HEAD: 'dfe18db4cd8c89808f22d3bfc3db4d2dd544c465bfb8d71b10c489459041b459',
    SOLVER: '4aabdc6772953d5dd6ad31e1923a628a3c14b8cb085ad92eb8a95ea2cdf532c3',
    PARSER: 'c736349aa724e477f202d1730e8c404cd54b5c8de19153d6df77c21a4ed1f0ab',
    TRAIN: 'da05b3fe7d929fbd7e48dd85dbda9fa2278181a52cfbe411b60e570bae2b9d2c',
    ROOT/'gpu/summary.json': '396974c000a67d58c01d99e24afee8433f2c9bdcbc5dab136bc6cc747a591f9e',
    ROOT/'uniad/adapter.py': '0006b9a286e9fb1c19195679a01c8358c99cffed3b5bdffdbbb5b567ecc46d91'
}
REF = ROOT/'gpu/pilot1/uniad'
PROBES = (70,80,90,96)


def require(cond, reason):
    if not cond:
        raise RuntimeError(reason)


def save(dest, payload):
    val = (json.dumps(payload, indent=2, allow_nan=False)+'\n').encode()
    if dest.exists():
        require(dest.read_bytes()==val, 'Use a new output name')
        return
    with dest.open('xb') as stream:
        stream.write(val)
        stream.flush()
        os.fsync(stream.fileno())


def variants():
    """Compile two isolated functions from the pinned method. Never patch vendor files."""
    for path, pin in PINS.items():
        require(score.hashfile(path)==pin, str(path))
    src = HEAD.read_text()
    node, = [n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='collision_optimization']
    method = textwrap.dedent(ast.get_source_segment(src,node))
    before = 'pos_xy = pos_xy[:, [1, 0]]'
    require(method.count(before)==1,'Unexpected coordinate conversion')
    spec = importlib.util.spec_from_file_location('occupancy_optim',SOLVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def compile_one(source):
        scope = dict(np=np,torch=torch,CollisionNonlinearOptimizer=module.CollisionNonlinearOptimizer)
        exec(compile(source,str(HEAD),'exec'),scope)
        return scope['collision_optimization']
    return compile_one(method), compile_one(method.replace(before,before+'.float()'))


def receipts():
    return dict(script_sha256=score.hashfile(Path(__file__)), torch=str(torch.__version__),
                source_pins={str(k.relative_to(ROOT)):v for k,v in PINS.items()})


def synthetic():
    baseline, candidate = variants()
    dummy = SimpleNamespace(bev_h=200, bev_w=200, planning_steps=6, occ_filter_range=5., sigma=1., alpha_collision=5.)
    cfg = TRAIN.read_text()
    require('only_vehicle=True' in cfg and 'use_col_optim = True' in cfg,'unexpected occupancy config')
    # Collision method applies coordinate arithmetic by assigning into torch.nonzero indices.
    grid = torch.ones((200,200),dtype=torch.int64)
    row_col = torch.nonzero(grid,as_tuple=False)
    xy = row_col[:,[1,0]]
    ref = (xy.float()-100)*.5+.25
    xy[:,0] = (xy[:,0]-100)*.5+.25
    xy[:,1] = (xy[:,1]-100)*.5+.25
    require(torch.equal(xy,torch.trunc(ref).long()),'unexpected cast')
    uniq,counts = torch.unique(xy,dim=0,return_counts=True)
    empty = torch.zeros((1,5,1,200,200),dtype=torch.long)
    plan = torch.tensor([[[0.,float(i*1.5)] for i in range(1,7)]],dtype=torch.float32)
    require(torch.equal(baseline(dummy,plan,empty),plan) and torch.equal(candidate(dummy,plan,empty),plan),'empty')
    seen=[]
    for col in (99,100):
        occ = empty.clone()
        occ[0,1,0,104,col] = 1
        raw = baseline(dummy,plan,occ)
        fixed = candidate(dummy,plan,occ)
        require(torch.equal(raw[:,1:],plan[:,1:]) and torch.equal(fixed[:,1:],plan[:,1:]),'other points changed')
        seen.append(dict(cell_row_col=[104,col], integer_center=xy[104*200+col].tolist(),
                         float_center=ref[104*200+col].tolist(), native_first_point=raw[0,0].tolist(),
                         float_first_point=fixed[0,0].tolist()))
    require(seen[0]['native_first_point']==seen[1]['native_first_point'],'integer alias')
    require(seen[0]['float_first_point'][0]>.01 and seen[1]['float_first_point'][0]<-.01,'mirror')
    return dict(**receipts(), mode='cpu_synthetic', cells=len(xy), unique_native_centers=len(uniq),
                unique_float_centers=len(torch.unique(ref,dim=0)), native_index_type=str(xy.dtype),
                max_component_error_m=float(torch.max(torch.abs(xy-ref))),
                max_l2_m=float(torch.linalg.norm(xy-ref,dim=1).max()),
                peak_cells_at_one_center=int(counts.max()), controls=seen, first_ref_lidar_xy=[0,1.5],
                native_empty_unchanged=True, float_empty_unchanged=True)


def policy_session(anchor, mode):
    """One cold history, one forward per frame, two solvers on the same BEV occupancy."""
    from policy import SEED, open_model, check_plan, load
    def seed():
        np.random.seed(SEED)
        random.seed(SEED)
        torch.manual_seed(SEED)
    seed()
    torch.cuda.reset_peak_memory_stats()
    model, offset = open_model('uniad','cuda')
    ref = score.read(REF/f'{anchor}.json')
    source = json.loads((ROOT/'gpu/heads.json').read_bytes()) if anchor==0 else None
    sim = sys.modules['drive_uniad']
    head = model.model.module.planning_head
    require(head.use_col_optim and head.bev_h==head.bev_w==200, 'planning head')
    native = head.collision_optimization
    _, corrected = variants()
    rows=[]
    def capture(plan,occ):
        post=native(plan,occ)
        fixed=corrected(head,plan,occ)
        paths={}
        for name,tensor in [('pre',plan),('native',post),('float',fixed)]:
            paths[name] = check_plan(sim.trajectory(tensor[0].detach().cpu().numpy()),offset)[1].tolist()
        cells=torch.nonzero(occ,as_tuple=False).detach().cpu().numpy()
        # Keep only aggregate support; never export occupancy tensors.
        inside=[]
        for j,pt in enumerate(plan[0,:,:2].detach().cpu().numpy()):
            pts = (cells[cells[:,1]==min(j+1,4)][:,[-1,-2]]-100)*.5+.25
            pairs=[]
            for coord in [np.trunc(pts),pts]:
                near=coord[np.linalg.norm(coord-pt,axis=-1)<head.occ_filter_range]
                pairs.append([len(near),len(np.unique(near,axis=0))])
            inside.append(pairs)
        rows.append(dict(paths=paths, occupancy_cells=len(cells),
            support_native_float_count_unique=inside, occupancy_sha256=hashlib.sha256(cells.tobytes()).hexdigest()))
        return post
    head.collision_optimization=capture
    seed()
    try:
        for i,step in enumerate(ref['steps']):
            n=step['raw']
            imgs,info=load(n,ROOT/'full')
            if mode=='bgr':
                imgs={k:np.ascontiguousarray(v[:,:,::-1]) for k,v in imgs.items()}
            _, xy=check_plan(model.predict_action(imgs,info),offset)
            require(len(rows)==i+1,'missing optimization')
            row=rows[-1]
            require(np.max(np.abs(np.asarray(row['paths']['native'])-xy))<1e-5,'native path')
            delta=float(np.linalg.norm(xy-step['xy'],axis=1).max())
            row.update(raw=n,input_packet=step['packet'],history=step['history'],delta_base_m=delta,
                       can_bus_delta_error=float(model.pose_error))
            if mode=='rgb':
                require(delta<=.05,'GPU cold replay failed')
                if source:
                    orig=source['rows'][i]
                    require(orig['raw']==n and orig['pixels']==row['occupancy_cells'],'occupancy drift')
                    require(np.linalg.norm(np.array(row['paths']['pre'])-orig['pre'],axis=1).max()<=.05,'pre drift')
    finally:
        head.collision_optimization=native
    torch.cuda.synchronize()
    return dict(**receipts(), mode=mode, anchor=anchor, gpu=torch.cuda.get_device_name(), steps=rows,
                cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20, ref_sha256=score.hashfile(REF/f'{anchor}.json'))


def evaluate(results):
    data,labels,poses,_,_=score.scene(score.DATA/'t692')
    clock=json.loads((ROOT/'clocks.json').read_bytes())
    require(data['sha256']==clock['source'],'clock data')
    history=[]
    for trial in results:
        for row in trial['steps']:
            if row['history']:
                continue
            n=row['raw']
            box=json.loads((ROOT/'full'/f'raw{n:03d}.json').read_bytes())
            _,check,v,_=score.sample(n,box,labels,np.array(clock['front_s']),poses)
            arm={}
            for name,path in row['paths'].items():
                y,fit=score.track(v,np.asarray(path))
                z=check(y)
                arm[name]=dict(first_error_m=fit['first_error'],mean_error_m=fit['tracking_error'],
                    min_gap_m=z['min_gap'],contact_s=z['contact_s'],forward_m=z['end_x'])
            history.append(dict(raw=n,arms=arm))
    gates={}
    for key in ('pre','native','float'):
        seq=[item['arms'][key] for item in history]
        gates[key]=dict(first_fails=sum(s['first_error_m']>.5 for s in seq),
                        mean_fails=sum(s['mean_error_m']>1. for s in seq),
                        contacts=sum(s['contact_s'] is not None for s in seq))
    return dict(trials=history,gates=gates)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run', choices=['pilot','short'])
    cli.add_argument('--out', type=Path)
    cli.add_argument('--mode', choices=['rgb','bgr'],default='rgb')
    a=cli.parse_args()
    if not a.run:
        result=synthetic()
        save(HERE/'synthetic.json',result)
        print(result['controls'])
        return
    require(a.out and torch.cuda.is_available(), 'Explicit output directory and CUDA required')
    require(os.popen('findmnt -no FSTYPE -T /cloud/cloud-s3fs').read().strip()=='fuse.s3fs','mount required')
    folder=a.out.resolve()
    path=folder/a.mode
    path.mkdir(parents=True,exist_ok=True)
    if a.mode=='bgr':
        require((folder/'rgb'/f'{a.run}.json').is_file(),'run original RGB first')
    if a.run=='short':
        prior=json.loads((path/'pilot.json').read_bytes())
        require(prior['script_sha256']==score.hashfile(Path(__file__)) and prior['mode']==a.mode,'pilot mismatch')
        require([r['raw'] for r in prior['trials']]==list(PROBES),'incomplete anchors')
        require(not any(prior['gates']['native'].values()),'recheck native behavior before short comparison')
        require(not any(prior['gates']['float'].values()),'recheck float behavior before short comparison')
    trials=[]
    for n in (PROBES if a.run=='pilot' else (0,)):
        p=path/f'{n}.json'
        if not p.exists():
            # Isolate detector, GPU allocator, and RNG history.
            import subprocess
            subprocess.run([sys.executable,'-B',str(HERE/'replay.py'),'_one',str(n),a.mode,str(p)],check=True)
        r=json.loads(p.read_bytes())
        require(r['ref_sha256']==score.hashfile(REF/f'{n}.json') and r['anchor']==n and r['mode']==a.mode and
                r['script_sha256']==score.hashfile(Path(__file__)),'incompatible receipt, choose new output root')
        trials.append(r)
    summary=dict(**receipts(),mode=a.mode,stage=a.run,**evaluate(trials))
    save(path/f'{a.run}.json',summary)
    print(summary['gates'])


if __name__=='__main__':
    require(__debug__,'Assertions disabled')
    if len(sys.argv)==5 and sys.argv[1]=='_one':
        n,mode,path=sys.argv[2:]
        require(mode in ('rgb','bgr') and int(n) in (0,*PROBES) and not Path(path).exists(),'run via --run')
        save(Path(path),policy_session(int(n),mode))
    else:
        main()
