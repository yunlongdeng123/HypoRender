"""SparseDrive-S: record unmodified selections, audit a17 substitutions offline.
Model path: with Capture(model) as tap: out = ... ; then tap.save(dst, native_plan).
Only the offline CPU scorer imports the scene. No labels are given to the model.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

D = Path(__file__).resolve().parent
J = D.parents[1]
SRC = J / 'trackerlab/sparsedrive/src/projects/mmdet3d_plugin'
DEC = SRC / 'models/motion/decoder.py'
UTIL = SRC / 'datasets/utils.py'
CONST = SRC / 'core/box3d.py'
NAMES = ('plan_cls','plan_reg','motion_cls','motion_reg','det_anchors','det_confidence')
CUT = .5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.name:sha(p) for p in (DEC, UTIL, CONST)}


class Capture:
    """One forward per context. Capture only after the original methods returned."""
    def __init__(self, model):
        self.decoder = model.head.motion_plan_head.planning_decoder
        self.active = False
        self.record = None
        self.src = sources()
        if not self.decoder.use_rescore:
            raise ValueError('expected use_rescore=True')

    def __enter__(self):
        if self.active:
            raise RuntimeError('nested capture')
        self.active = True
        self.record = None
        d = self.decoder
        self.saved = {k:v for k,v in vars(d).items() if k in ('select','rescore')}
        select, rescore = d.select, d.rescore

        def record_rescore(*args, **kwargs):
            result = rescore(*args, **kwargs)
            assert len(args)==6 and not kwargs and self.record is None
            self.record = {name:t.detach().cpu().clone() for name,t in zip(NAMES,args)}
            self.record['scored'] = result.detach().cpu().clone()
            return result

        def record_select(*args, **kwargs):
            result = select(*args, **kwargs)
            assert len(args)==5 and not kwargs and self.record is not None
            det, _, _, _, data = args
            rec = self.record
            rec['labels'] = det['classification'][-1].detach().sigmoid().argmax(-1).cpu().clone()
            if det.get('instance_id') is not None:
                rec['ids'] = det['instance_id'].detach().cpu().clone()
            rec['command'] = int(data['gt_ego_fut_cmd'].argmax(-1).item())
            rec['native'] = result[1].detach().cpu().clone()
            rec['source'] = self.src
            return result
        d.rescore = record_rescore
        d.select = record_select
        return self

    def __exit__(self, *exc):
        for k in ('select','rescore'):
            if k in self.saved:
                setattr(self.decoder,k,self.saved[k])
            else:
                delattr(self.decoder,k)
        self.active = False
        if exc[0] is None and (self.record is None or 'native' not in self.record):
            raise RuntimeError('missing SparseDrive decoder call')

    def save(self, path, native_plan=None):
        r = self.record
        if self.active or not r or r['plan_reg'].shape != (1,6,6,2):
            raise RuntimeError('expected one completed sample, six modes, six steps')
        winner = int(r['scored'][0].argmax())
        assert torch.equal(r['plan_reg'][0,winner], r['native'][0])
        assert all(torch.isfinite(v).all().item() for v in r.values() if torch.is_tensor(v))
        if native_plan is not None:
            a = torch.as_tensor(native_plan).detach().cpu().reshape(6,2)
            assert torch.equal(a,r['native'][0]), 'expected exact raw final_planning'
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        temp = path.with_suffix('.pt.incomplete')
        with temp.open('xb') as f:
            torch.save(r,f)
        temp.replace(path)
        return winner

def decoder():
    """Evaluate installed CPU selection code unchanged. Bypass registrations/imports only."""
    ns = dict(torch=torch, np=np)
    for path, names in ((CONST,()), (UTIL,('box3d_to_corners',)),
                        (DEC,('HierarchicalPlanningDecoder','check_collision','corners_in_box'))):
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if (path==CONST and isinstance(n,ast.Assign))
                     or getattr(n,'name',None) in names]
        for n in tree.body:
            if isinstance(n,ast.ClassDef):
                n.decorator_list=[]
        exec(compile(tree,str(path),'exec'),ns)
    dec = ns['HierarchicalPlanningDecoder'](ego_fut_ts=6,ego_fut_mode=6,use_rescore=True)
    orig=ns['check_collision']
    def inspect(a,b):
        hits=orig(a,b)
        # Format [batch=1, anchor, top motion=1, ego mode, time].
        dec.last=hits.detach().reshape(-1,6,6)
        return hits
    ns['check_collision']=inspect
    return dec


def physical(sc,i,ego,cut,deltas):
    """Approximate six planned paths with the same body definition as bev065/evaluate.py."""
    import world as w
    from physics import box_pair
    out=[]
    for plan in deltas:
        xy = np.vstack([[0.,0.],np.column_stack((plan[:,1],-plan[:,0]))]) @ w.rot(ego[2]).T
        grad=np.gradient(xy,axis=0)
        angle=np.arctan2(grad[:,1],grad[:,0])
        angle[0]=ego[2]
        center=np.asarray(ego[:2])+xy+w.ARM*(w.unit(angle)-w.unit(ego[2]))
        pts=np.column_stack((center,angle))
        interp=np.column_stack([np.interp(np.arange(31),np.arange(0,31,5),a) for a in pts.T])
        when=None
        prev=(None,None)
        for t,p in enumerate(interp):
            target=sc.cut[i+t] if cut else sc.log[i+t]['a17']
            f=box_pair(p,target,w.EGO,sc.dims[i+t]['a17'],*prev)
            if f is not None:
                when=round((t-1+f)*.1,6)
                break
            prev=p,target
        out.append(when)
    return out


def project(sc,i,ego,cut,M,r):
    """Target association is a post-hoc annotation. Use current pose at all horizons."""
    import world as w
    rear=np.asarray(ego[:2])-w.ARM*w.unit(ego[2])
    inv=np.linalg.inv(M)
    # Common virtual LiDAR = right, forward, up at 1.8 m above the rear axle.
    def native(p,h):
        f,l=(np.array(p[:2])-rear)@w.rot(ego[2])
        return (inv@[-l,f,.5*h-1.8,1.])[:3]
    def target(j):
        return sc.cut[j] if cut else sc.log[j]['a17']
    dims=sc.dims[i]['a17']
    native_pos=np.stack([native(target(j),sc.dims[j]['a17'][2]) for j in range(i,i+31,5)])
    theta=target(i)[2]-ego[2]+math.pi/2
    u=inv[:2,:2]@[math.cos(theta),math.sin(theta)]
    psi=math.atan2(u[1],u[0])
    box=np.r_[native_pos[0],np.log(dims),math.sin(psi),math.cos(psi)]
    moves=np.diff(native_pos[:,:2],axis=0)
    others=[native(p,sc.dims[i][n][2])[:2] for n,p in sc.log[i].items() if n not in ('ego','a17')]
    x=r['det_anchors'][0,:,:2].double().numpy()
    dist=np.linalg.norm(x-native_pos[0,:2],axis=1)
    other=np.linalg.norm(x[:,None,:]-np.asarray(others)[None,:,:],axis=2).min(1)
    mask=(dist<=2.5)&(dist<other)&(r['labels'][0].numpy()==0)
    conf=r['det_confidence'][0].numpy()
    ids=np.flatnonzero(mask & (conf>=.05))
    idx=int(ids[conf[ids].argmax()]) if len(ids) else None
    info=dict(anchor=idx,matched_count=len(ids),active_count=int(np.sum(mask & (conf>=CUT))))
    if idx is not None:
        mode=int(r['motion_cls'][0,idx].topk(1).indices.item())
        predicted=r['motion_reg'][0,idx,mode,:6].double().numpy()
        error=np.linalg.norm((predicted-moves).cumsum(0),axis=1)
        info.update(score=float(conf[idx]),position_m=float(dist[idx]),motion_mode=mode,
                    motion_ade_m=float(error.mean()),motion_fde_m=float(error[-1]),
                    pred_displacement=predicted.sum(0).tolist(),true_displacement=moves.sum(0).tolist(),
                    id=int(r['ids'][0,idx]) if 'ids' in r else None)
    return box,moves,info


def perturb(r,k,idx,box,moves):
    """Replace only the associated car. Missing target: append full truth only."""
    a={s:r[s] for s in NAMES}
    if k=='native':return a,idx
    if idx is None:
        if k!='joint':return None,None
        for key in NAMES[2:]:
            t=a[key]
            a[key]=torch.cat([t,torch.zeros_like(t[:,:1])],1)
        idx=a['det_anchors'].shape[1]-1
    else:
        for key in NAMES[2:]:
            a[key]=a[key].clone()
    a['det_confidence'][0,idx]=0. if k=='remove' else 1.
    if k in ('box','joint'):
        t=a['det_anchors']
        t[0,idx,:8]=t.new_tensor(box)
    if k in ('motion','joint'):
        t=a['motion_reg']
        t[0,idx,:,:6,:]=t.new_tensor(moves)
    return a,idx


@torch.inference_mode()
def study(dec,r,sc,i,ego,cut,M):
    assert r['source']==sources()
    targets=r['plan_reg'][0].double().numpy()@M[:2,:2].T
    times=physical(sc,i,ego,cut,targets)
    box,moves,association=project(sc,i,ego,cut,M,r)
    choices={}
    native=int(r['scored'][0].argmax())
    saved_mask=None
    for name in ('native','remove','confidence','box','motion','joint'):
        a,idx=perturb(r,name,association['anchor'],box,moves)
        if a is None:continue
        score=dec.rescore(**a)
        hits=dec.last
        if name=='native':
            # Verify the complete final score, not just the mode.
            cpu_score_err=float((score-r['scored']).abs().max())
            assert cpu_score_err<1e-4 and int(score[0].argmax())==native,('CPU rescore differs',i,cpu_score_err)
            assert torch.equal(r['native'][0],r['plan_reg'][0,native])
            saved_mask=hits
        elif idx is not None:
            other=torch.arange(len(saved_mask))!=idx
            assert torch.equal(hits[:len(saved_mask)][other],saved_mask[other])
        collide=hits.any(0).any(1)
        all_hit=bool(collide.all())
        if all_hit:assert torch.equal(score,r['plan_cls'])
        winner=int(score[0].argmax())
        choices[name]=dict(mode=winner,changed=winner!=native,
            all_collision_fallback=all_hit,
            flag=collide.int().tolist(),
            target_flag=hits[idx].any(1).int().tolist() if idx is not None else None,
            physical_s=times[winner],first_m=float(targets[winner,0,1]),
            final_m=float(targets[winner,-1,1]))
    free=[j for j,t in enumerate(times) if t is None]
    return dict(raw=i,command=r['command'],association=association,score_max_abs_diff=cpu_score_err,
                candidates_rf=targets.round(5).tolist(),logits=r['plan_cls'][0].double().tolist(),
                preferred=int(r['plan_cls'][0].argmax()),native=native,physical_s=times,
                physical_clear=free,arms=choices)


def summarize(rows):
    results={}
    for arm in rows[0]['arms'].keys() | {'remove','confidence','box','motion'}:
        take=[r for r in rows if arm in r['arms']]
        def ids(pred):
            return [r['raw'] for r in take if pred(r,r['arms'][arm])]
        results[arm]=dict(n=len(take),changed=ids(lambda r,a:a['changed']),
            flagged=ids(lambda r,a:a['target_flag'] is not None and a['target_flag'][r['native']]),
            fallback=ids(lambda r,a:a['all_collision_fallback']),
            physical_hit=ids(lambda r,a:a['physical_s'] is not None),
            cleared=ids(lambda r,a:r['physical_s'][r['native']] is not None and a['physical_s'] is None),
            introduced=ids(lambda r,a:r['physical_s'][r['native']] is None and a['physical_s'] is not None))
    return results


def analyse(root,scene):
    sys.path[:0]=[str(J),str(J/'trackerlab/bev065')]
    import world as w
    torch.set_num_threads(1)
    sc=w.Scene()
    frozen=scene!='log'
    ref=J/'work/sd_live_native'/('base' if scene=='log' else scene)
    M=np.asarray(w.read(ref/'driver.json')['lidar_to_common'])
    history=w.read(ref/'rollout.json')['states'] if frozen else []
    rows=[]
    dec=decoder()
    for p in sorted(Path(root).glob('raw[0-9][0-9][0-9].pt')):
        i=int(p.stem[3:])
        assert (not frozen or i%5==0) and i+30<len(sc.log)
        ego=(history[i]['actors'] if frozen else sc.log[i])['ego']
        r=torch.load(p,map_location='cpu',weights_only=True)
        row=study(dec,r,sc,i,ego,scene=='L1',M)
        if frozen:
            ref_plan=np.array(history[i]['sparsedrive']['plan_native'])
            row['reference_delta_xy_m']=(r['native'][0].numpy()-ref_plan).tolist()
            row['reference_max_abs_diff_m']=float(np.max(np.abs(row['reference_delta_xy_m'])))
        row['capture_sha']=sha(p)
        rows.append(row)
    if not rows:raise FileNotFoundError('no rawNNN.pt')
    complete=Path(root)/'complete.json'
    if complete.exists():
        meta=w.read(complete)
        assert (meta['arm'] if meta['arm'] in ('base','L1') else 'log')==scene
        assert len(meta['steps'])==len(rows)
        for r,t in zip(rows,meta['steps']):
            assert r['raw']==t['raw'] and r['native']==t['mode']
            assert np.allclose(r['candidates_rf'][r['native']],t['plan'],atol=1e-5,rtol=0)

    return dict(scene=scene,source=sources(),script=sha(Path(__file__)),
        complete_sha=sha(complete) if complete.exists() else None,
        physics_sha=sha(J/'trackerlab/bev065/physics.py'),map_sha=w.TRACK,
        driver_sha=sha(ref/'driver.json'),exact_replay=all(r['score_max_abs_diff']==0 for r in rows),
        archived_exact=all(r['reference_max_abs_diff_m']==0 for r in rows) if frozen else None,
        archived_max_abs_diff_m=max(r['reference_max_abs_diff_m'] for r in rows) if frozen else None,
        association='Maximum car-anchor score >=0.05 within 2.5m and nearest to a17. Rescoring accepts >=0.5 independently of class.',
        protocol='Post-hoc CPU rescore. Box and motion arms force score=1.0. Missing target appends one joint anchor. Only a17 is perturbed; every other anchor is unchanged.',
        score='Zero-based modes. Collision flags before all-hit fallback. Physical times use a17 only, nominal seconds from each decision.',
        summary=summarize(rows),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scene',choices=['log','base','L1'],required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=analyse(a.root,a.scene)
    with a.out.open('x') as f:
        json.dump(result,f,separators=(',',':'),allow_nan=False,sort_keys=True)
    print(json.dumps(result['summary'],sort_keys=True))

