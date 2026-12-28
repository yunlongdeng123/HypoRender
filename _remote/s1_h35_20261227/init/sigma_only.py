"""Replace only selected static seed scales once, after native capture filtering."""
from initlib import A,BASE,R,PLAN,digest,read,save,sha
import numpy as np
import io,pickle,random

def load_plan(path,expected):
    buf=path.read_bytes()
    assert digest(buf)==expected, 'Plan changed since CPU binding'
    with np.load(io.BytesIO(buf),allow_pickle=False) as table:
        assert len(table.files)==4 and set(table.files)=={'uid','before','after','sigma_m'}
        return {k:table[k] for k in table.files}

def seed_table():
    cfg=read(R/'config_C.json')
    sel=read(cfg['capture_box_receipt'])
    with np.load(cfg['capture_box_mask'],allow_pickle=False) as z:
        all_xyz=z['xyz_model']
        keep=~z['remove']
    ids=np.flatnonzero(keep).astype(np.int64)
    assert len(ids)==sel['total_after']==443079
    assert digest(ids.tobytes())==sel['kept_lineage_i64_sha256']
    return ids,all_xyz[keep].copy(),sel


def decode(plan,live_ids,current):
    keys=('uid','before','after','sigma_m')
    assert set(plan)==set(keys)
    uid,before,after,sigma=(plan[k] for k in keys)
    contract=read(A.parent/'plan.json')
    assert uid.shape==(contract['uid_count'],) and uid.dtype==np.int64 and len(uid)==232
    assert np.all(uid[1:]>uid[:-1]) and uid.tolist()==contract['ids']
    sel=read(read(R/'config_C.json')['capture_box_receipt'])
    assert np.all((uid>=0)&(uid<sel['ordinary_before']))
    assert before.shape==after.shape==(len(uid),3)
    assert before.dtype==after.dtype==np.float32
    assert np.isfinite(before).all() and before.tobytes()==after.tobytes()
    assert sigma.dtype==np.float32 and sigma.shape==(len(uid),)
    assert np.all(np.isfinite(sigma)&(sigma>0))
    assert live_ids.dtype==np.int64 and np.all(live_ids[1:]>live_ids[:-1])
    assert current.shape==(len(live_ids),3) and current.dtype==np.float32
    ix=np.searchsorted(live_ids,uid)
    assert np.all(ix<len(live_ids)) and np.array_equal(live_ids[ix],uid),'Missing or removed UID'
    assert current[ix].tobytes()==before.tobytes(),'Stale XYZ, only scale changes allowed'
    return ix

def rng(torch,device):
    h=[pickle.dumps(random.getstate()),pickle.dumps(np.random.get_state()),torch.get_rng_state().cpu().numpy().tobytes()]
    if device.type=='cuda':h.append(torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
    return digest(b''.join(h))

def apply(model,receipt,plan,digest_plan):
    from capture_box_init import value_hash
    import torch
    assert receipt['status']=='SOURCE_CAPTURE_BOXES_APPLIED' and receipt['optimizer_updates']==0
    assert not model.optimizer.state and model.surgery is None
    ids=model.research_uid
    assert torch.equal(ids,model._sgcm_lineage_ids)
    assert len(ids)==receipt['rows_after']==443079
    assert value_hash(ids)==receipt['kept_lineage_sha256']
    live=ids.detach().cpu().numpy()
    params={g['name']:g['params'][0] for g in model.optimizer.param_groups}
    xyz=params['xyz']
    assert xyz is model._xyz and xyz is model.get_xyz and xyz.grad is None
    current=xyz.detach().cpu().numpy().copy()
    before_rng=rng(torch,xyz.device)
    ix=decode(plan,live,current)
    before=receipt['retained_parameter_sha256']
    assert digest(current.tobytes())==before['xyz']
    scales=params['scaling']
    assert scales is model._scaling and scales.grad is None and scales.dtype==torch.float32
    assert scales.shape==(len(ids),3)
    all_logs=scales.detach().cpu().numpy().copy()
    assert digest(all_logs.tobytes())==before['scaling']
    assert np.all(np.isfinite(all_logs)) and np.all(all_logs[ix,0:1]==all_logs[ix])
    unit=float(model.bank.scale)
    assert np.isclose(unit,np.linalg.norm(np.loadtxt(R/'inputs/transform_matrix.txt')[:3,0]),rtol=1e-6)
    old=np.exp(all_logs[ix,0].astype(np.float64))/unit
    sigma=plan['sigma_m']
    # Compute log in float64, then round once to the original tensor dtype.
    logs=np.log(sigma.astype(np.float64)*unit).astype(np.float32)
    target=np.repeat(logs[:,None],3,axis=1)
    assert np.isfinite(logs).all() and np.all(old>sigma)
    with torch.no_grad():
        scales.index_copy_(0,torch.from_numpy(ix).to(scales.device),torch.from_numpy(target).to(scales.device))
    after={k:value_hash(v) for k,v in params.items()}
    all_logs[ix]=target
    assert digest(all_logs.tobytes())==after['scaling']
    assert {k for k in before if before[k]!=after[k]}=={'scaling'}
    assert not model.optimizer.state and model._xyz is xyz and model._scaling is scales and scales.grad is None
    assert value_hash(model.research_uid)==value_hash(model._sgcm_lineage_ids)==receipt['kept_lineage_sha256']
    assert before_rng==rng(torch,xyz.device)
    observed=np.exp(scales.detach().cpu().numpy()[ix,0].astype(np.float64))/unit
    assert np.allclose(observed,sigma,atol=0,rtol=1e-6)
    baseline=read(BASE/'formal_R/capture_box_initialization.json')['retained_parameter_sha256']
    uid=plan['uid']
    probe,=np.flatnonzero(uid==394304)
    pct=[0,10,50,90,100]
    return dict(selected=len(uid),changed=int((old!=observed).sum()),plan_sha=digest_plan,
        uid_sha=digest(uid.tobytes()),xyz_sha=before['xyz'],unit_per_meter=unit,
        before_parameters=before,after_parameters=after,device=xyz.device.type,
        prior_initial_differences=[k for k in before if before[k]!=baseline[k]] if xyz.is_cuda else None,
        source='GPU_NATIVE_STEP_0' if xyz.is_cuda else 'CPU_KDTREE_ESTIMATE_WITH_MOCK_PARAMETERS',
        uid=uid.tolist(),before_m=old.tolist(),after_m=observed.tolist(),
        percentiles=pct,before_m_pct=np.percentile(old,pct).tolist(),after_m_pct=np.percentile(observed,pct).tolist(),
        probe=dict(uid=394304,before_m=float(old[probe]),after_m=float(observed[probe])),
        changed_groups=['scaling'],rng_equal=True,lineage_equal=True,optimizer_updates=0,
        parameter_identity_retained=True,unselected_scales_bitwise_equal=True,
        stage='after apply_capture_mask, before constructing FullRenderer or taking any optimizer step')
