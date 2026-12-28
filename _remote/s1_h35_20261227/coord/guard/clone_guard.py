"""Per-instance, optional ordinary-clone veto for the UIDs recorded in a single 2K state.

Call install() on the restored static model before its first optimizer update.
Only the current boolean selection INSIDE densify_and_clone is filtered.
This module does not configure CUDA, load checkpoints, launch jobs or alter source files.
"""
from pathlib import Path
import hashlib,json,inspect,ast,textwrap,types,os
import numpy as np

HERE=Path(__file__).resolve().parent
J=Path('/root/autodl-tmp/_wsjob')/HERE.parents[1].name
G=J/'coord/guard'
R0=J.parent/'s1_surface_20261226/D/runtime'
R1=J/'coord/D/runtime'
NATIVE='2ed13aaf4879b5520901321fa81ac7b238eef7b6acd3793b9c283996abeb47f6'
if not __debug__:raise RuntimeError('Assertions must be enabled')

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for seq in iter(lambda:f.read(4<<20),b''):h.update(seq)
    return h.hexdigest()
def _value(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def _read(path):return json.loads(Path(path).read_bytes())
def _write(path,item):
    with path.open('x') as f:f.write(json.dumps(item,indent=1,allow_nan=False)+'\n')
def _state(path):
    path=Path(path).absolute()
    row=_read(path.with_suffix('.pt.json'))
    assert row['status']=='COMPLETE_STATE_SAVED' and row['bytes']==path.stat().st_size
    assert row['sha256']==_sha(path)
    return row

def _load(mask,anchor,prefix,model):
    import torch
    mask=Path(mask).absolute()
    assert mask.name=='mask.npz' and mask.resolve()==mask and mask.parent.parent==G
    m=_read(mask.parent/'manifest.json')
    assert m['status']=='FIXED_UIDS_2K' and m['label']==mask.parent.name and m['mask_sha']==_sha(mask)
    assert m['native_sha']==NATIVE and m['roots_sha']==_sha(mask.parent/'roots.json')
    for p,v in m['source_hashes'].items():assert _sha(p)==v,p
    runtime=Path(m['runtime'])
    assert runtime in (R0,R1) and _sha(runtime/'config_C.json')==m['config_sha']
    assert m['selection_sha']==_sha(_read(runtime/'config_C.json')['capture_box_mask'])
    ck=Path(anchor).absolute();start=Path(prefix).absolute() if prefix else ck
    assert start==Path(m['prefix'])
    s=_state(start)
    assert s['sha256']==m['prefix_sha'] and s['step']==2000 and s['method']=='R'
    current=s if ck==start else _state(ck)
    assert current['step']>=2000
    if ck!=start:
        assert current['method']=='SH' and current['step']>2000
        assert current['origin']['source']==str(start) and current['origin']['sha256']==s['sha256']
    uid=model.research_uid
    assert uid.dtype==torch.int64 and uid.ndim==1 and len(uid)==len(model.get_xyz)
    assert torch.all(uid[1:]>uid[:-1]) and model._sgcm_lineage_ids.shape==uid.shape
    assert not model.t_grad and model.no_time_split and model.surgery is None
    assert model.contract and model.percent_dense==.01
    assert abs(float(model.bank.scale)-m['model_scale'])<1.e-7
    if ck==start:
        assert len(uid)==m['uid_total'] and int(model.research_next_uid)==m['next_uid']
        assert _value(uid)==m['complete_uid_sha'] and _value(model._sgcm_lineage_ids)==m['complete_lineage_sha']
        assert _value(model.get_xyz)==m['complete_xyz_sha']
    else:
        assert int(model.research_next_uid)>=m['next_uid']
    with np.load(mask,allow_pickle=False) as data:
        assert set(data.files)=={'uid','lineage','row','raw','xyz','birth','near_m','column_m','beam_raw','beam_adjusted','dz_seed_m'}
        ids,root,raw,xyz=[data[k] for k in ('uid','lineage','raw','xyz')]
        assert ids.dtype==root.dtype==np.int64 and ids.shape==root.shape==(m['count'],)
        assert np.all(ids[1:]>ids[:-1]) and np.all((ids>=0)&(ids<m['next_uid']))
        assert np.all((raw>=0)&(raw<=198)&(raw%5!=4)) and np.all(data['row']>=0)
        assert np.all(data['near_m']>.15) and np.all(data['column_m']>.12)
        assert np.all(data['dz_seed_m']>.50) and np.all(data['beam_raw']>=12) and np.all(data['beam_adjusted']>=12)
        assert np.all((data['birth']>=0)&(data['birth']<=2000))
        if ck==start:
            positions=torch.searchsorted(uid,torch.from_numpy(ids).to(uid.device))
            assert np.array_equal(uid[positions].detach().cpu().numpy(),ids)
            assert np.array_equal(model._sgcm_lineage_ids[positions].detach().cpu().numpy(),root)
            assert np.array_equal(model.get_xyz[positions].detach().cpu().numpy(),xyz)
    return runtime,m,current,ids,root

def _local_method(native,runtime,screen):
    # Insert only one expression into the exact archived method. The source
    # gradients, candidate tests, field copies and postfix all stay native.
    method=native.__func__
    src=Path(method.__code__.co_filename)
    assert src==runtime/'engine/scene/gaussian_model.py' and _sha(src)==NATIVE
    assert method.__name__=='densify_and_clone'
    node,=ast.parse(textwrap.dedent(inspect.getsource(method))).body
    assert isinstance(node,ast.FunctionDef) and not node.decorator_list
    place,=[i for i,statement in enumerate(node.body) if isinstance(statement,ast.Assign)
            and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name)
            and statement.targets[0].id=='new_xyz']
    ref=node.body[place]
    assert ast.unparse(ref.value)=='self._xyz[selected_pts_mask]'
    insertion=ast.parse('selected_pts_mask = _screen_ordinary_clone(self, selected_pts_mask, time_clone)').body[0]
    node.body.insert(place,ast.copy_location(insertion,ref))
    scope=dict(method.__globals__,_screen_ordinary_clone=screen)
    exec(compile(ast.fix_missing_locations(ast.Module([node],[])),str(src)+'::fixed_uid_guard','exec'),scope)
    return types.MethodType(scope[method.__name__],native.__self__)

class _Gate:
    def __init__(self,model,ids,roots,enabled,begin,path):
        import torch
        self.model=model
        self.ids=torch.from_numpy(ids).to(model.research_uid.device)
        self.roots=torch.from_numpy(roots).to(model.research_uid.device)
        self.enabled=enabled;self.begin=begin;self.path=path
        self.history=[];self.closed=False
    def screen(self,model,selected,time_clone):
        import torch
        assert model is self.model and not time_clone and not model.t_grad and not self.closed
        step=int(model.abc_step);live=model.research_uid
        assert step>max(2000,self.begin) and step<15000 and step%100==0
        assert not self.history or step>self.history[-1]['step']
        assert live.ndim==1 and selected.shape==live.shape and selected.dtype==torch.bool
        assert live.device==self.ids.device and live.dtype==torch.int64 and len(live)>0
        # Native UID allocation appends monotonically. Index by UID after every
        # prune; defensively support a row permutation without changing the model.
        ordered=bool(torch.all(live[1:]>live[:-1]))
        if ordered:target=live
        else:
            target,order=torch.sort(live);assert torch.all(target[1:]>target[:-1])
        ix=torch.searchsorted(target,self.ids).clamp_max(len(target)-1)
        present=target[ix]==self.ids
        ix=ix[present] if ordered else order[ix[present]]
        assert torch.equal(live[ix],self.ids[present])
        assert torch.equal(model._sgcm_lineage_ids[ix],self.roots[present])
        would=ix[selected[ix]]
        conflict_ids=live[would].detach().cpu().tolist()
        initial=int(selected.sum().item())
        blocked=len(would) if self.enabled else 0
        if blocked:
            selected=selected.clone()
            selected[would]=False
            assert int(selected.sum().item())==initial-blocked
        event=dict(step=step,tracked_alive=len(ix),ordinary_candidates=initial,would_block=len(would),
                   blocked=blocked,submitted_to_native_postfix=initial-blocked,candidate_uid=conflict_ids)
        with self.path.open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        self.history.append(event)
        return selected
    def finish(self):
        assert not self.closed
        self.closed=True
        events=self.history
        total=sum(e['blocked'] for e in events)
        result=dict(status='ACTIVE' if total else 'NO_CLONES_BLOCKED',enabled=self.enabled,
            n_events=len(events),tracked_2k=len(self.ids),unique_eligible=len({i for e in events for i in e['candidate_uid']}),
            eligible_events=sum(e['would_block'] for e in events),blocked=total,
            submitted_to_native_postfix=sum(e['submitted_to_native_postfix'] for e in events),
            events_sha=_sha(self.path),contract_sha=_sha(self.path.with_name('clone_guard.json')))
        _write(self.path.with_name('clone_guard_finished.json'),result)
        return result

def install(model,*,anchor,mask,output,enabled,prefix=None):
    """Install on exactly one restored static RoadStatic instance.

    anchor: the restored R 2K checkpoint or a descendant SH state.
    prefix: original R 2K path when anchor is a descendant.
    mask: certified mask.npz. output: fresh job folder for logs.
    enabled=False observes decisions but leaves native selection unchanged.
    Return handle, call handle.finish() after the training segment.
    """
    assert type(enabled) is bool and 'densify_and_clone' not in vars(model)
    output=Path(output).absolute()
    assert J in output.parents and output.resolve()==output and output.is_dir()
    assert R1 not in output.parents and output!=R1 and output!=Path(mask).parent
    events=output/'clone_guard_events.jsonl'
    assert all(not f.exists() for f in (events,output/'clone_guard.json',output/'clone_guard_finished.json'))
    r,m,restore,ids,roots=_load(mask,anchor,prefix,model)
    gate=_Gate(model,ids,roots,enabled,restore['step'],events)
    method=_local_method(model.densify_and_clone,r,gate.screen)
    meta=dict(policy='Fixed UID only. Reevaluate membership after row changes. Pruned UIDs vanish. No inheritance or later geometric rescans. Native clone eligibility only, not approval for the subsequent native confidence and pruning gates.',
        enabled=enabled,mask=str(mask),mask_sha=m['mask_sha'],prefix=m['prefix'],prefix_sha=m['prefix_sha'],
        smoke=m['smoke'],resume_step=restore['step'],resume_sha=restore['sha256'],count=len(ids),script_sha=_sha(__file__),
        manifest_sha=_sha(Path(mask).parent/'manifest.json'),native=NATIVE)
    _write(output/'clone_guard.json',meta)
    events.touch(exist_ok=False)
    model.densify_and_clone=method
    return gate
