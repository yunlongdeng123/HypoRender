"""Optional CPU-readable vehicle birth ledger for the B5/B6/B7 early-RGB experiments.

After position_lr.install, optional staged.install and early_rgb.install, call
lineage.install(tr, arm, out) exactly once, in each training child. No evaluation
hooks. Keep this file and early_rgb.py in timing/early. Pin both in each launch.
The .npz payloads are remote-only. steps.jsonl stores an event SHA and counts.
Read records in absolute step order from one formal trajectory only.

A value of 1 in gained means that removing the 960 contribution from the joint
screen gradient on this fixed trajectory would put the parent below threshold.
0 means above threshold in both cases. -1 is unknown after partial-window resume.
This diagnostic applies to the observed trajectory. confidence_rejected marks
child rejection by the native confidence filter, with -1 for an ambiguous marker.
Rejections also appear under native_prune and must only be counted once.
The 480 prefix before the first 960 frame is included in no_hr. Existing lo_norm
and hi_norm are measured only from hr_observed_from, not the full mixed window.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import early_rgb

HERE=Path(__file__).resolve().parent
ARMS=('B5','B6','B7')
REASONS=('keep','split_parent','native_prune','capacity_prune')
PIN={
    HERE/'early_rgb.py':'d5922a6121d053e31df572fe3b7e91fde0377f6a8f96970340430f704523d2fb',
    early_rgb.T/'code/models.py':'76f42b9637219a33b7a8e1954ba5e91dc3e905ff7990892f9ce31fc2bf76c465',
    early_rgb.T/'base_code/editable_models.py':'30615c55880e615e7c1e4181a84350d20024bd4a6e96d98dd7ea96a606aebe14',
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def uid_sha(a):
    return sha(np.asarray(a,dtype='<i8').tobytes())

def vector(x):
    return x.detach().reshape(-1).cpu().numpy().copy()

def check(x,msg):
    if not x:
        raise ValueError(msg)

def pack(meta,arrays):
    stream=io.BytesIO()
    np.savez(stream,meta=np.array(json.dumps(meta,allow_nan=False,sort_keys=True)),**arrays)
    return stream.getvalue()

def unpack(blob,digest):
    check(sha(blob)==digest,'birth ledger SHA mismatch')
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        return json.loads(str(z['meta'])),{k:z[k] for k in z.files if k!='meta'}

def _write(out,arm,step,data):
    folder=Path(out)/'lineage'
    folder.mkdir(exist_ok=True)
    path=folder/f'{arm}_{step:06d}.npz'
    with path.open('xb') as f:
        f.write(data)
    return str(path.relative_to(out))

class Event:
    def __init__(self,model,grid,args,step):
        assert model.surgery is None and model.no_time_split and not model.t_grad
        assert model.abc_step==step and grid.pending[0]==step
        self.stats=grid.pending[-1]
        self.grid=grid
        self.step=step
        self.old=len(model.get_xyz)
        self.next=int(model.research_next_uid)
        self.rejected=int(model.abc_rejected_births)
        self.thresh=float(args.densify_grad_threshold)*.5
        self.keys=[int(i) for i in args.dynamic_actor_ids]
        self.masks=[]
        # Native add_densification_stats increments both before append replaces them.
        self.acc,self.den=model.xyz_gradient_accum,model.denom

    def capture(self,m,keep):
        assert keep.dtype==torch.bool and keep.ndim==1 and len(keep)==len(m.research_uid)
        self.masks.append(vector(keep))
        if len(self.masks)>1:
            return
        n=self.old
        self.ids=vector(m.research_uid)
        self.actors=vector(m._actor_id)
        self.born=vector(m.abc_birth)
        win=self.grid.windows
        assert win is not None and len(win.no_hr)==n
        self.hr_start=win.start
        self.partial=win.prefix_may_contain_hr
        den=self.den.flatten()
        total=self.acc.flatten()
        assert len(total)==len(den)==n and torch.isfinite(total).all()
        avg=total/den.clamp_min(1)
        minus=win.no_hr/den.clamp_min(1)
        assert torch.isfinite(minus).all() and self.thresh>0
        self.hit=vector(avg>=self.thresh)
        self.without=vector(minus>=self.thresh)
        self.denominator=vector(den)
        self.observed=vector(win.count)
        self.avg=vector(avg)
        self.minus=vector(minus)
        # Read actual split parent removals. All other qualified parents cloned.
        split=~self.masks[0][:n]
        assert self.masks[0][n:].all() and not (split & ~self.hit).any()
        self.clones=np.flatnonzero(self.hit & ~split)
        self.splits=np.flatnonzero(split)
        # Native split uses repeat(2), so [A,B] produces [A,B,A,B].
        self.parent=np.concatenate((self.clones,np.tile(self.splits,2)))
        p=self.parent
        assert len(self.ids)==n+len(p) and (np.diff(self.ids)>0).all()
        assert np.array_equal(self.ids[n:],np.arange(self.next,self.next+len(p)))
        assert (self.born[n:]==self.step).all() and (self.born[:n]<self.step).all()
        assert np.array_equal(self.actors[n:],self.actors[p])
        # Copied appearance is independent of noisy positions, confidence and pruning.
        pick=torch.as_tensor(p,device=m._features_dc.device,dtype=torch.long)
        assert torch.equal(m._features_dc[n:],m._features_dc.index_select(0,pick))
        assert torch.equal(m._rotation[n:],m._rotation.index_select(0,pick))
        # The pinned confidence filter writes -30 to rejected child logits. Use
        # the actual cumulative counter to disambiguate parents already at -30.
        op=vector(m._opacity)
        self.marked=op[n:]==-30
        self.changed=op[n:]!=op[p]
        assert not (self.changed & ~self.marked).any()

    def finish(self,m):
        assert len(self.masks) in (2,3)
        n=self.old
        uid=self.ids
        born=self.born
        actor=self.actors
        alive=np.arange(len(uid))
        end=np.zeros(len(uid),np.uint8)
        for i,keep in enumerate(self.masks,1):
            assert len(keep)==len(alive)
            end[alive[~keep]]=i
            alive=alive[keep]
        assert np.array_equal(uid[alive],vector(m.research_uid))
        assert np.array_equal(actor[alive],vector(m._actor_id))
        assert int(m.research_next_uid)==self.next+len(self.parent)
        assert self.grid.windows is None and self.grid.pending is None
        stats=self.stats['dynamic_grid_window']
        assert stats['actors']==['a'+str(k-1) for k in self.keys]
        assert stats['hr_observed_from']==self.hr_start and self.partial==stats['partial_after_restore']
        def counts(a):
            return np.bincount(actor[:n],weights=a,minlength=max(self.keys)+1)[self.keys].astype(np.int64).tolist()
        gain=self.hit & ~self.without
        lost=~self.hit & self.without
        for field,x in [('qualified',self.hit),('gained',gain),('lost',lost),
                        ('denominator',self.denominator),('observed_hr_denominator',self.observed)]:
            assert counts(x)==stats[field],field
        p=self.parent
        k=np.arange(len(p))>=len(self.clones)
        reject=np.flatnonzero(end)
        miss=np.flatnonzero(lost) if not self.partial else np.empty(0,np.int64)
        flags=gain[p].astype(np.int8) if not self.partial else np.full(len(p),-1,np.int8)
        rejected=int(m.abc_rejected_births)-self.rejected
        assert self.changed.sum()<=rejected<=self.marked.sum()
        confidence=self.changed.astype(np.int8)
        if rejected==self.marked.sum():
            confidence[self.marked]=1
        elif rejected>self.changed.sum():
            confidence[self.marked & ~self.changed]=-1
        assert (end[n:][confidence==1]==2).all()
        arrays=dict(confidence_rejected=confidence,child_uid=uid[n:],parent_uid=uid[p],parent_birth=born[p],
            actor_id=actor[p],split=k,gained=flags,outcome=end[n:],
            avg=self.avg[p],avg_without_hr=self.minus[p],
            denominator=self.denominator[p].astype(np.int32),observed_hr=self.observed[p].astype(np.int32),
            lost_uid=uid[miss],lost_actor_id=actor[miss],lost_avg=self.avg[miss],
            lost_avg_without_hr=self.minus[miss],retired_uid=uid[reject],
            retired_reason=end[reject],retired_actor_id=actor[reject])
        meta=dict(schema=1,arm=self.grid.arm,step=int(self.step),before=n,after=len(alive),
            uid_before=uid_sha(uid[:n]),uid_after=uid_sha(uid[alive]),next_before=self.next,
            next_after=int(m.research_next_uid),hr_observed_from=self.hr_start,
            partial_after_restore=self.partial,threshold=self.thresh,reasons=REASONS,
            actor_label='a(actor_id-1)',confidence_rejected=rejected,
            clones=len(self.clones),split_parents=len(self.splits),children=len(p),
            gained_parents=None if self.partial else int(gain.sum()),
            lost_parents=None if self.partial else int(lost.sum()),
            gained_children=None if self.partial else int((flags==1).sum()),
            gained_kept=None if self.partial else int(((flags==1)&(end[n:]==0)).sum()),
            retired=[int((end==i).sum()) for i in (1,2,3)])
        return meta,arrays

def install(tr,arm,out):
    """Wrap the bound densifier last, without editing its gradients or masks."""
    if not __debug__:
        raise RuntimeError('Python assertions required')
    early_rgb.check_pins()
    assert all(sha(p.read_bytes())==h for p,h in PIN.items())
    assert arm in ARMS and Path(early_rgb.__file__).resolve()==HERE/'early_rgb.py'
    grid=tr._timing_rgb
    assert grid is tr.dual and grid.arm==arm and isinstance(grid,early_rgb.Grid)
    native=tr.native.densify
    assert not getattr(native,'_uid_ledger',False)
    assert native._staged==(arm in ('B6','B7'))
    source=sha(Path(__file__).read_bytes())
    def watch(model,args,step,screen,visible,radii,extent,dynamic=False):
        def run():
            return native(model,args,step,screen,visible,radii,extent,dynamic)
        if not dynamic or step<=args.densify_from_iter or step>=args.dynamic_densify_until_iter or step%args.densification_interval:
            return run()
        assert isinstance(model,tr.ResearchActors)
        assert (args.densify_from_iter,args.densification_interval,args.dynamic_densify_until_iter)==(500,100,15000)
        assert args.dynamic_densify_until_num_points==997952
        assert '_prune_optimizer' not in vars(model) and not torch.is_grad_enabled()
        event=Event(model,grid,args,step)
        prune=model._prune_optimizer
        def traced(keep):
            event.capture(model,keep)
            return prune(keep)
        model._prune_optimizer=traced
        try:
            changed=run()
        finally:
            del model._prune_optimizer
        assert bool(changed)==bool(event.masks)
        if changed:
            meta,arrays=event.finish(model)
            meta['source']=source
            data=pack(meta,arrays)
            rel=_write(out,arm,step,data)
            event.stats['vehicle_lineage']=dict(meta,file=rel,sha256=sha(data),bytes=len(data))
        return changed
    watch._staged=native._staged
    watch._uid_ledger=True
    tr.native.densify=watch
    return watch

class Replay:
    """Read one trajectory. Flags are indexed exactly like checkpoint dynamic rows.

    direct is the latest birth's gained flag. ancestry is 1 if any ancestor or
    the latest birth is known to depend on a 960 term, -1 if unknown, else 0.
    Supply the full history from the seeded state, never mix in smoke events.
    """
    def __init__(self,arm,seeds=672078):
        check(arm in ARMS,'unsupported arm')
        self.arm=arm
        self.step=0
        self.source=None
        self.next=seeds
        self.uid=np.arange(seeds,dtype=np.int64)
        self.direct=np.zeros(seeds,np.int8)
        self.ancestry=self.direct.copy()

    def apply(self,meta,a):
        check(meta['arm']==self.arm and meta['step']>self.step,'arm or step')
        check(self.source is None or self.source==meta['source'],'source changed')
        check(meta['schema']==1 and tuple(meta['reasons'])==REASONS,'schema')
        check(self.next==meta['next_before'] and uid_sha(self.uid)==meta['uid_before'],'prefix')
        new=a['child_uid']
        check(np.array_equal(new,np.arange(self.next,meta['next_after'])),'new UID')
        parents=np.searchsorted(self.uid,a['parent_uid'])
        check((parents<len(self.uid)).all() and np.array_equal(self.uid[parents],a['parent_uid']),'parent UID')
        d=a['gained']
        check(np.isin(d,[-1] if meta['partial_after_restore'] else [0,1]).all(),'attribution')
        base=self.ancestry[parents]
        inherited=np.where((base==1)|(d==1),1,np.where((base<0)|(d<0),-1,0)).astype(np.int8)
        joined=np.concatenate((self.uid,new))
        killed=np.searchsorted(joined,a['retired_uid'])
        check((killed<len(joined)).all() and np.array_equal(joined[killed],a['retired_uid']),'retired UID')
        status=np.zeros(len(joined),np.uint8)
        status[killed]=a['retired_reason']
        check(np.array_equal(status[len(self.uid):],a['outcome']),'post-prune children')
        keep=status==0
        check(uid_sha(joined[keep])==meta['uid_after'],'event UID digest')
        self.direct=np.concatenate((self.direct,d))[keep]
        self.ancestry=np.concatenate((self.ancestry,inherited))[keep]
        self.uid=joined[keep]
        self.source=meta['source']
        self.next=meta['next_after']
        self.step=meta['step']
        return self

    def align(self,uid,next_uid):
        check(self.next==next_uid and np.array_equal(self.uid,uid),'checkpoint UID order')
        return self.direct,self.ancestry

    def attribution(self,uid,next_uid,actor_ids,fields,bank,observations):
        """Join per-car arrays from actor_mass.inspect_state and actor_mass.replay.

        uid, next_uid and actor_ids must all come from that same complete state.
        bank uses only rows with alpha >= 1/255. Mass is camera-beam transmission
        times alpha, conditional on the target actor. No paired beams => None.
        """
        direct,ancestry=self.align(uid,next_uid)
        tags=np.asarray(actor_ids).ravel()
        check(tags.shape==self.uid.shape and np.isin(tags,list(fields)).all(),'checkpoint actors')
        result={}
        for t,(birth,alpha,_) in fields.items():
            take=tags==t
            check(len(alpha)==len(birth)==take.sum(),'actor order')
            keep=alpha>=1./255
            w=np.asarray(bank[t])
            check(w.shape==(2,int(keep.sum())) and np.isfinite(w).all() and (w>=0).all(),'beam mass')
            check(observations[t] or not w.any(),'unobserved actor mass')
            def subset(mask):
                vals=w[:,mask[keep]]
                def share(num,den):
                    return float(num/den) if den>0 else None
                return dict(n=int(mask.sum()),mass_share=share(vals.sum(),w.sum()),
                            front_share=share(vals[0].sum(),w[0].sum()),
                            side_share=share(vals[1].sum(),w[1].sum()))
            result['a'+str(int(t)-1)]=dict(n=len(birth),observations=int(observations[t]),
                direct=subset(direct[take]==1),ancestry=subset(ancestry[take]==1),
                unknown_direct=subset(direct[take]<0),unknown_ancestry=subset(ancestry[take]<0))
        return result

def read_event(out,row):
    """Read an event next to the verified steps.jsonl for a single training leg."""
    rec=row['stats']['vehicle_lineage']
    check(rec['arm'] in ARMS and rec['step']==row['step'],'event label')
    key='lineage/{}_{:06d}.npz'.format(rec['arm'],row['step'])
    check(rec['file']==key,'event path')
    data=(Path(out)/key).read_bytes()
    check(len(data)==rec['bytes'],'event bytes')
    meta,arrays=unpack(data,rec['sha256'])
    check(meta=={k:v for k,v in rec.items() if k not in ('sha256','bytes','file')},'event metadata')
    return meta,arrays
