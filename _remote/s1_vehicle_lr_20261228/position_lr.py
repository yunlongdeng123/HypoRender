"""One treatment only. Leave config, TrackBank and static optimizers intact."""
import math,json
from pathlib import Path
INITIAL=.00016
END=.0000016
STEPS=30000
def schedule(step,multiplier=1):
    x=min(max(step/STEPS,0.),1.)
    return math.exp(math.log(INITIAL*multiplier)*(1-x)+math.log(END)*x)
def emit(file,row):
    with file.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
def install(tr,out):
    import torch
    out=Path(out)
    cls=tr.ResearchActors
    native=cls.update_learning_rate
    assert not getattr(native,'_hooked',False)
    # The unmodified setup and restore probes still describe the original model.
    # Replace exactly the position schedule at step entry, including after restore.
    ctx={}
    def update(model,iteration):
        groups={x['name']:x for x in model.optimizer.param_groups}
        if not ctx:
            parent=model.xyz_scheduler_args
            for t in (0,1,iteration,10000,30000,35000):
                assert abs(parent(t)-schedule(t,10))<1e-12,(t,parent(t),schedule(t,10))
            assert groups['xyz']['params'][0] is model._xyz
            if iteration>1:assert abs(groups['xyz']['lr']-schedule(iteration-1))<1e-12
            ctx.update(old=parent,first=iteration)
            model.xyz_scheduler_args=schedule
            if iteration==1:
                ctx['original']=model._xyz.detach().clone()
                ctx['ids']=model._actor_id.detach().clone()
        before={k:g['lr'] for k,g in groups.items() if k!='xyz'}
        native(model,iteration)
        assert all(groups[k]['lr']==v for k,v in before.items())
        lr=float(groups['xyz']['lr'])
        assert abs(lr-schedule(iteration))<1e-13
        if iteration==ctx['first'] or iteration%500==0 or iteration in (101,301,600,611,2001):
            emit(out/'lr.jsonl',dict(step=iteration,base=float(ctx['old'](iteration)),actual=lr,nominal_cm=lr*100/model.bank.scale,other=before))
        if iteration in (101,301,600) and 'original' in ctx:
            with torch.no_grad():
                assert torch.equal(ctx['ids'],model._actor_id)
                diff=100*torch.linalg.vector_norm(model._xyz.detach()-ctx['original'],dim=-1)/model.bank.scale
                row={}
                for t in sorted(set(ctx['ids'].flatten().tolist())):
                    x=diff[ctx['ids'].flatten()==t]
                    row[f'a{int(t)-1}']=dict(n=len(x),median_cm=float(x.median()),over50=int((x>50).sum()))
                emit(out/'before_growth.jsonl',dict(completed_updates=iteration-1,actors=row))
                if iteration==600:del ctx['original'],ctx['ids']
    update._hooked=True
    cls.update_learning_rate=update
    densify=tr.native.densify
    def observe(model,args,step,screen,visible,radii,extent,dynamic=False):
        if not dynamic or not (args.densify_from_iter<step<args.dynamic_densify_until_iter
          and step%args.densification_interval==0 and len(model.get_xyz)<args.dynamic_densify_until_num_points):
            return densify(model,args,step,screen,visible,radii,extent,dynamic)
        ids=list(args.dynamic_actor_ids)
        def count(tags):
            n=torch.bincount(tags.flatten(),minlength=1+max(ids)).tolist()
            return [n[int(i)] for i in ids]
        start=count(model._actor_id)
        saved=model.densify_and_prune
        log=dict(step=step,before=start,actors=['a'+str(int(i)-1) for i in ids],n=sum(start))
        def readout(threshold,*rest):
            high=(model.xyz_gradient_accum/model.denom.clamp_min(1)).flatten()>=threshold
            factor=(model.get_xyz.norm(dim=1)*extent-1).clamp_min(1)
            assert model.percent_dense==.01 and bool((factor==1).all())
            div=high & (model.get_scaling.amax(1)>model.percent_dense*extent*(factor/extent))
            log.update(qualified=count(model._actor_id[high]),split=count(model._actor_id[div]),clone=count(model._actor_id[high & ~div]))
            uid=model.research_next_uid
            saved(threshold,*rest)
            assert model.research_next_uid-uid==sum(log['clone'])+2*sum(log['split'])
            log['before_cap']=count(model._actor_id)
        model.densify_and_prune=readout
        try:changed=densify(model,args,step,screen,visible,radii,extent,dynamic)
        finally:del model.densify_and_prune
        assert changed
        log.update(after=count(model._actor_id),rejected_total=int(model.abc_rejected_births))
        emit(out/'topology.jsonl',log)
        return changed
    tr.native.densify=observe
