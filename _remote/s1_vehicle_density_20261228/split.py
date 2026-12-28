"""Change only the dynamic clone / spatial split boundary at native topology events."""
import json
RADIUS_M=.05
def install(tr,folder):
    import torch
    orig=tr.native.densify
    def physically_scaled(model,args,step,screen,visible,radii,extent,dynamic=False):
        if not dynamic or not(step>args.densify_from_iter and step<args.dynamic_densify_until_iter
            and step%args.densification_interval==0 and len(model.get_xyz)<args.dynamic_densify_until_num_points):
            return orig(model,args,step,screen,visible,radii,extent,dynamic)
        assert isinstance(model,tr.ResearchActors) and model.no_time_split and not model.t_grad
        assert model.percent_dense==.01 and model.contract and abs(extent-.9108505321772661)<1e-6
        scale=float(model.bank.scale)
        assert abs(scale*args.editable_raster_unit_scale-1)<1.e-6
        ids=list(args.dynamic_actor_ids)
        def count(tags):
            n=torch.bincount(tags.flatten(),minlength=1+max(ids)).tolist()
            return [n[i] for i in ids]
        before=count(model._actor_id)
        old=model.percent_dense
        saved=model.densify_and_prune
        log={}
        def record(threshold,*rest):
            avg=(model.xyz_gradient_accum/model.denom.clamp_min(1)).flatten()
            high=avg>=threshold
            radii=model.get_scaling.amax(1)
            # Validate both native formula and unit conversion on the actual actor coordinates.
            factor=(model.get_xyz.norm(dim=1)*extent-1).clamp_min(1)
            assert bool((factor==1).all())
            num=lambda mask:count(model._actor_id[mask])
            split=high & (radii>model.percent_dense*extent*(factor/extent))
            clone=high & ~split
            log.update(n=len(radii),qualified=num(high),would_split_legacy=num(high&(radii>old*extent*(factor/extent))),
                       split=num(split),clone=num(clone),with_grad=num(model.denom.flatten()>0))
            u=model.research_next_uid
            saved(threshold,*rest)
            assert model.research_next_uid-u==sum(log['clone'])+2*sum(log['split'])
            log['before_cap']=count(model._actor_id)
        model.percent_dense=RADIUS_M*scale
        model.densify_and_prune=record
        try:
            changed=orig(model,args,step,screen,visible,radii,extent,dynamic)
        finally:
            model.percent_dense=old
            del model.densify_and_prune
        assert changed and log
        log.update(step=step,actors=['a'+str(i-1) for i in ids],before=before,after=count(model._actor_id),
                   rejected_total=int(model.abc_rejected_births),native_m=old/scale,physical_m=RADIUS_M,scale=scale)
        with (folder/'topology.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
        return changed
    tr.native.densify=physically_scaled
