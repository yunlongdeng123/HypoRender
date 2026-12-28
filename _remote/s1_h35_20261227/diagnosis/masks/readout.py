"""Combine CPU probes and the training schedule. No loss values inferred from checkpoints."""
from timeline import *
def ratio(a,b):
    return round(float(a/b),6) if b else None

def temporal(rs,hs,lo,hi):
    count=Counter()
    for r in rs:
        v=r['stats'];steps=[x for x in hs[r['raw'],r['camera']] if lo<=x<=hi]
        for j in steps:
            count['updates']+=1
            f=4 if j<=10000 else 1
            count['gt_pixels480eq']+=v['gt'] if j<=10000 else v['gt_sub']/4
            count['identity_views']+=int(v['identity']>0)
            count['identity_pixels']+=v['identity']
            for k in ('rays','rgb','dyn_rgb','id','suppressed','ref','ref_suppressed','depth','depth_30','depth_far'):
                count[k]+=v[k]
            # At dynamic contribution p=.5, dL/dp = +100/HW on a valid false negative.
            # Per independent image-space coordinates. Aggregate before network/renderer Jacobians.
            count['suppress_l1_at_visible_half']+=100*v['ref_suppressed']/153600
            count['identity_l1_at_visible_half']+=.1*min(1.,j/2000)*v['id_grad_before_weight']
            for tag in ('near','far','match'):
                count['invdepth_dLdz_l1_'+tag]+=.1*math.exp(-j/8000)*v[tag+'_grad_before_weight']
    return {k:round(v,9) if isinstance(v,float) else v for k,v in count.items()}
def metrics(v):
    return dict(views=v['nobs'],nearest_box_cells=v['rays'],
        global_rgb=ratio(v['rgb'],v['rays']),dyn_rgb=ratio(v['dyn_rgb'],v['rays']),identity=ratio(v['id'],v['rays']),
        masked_invalid=ratio(v['invalid'],v['rays']),negative=ratio(v['suppressed'],v['rays']),
        nonzero_depth=ratio(v['depth'],v['rays']),within_30cm=ratio(v['depth_30'],v['rays']),
        depth_far_mean_m=ratio(v['bad_depth_far_excess_m'],v['depth_far']),
        gt_pixels=v['gt'],positive_depth_gt=v['gt_target'],behind_padded_box=v.get('slab_far',0),
        right_rectified_or_front_physical_ref=v['ref'],
        ref_alpha_suppression=ratio(v['ref_suppressed'],v['ref']))
def run():
    hist,t=logs()
    assert t['first_cap']==1200 and t['later_below']==0
    assert read(out/'verify.json')['status']=='passed'
    x=read(out/'results.json');front=read(out/'front.json')['rows']
    controls=read(out/'controls.json')
    groups={};traces={};controls_short={}
    for n,raws in focal.items():
        for c in 'FR':
            k=names[n]+'_'+c
            keep=[r for r in x['rows'] if r['camera']==c and r['actor']==names[n]]
            assert sorted(r['raw'] for r in keep)==sets[n]
            assert x[k]['gt_sub']==4*x[k]['gt'] and x[k]['high_dyn']==4*x[k]['dyn_rgb'] and x[k]['high_rgb']==4*x[k]['rgb']
            groups[k]=dict(rates=metrics(x[k]),by_stage={f'{lo}_{hi}':temporal(keep,hist,lo,hi) for lo,hi in [(1,1200),(1201,10000),(10001,20000)]})
            if c=='F':
                checks=[r for r in front if r['actor']==names[n]]
                groups[k]['rectified_semantic_to_legacy']={a:sum(r[a] for r in checks) for a in ('aligned_gt','core_missed','used_static','wrong')}
            for target in raws:
                q=[r for r in keep if near(r['raw'],[target])]
                assert len(q)==4
                z=Counter()
                for r in q:z.update(r['stats'])
                early=temporal(q,hist,1,1200)
                traces[k+'_'+str(target)]={t:z[t] for t in 'rays rgb dyn_rgb id ref ref_suppressed depth depth_30 depth_far'.split()}
                traces[k+'_'+str(target)]['first1200_updates']=early['updates']
    for k,v in controls.items():
        if v['rays']>=500:controls_short[k]=metrics(v)
    s=dict(scene='065',method='Z20',run='python -B run.py && python -B front.py && python -B verify.py && python -B readout.py',
           sample='For each evaluation time use the four TRAIN raws at distance 1 or 2. No heldout targets. Each projected pixel contributes once per actor/view, irrespective of hit multiplicity. Stage totals count sampled occurrences in steps.jsonl.',
           time_shift='Rigid actor centers queried directly using camera time in CanonicalActors.editable_raster_state even when the stochastic time_shift is non-null.',
           definitions=dict(
             rgb='Global RGB support. dyn_rgb is extra masked render_d RGB, weight 5. identity is owner core erode radius 2, >=8 pixels. Labels derived on 480. 960 repeats each mask pixel 2x2, AND lens validity. Checked for focal pixels.',
             rays='Per-frame historical LiDAR returns inside the measured unexpanded 3D track box, projected nearest after rejecting all-source nearer returns. Overlapping boxes excluded. Front uses actual training camera, right uses corrected exposure interpolation from train-only boxes. This is a physical proxy, not an annotated surface or a model render.',
             ref='Front additionally requires same-instance rectified vehicle semantics eroded 2px after interpolating box motion to exposure. Right uses the training semantic+actor core and is NOT an independent semantic check. Cross-camera comparisons use rays, not ref.',
             depth='Positive combined inverse-depth target. ±30cm compared with nearest projected same-box cell. slab_far counts positive targets within label mask and behind a +25cm OBB exit at pixel center. Front uses actual training pose. Right OBB uses next training raw if raw+1 held out.',
             low_high='Only global, sky, dynamic and static RGB change to 960. Sparse depth, union occupancy, identity, geometry and projection losses remain 480. Side road additions are static RGB only. D median/surface route static only.',
             front='Independent check on actual historical image plane. Warp eroded (3px) physical front semantic vehicle + projected instance to historical coordinates via native Brown calibration. used_static = missed pixels overlapping logged static-depth eligibility.',
             controls='Across full 160 training raws, include actor-view with >=20 projected nearest box cells. Report groups with >=500 total cells. Not matched for distance, camera FOV or occlusion.'),
           probe_conditions=dict(
             visibility='At predicted visible DYNAMIC contribution .5. Observed training label 0 pushes down (+100/153600), label 1 pushes up (-100/153600), invalid gives 0. dL/dp is for the summed visible dynamic contribution, not individual Gaussian opacity. Confirmed with actual loss function. For p=.9 on false negatives the suppression derivative is +180/153600.',
             identity='Independent owner derivative at predicted owner .5 on matching ray cores. Weight .1*min(1,step/2000), normalized by supervised actor count and own core size.',
             depth='dL/dz per physical metre at measured car range assuming fully opaque composite. 0 target gives 0, far >.30m gives negative derivative, near <−.30m positive. match bin reports upper bound on magnitude (includes exact matches). Each L1 total is a sum across independent image variables BEFORE network Jacobian, NOT optimizer gradients or comparable between different units.',
             sparse_decay={s:round(.1*math.exp(-s/8000),8) for s in [1,1200,10000,20000]},zero_tgt_checked=len(x['check']),
             dL_dVisibleDynamic_if_half_and_md0=100/153600,
             dL_dMetricZ_if_far_and_opaque={s:{z:round(-.1*math.exp(-s/8000)*scale/(z*scale+1e-5)**2/153600,12) for z in (5,10,20)} for s in (1200,10000,20000)}),
           sample_count_fields=['total','distinct_train_observations','minimum_repetitions','maximum_repetitions'],
           focus=groups,windows=traces,control=controls_short,
           data_sha256={str(p):sha(p) for p in [D/'config_C.json',D/'code/train.py',D/'code/route.py',base/'pair_losses.py',base/'front3_data.py',base/'confidence.py',base/'ablation_models.py',
               D/'engine/utils/paper_losses.py',D/'engine/utils/hybrid30k_losses.py',HR/'dual.py',HR/'extend.py',B/'scale_z/train_z.py',
               MV/'code/prepare_lidar.py',MV/'code/prepare_masks.py',S/'views.json',LR/'confidence_receipt.json',out/'results.json',out/'verify.json',out/'timeline.json',out/'controls.json',out/'front.json']})
    (out/'diagnosis.json').write_text(json.dumps(s,separators=(',',':')))
    for k,g in groups.items():
        print(k,g['rates'])
        for st,v in g['by_stage'].items():print(st,'views/id, first-ray-counts and fneg',*[v[t] for t in ['updates','identity_views','rays','rgb','dyn_rgb','id','ref_suppressed','depth','depth_30']])
    print('conditional dLdz',s['probe_conditions']['dL_dMetricZ_if_far_and_opaque'])
if __name__=='__main__':run()

