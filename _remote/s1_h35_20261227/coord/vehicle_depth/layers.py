"""Run after audit.py. CPU sparse full-depth camera replay plus leave-layer-out diagnostics."""
from replay import *
from collections import Counter
MODES=('all','solo','without_static','without_other','without_near','without_early','without_late')
def paired(seq):
    return {k:np.stack([v[k] for v in seq],axis=2) for k in seq[0]}
def readout(x,out,compact=False):
    ref=digest(x);gt=ref['gt'];tol=ref['tol']
    hit={};a={}
    for mode in MODES:
        covered=out[mode+'_alpha']>=.5
        ok=covered&(abs(out[mode+'_z']-gt)<=tol)
        hit[mode]=ok.all(1)
        a[mode]=hit[mode].sum(0).tolist()
    h=hit['all']
    assert abs(h.astype(int)-ref['hit'].astype(int)).sum()<=3
    data=dict(n=len(h),full_replay_flags_different=(h!=ref['hit']).sum(0).tolist(),
        solo_replay_flags_different=(hit['solo']!=ref['solo_hit']).sum(0).tolist(),passes=a)
    def change(which):
        lost=which=='lost';failing=int(lost)
        subset=ref[which];bad=subset[:,None]&~ref['ok'][:,:,failing]
        counts={mode:hit[mode][subset].sum(0).tolist() for mode in MODES}
        # Signed conditional error, additive per camera and layer.
        full=out['all_z']-gt
        assert np.max(abs(full-(out['owner_dz']+out['static_dz']+out['other_dz'])))<1.e-6
        keys=['owner','static','other','near','early','local','late']
        m=dict(n=int(subset.sum()),views=int(bad.sum()),by_camera=bad.sum(0).tolist(),passes=counts,
            signed_depth_m=mean(full[bad]),signed_contribution_m={k:mean(out[k+'_dz'][bad]) for k in keys},
            compositing_weight={k:mean(out[k][bad]) for k in keys})
        m['pass_lost_vs_recovered']={k:[int((subset&~hit[k][:,1-failing]).sum()),
            int((subset&hit[k][:,failing]).sum())] for k in MODES}
        if not compact and bad.any():
            m['top_origins']={k:[Counter(int(t) for t in out[k+'_origin'][bad,i] if t>=0).most_common(4)
                for i in range(2)] for k in ('near','early','late')}
            m['view_means']=[]
            for j in [0,1]:
                mask=bad[:,j]
                m['view_means'].append(dict(views=int(mask.sum()),signed_depth_m=mean(full[mask,j]),
                   solo_signed_depth_m=mean(ref['solo_err'][mask,j]),reference_m=mean(gt[mask,j]),
                   conditional_depth_terms={k:mean(out[k+'_dz'][mask,j]) for k in keys}))
        return m
    data['lost']=change('lost');data['gain']=change('gain')
    return data
def run(step):
    capture=HERE/f'capture_{step}.json'
    proof=read(capture);assert proof['source']==sha(HERE/'audit.py')
    records,groups,cert=load(step);assert cert==proof['hashes']
    outputs={k:[] for k in records}
    checks=[{},{}];meta=[];t=time.monotonic()
    for s in [0,1]:
        state=restore(step,s);meta.append(state['info'])
        for k,p in records.items():
            res,chk=packet(state,p,s)
            checks[s][k]=chk;outputs[k].append(res)
            print(s,k,[c['all_flip'] for c in chk],[c['solo_flip'] for c in chk],
                  round(max(c['z'][1] for c in chk if c['z']),5),round(time.monotonic()-t,1),flush=True)
        del state;gc.collect()
    assert not torch.cuda.is_initialized()
    quality=[]
    for s,bundle in enumerate(checks):
        views=[a for both in bundle.values() for a in both]
        per_field={}
        for key in ['z','solo_z','alpha','owner','static','solo_alpha']:
            present=[v[key] for v in views if v[key]]
            per_field[key]=dict(mean_of_view_means=float(np.mean([p[0] for p in present])),max_abs=float(max(p[1] for p in present)))
        quality.append(dict(views=len(views),all_flip=sum(v['all_flip'] for v in views),solo_flip=sum(v['solo_flip'] for v in views),
          details=per_field,nonzero_flips={k:[(x['all_flip'],x['solo_flip']) for x in vv] for k,vv in bundle.items() if any(x['all_flip'] or x['solo_flip'] for x in vv)}))
    print('CHECK',quality,flush=True)
    unions={k:paired(v) for k,v in outputs.items()}
    def summarize(keys,compact=False):
        obs=stack([records[k] for k in keys])
        vals={name:np.concatenate([unions[k][name] for k in keys]) for name in unions[keys[0]]}
        return readout(obs,vals,compact)
    result=dict(source=sha(__file__),engine=sha(HERE/'replay.py'),conic=sha(PROJECT),capture=sha(capture),
        step=step,hashes=cert,inputs=meta,replay=quality,groups={},units={})
    for name in groups:
        subset=[k for k,(row,_,_) in records.items() if name in ('all',row['actor'],row['pair'])]
        d=summarize(subset)
        result['groups'][name]=d
        print(name,d['passes'],flush=True)
    for k,row in records.items():
        if row[0]['actor'] in ('a3','a11','a17','a7'):result['units'][k]=summarize([k],True)
    result['notes']=[
        'CPU sparse replay with physical camera K and exposure time, actor pose from checkpoint including bounded correction, per-frame world translation only on Z arm. Comparisons are [H15, Z trial]. Counts are paired beams. Rays and eligibility fixed before diagnosis.',
        'All-depth tile 16 Gaussian projection with image covariance floor 0.3, alpha cutoff 1/255, opacity cap 0.99 and accumulated T cutoff 1e-4. Full and target-only GPU captures validate the CPU path. Replay view errors in optical Z are restricted to covered GPU samples.',
        'without_static keeps all dynamic nodes. without_other keeps target and static only. without_near omits static z<=min(10,GT/2). early/local/late static split by z around GT +/- (0.15+0.025 GT), near is a subset of early. GT-based masks explain direction and cannot be used for inference. Every omission recomputes transmittance. Counts are not additive.',
        'lost = H15 composed pass and Z composed miss. gain = opposite. passes in these subsets still follow [H15,Z] order. pass_lost_vs_recovered is [number leaving initially passing arm, number recovered in failing arm].',
        'signed contribution = sum(T alpha (Z_center-Z_ref)) / total alpha. Owner + static + other terms add to signed depth error. Means within lost/gain are over the failed camera samples at identical pixel locations on both arms. Positive is farther than LiDAR. Top origins counted by largest absolute static depth term per camera ray and bin, not by number of Gaussians.',
        'Co-visible sensor-supported vehicle rays, with no claim of unobserved geometry or a deployable removal rule. No training, rendering writes, or GPU work.']
    output(HERE/f'layers_{step}.json',result)
if __name__=='__main__':run(int(sys.argv[1]))
