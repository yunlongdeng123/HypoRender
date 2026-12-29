"""Pure observation of a capacity event after native pruning. No training writes.
All return values are counts/amplitudes. Age is defined before this event.
The eight-row reserve is a shadow calculation for surviving old rows only.
It is an upper-bound eligibility test. It never creates or reassigns points.
"""
import numpy as np

def summarize(row,uid,owner,birth,scores,mask,actors,start):
    n=len(uid)
    assert n>row['cap'] and all(a.shape==(n,) for a in (owner,birth,scores,mask))
    assert mask.dtype==np.bool_ and mask.sum()==n-row['cap'] and row['cap']>0
    new=uid>=start
    assert np.array_equal(new,birth==row['step'])
    lo=scores[mask].max()
    hi=scores[~mask].min()
    assert lo<=hi and np.all(np.isfinite(scores))
    low=scores<lo
    tie=scores==lo
    def counts(sel):
        return dict(before=int(sel.sum()),cut=int((sel&mask).sum()),below=int((sel&low).sum()),
                    tied=int((sel&tie).sum()),tied_cut=int((sel&mask&tie).sum()))
    olds=counts(~new)
    news=counts(new)
    # The stable native tie order is increasing row index. Reverse only at the boundary.
    eq=np.flatnonzero(tie)
    n_cut=int(mask[eq].sum())
    assert mask[low].all() and not mask[scores>lo].any() and np.array_equal(eq[mask[eq]],eq[:n_cut])
    swaps=min(n_cut,len(eq)-n_cut)
    reverse=mask.copy()
    reverse[eq]=False
    reverse[eq[-n_cut:]]=True
    assert reverse.sum()==mask.sum()
    reserve=np.zeros(n,dtype=bool)
    by={}
    for key in actors:
        a='a'+str(int(key)-1)
        ix=np.flatnonzero(owner==key)
        old=ix[~new[ix]]
        # Rank the small reserve by alpha, then original UID. No RNG or tensor mutation.
        keep=old[np.argsort(-scores[old],kind='stable')[:8]]
        reserve[keep]=True
        vals=scores[ix]
        by[a]=dict(before=int(len(ix)),cut=int(mask[ix].sum()),old_before=int(len(old)),old_cut=int(mask[old].sum()),
                   below=int(low[ix].sum()),tied=int(tie[ix].sum()),tied_cut=int((mask[ix]&tie[ix]).sum()),
                   alpha_min=float(vals.min()) if len(ix) else None,alpha_max=float(vals.max()) if len(ix) else None,
                   alpha_median=float(np.median(vals)) if len(ix) else None,
                   reverse_tie_after=int((~reverse[ix]).sum()))
    assert sum(z['before'] for z in by.values())==n
    added=np.flatnonzero(mask&reserve)
    candidates=np.flatnonzero(~mask&~reserve)
    shadow=mask.copy()
    shadow[added]=False
    displaced=candidates[np.argsort(scores[candidates],kind='stable')[:len(added)]] if len(added) else candidates[:0]
    shadow[displaced]=True
    assert len(added)==len(displaced) and shadow.sum()==mask.sum() and not shadow[reserve].any()
    for key in actors:
        v=by['a'+str(int(key)-1)]
        v['reserve_add']=int((owner[added]==key).sum())
        v['reserve_pay']=int((owner[displaced]==key).sum())
        v['reserve_after']=v['before']-v['cut']+v['reserve_add']-v['reserve_pay']
    return dict(step=int(row['step']),cap=int(row['cap']),old=olds,new=news,cut_max=float(lo),
                kept_min=float(hi),tie_crosses=bool(lo==hi),reverse_tie_swaps=int(swaps),
                reverse_tie_old_cut=int((reverse&~new).sum()),reserve_swaps=len(added),
                reserve_displaced_new=int(new[displaced].sum()),by_actor=by)
