"""Do wide initial kernels dominate the image? Attribute measured contributions to source families."""
import sys,inspect,os,math
from pathlib import Path
import numpy as np
import seed_lineage as seed
import contribution as c
from contribution import sha, read, here, r, W, J, output
def measure(label):
    seed_tags,time0,world,mixed,separate,local,scale,cfg=seed.init()
    # Compute aggregate weights entirely in memory, using the verified full-scene compositor.
    ctx=dict(vars(c),save_bank={},pick={})
    src=inspect.getsource(c.compute)
    k=src.index("    output(here/")
    exec(src[:k]+"    return s,bank,cars\n",ctx)
    state,bank,cars=ctx['compute'](label)
    path={'Z25':J/'scale_z/25000/run/complete_025000.pt','A':J/'coord/trials/z1/job/formal_SH/complete_005000.pt',
       'P05':W/here.name/'P05/job/formal_SH/complete_005000.pt'}[label]
    assert cars==read(here/f'contribution_{label}.json')['actors']
    d,h,receipt=seed.load_state(path)
    assert h==state['info']['checkpoint']
    v=d['dynamic']
    tags=v[18].numpy().ravel()
    line=v[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    uid=d['unique_rows']['dynamic']['uid'].numpy()
    born=d['local']['dynamic']['birth'].numpy()
    alpha=r.expit(v[6].detach().numpy().ravel())
    stamp=v[7].detach().numpy().ravel()
    marked=stamp!=time0[line]
    assert (seed_tags[line]==tags).all()
    meta={}
    for name,w in bank.items():
        t=int(name[1:])+1;active=(tags==t)&(alpha>=1./255)
        assert np.array_equal(alpha[active],state['dyn'][t]['op'])
        ix=line[active];seed_mask=seed_tags==t
        alloc=np.bincount(ix,w,minlength=len(world))
        def share(s):return round(float(w[s].sum()/w.sum()),6)
        def med(x):
            idx=x.argsort()
            return round(float(x[idx[np.searchsorted(w[idx].cumsum(),w.sum()/2)]]*100),5)
        def ratio(a):return round(float(alloc[a].sum()/w.sum()),6)
        initial=float(world[seed_mask].mean())
        order=np.flatnonzero(seed_mask)[world[seed_mask].argsort()[::-1]]
        w10=order[:math.ceil(len(order)*.1)]
        # A direct test of the extent to which the highest depth-dependent scales dominate sparse projections.
        meta[name]=dict(n=int((tags==t).sum()),visible=int(active.sum()),seed=int(seed_mask.sum()),
           heldout_timestamps=int((np.rint((time0[seed_mask]+1.98)/.02).astype(int).clip(0,198)%5==4).sum()),
           init_world_cm_weighted_median=med(world[ix]),init_local_cm_weighted_median=med(local[ix]),
           sigma_cm_weighted_median=med(state['dyn'][t]['size']),world_largest_decile_mass=ratio(w10),
           world_double_mass=share(world[ix]>2*local[ix]),born_mass=share(born[active]>0),
           split_line_mass=share(marked[active]),core90_seeds=int(np.searchsorted(np.sort(alloc)[::-1].cumsum(),w.sum()*.9)+1),
           over5cm_mass=share(world[ix]>.05),mixed_actor_mass=share(mixed[ix]))
    raw=np.rint((time0+1.98)/.02).astype(int).clip(0,198)
    out=dict(label=label,source=sha(__file__),seed=sha(seed.__file__),compositor=sha(c.__file__),checkpoint=h,receipt=receipt,actors=meta,
          initialization_stamp=dict(sources=len(raw),unique=int(len(np.unique(raw))),heldout=int(np.count_nonzero(raw%5==4)),min=int(raw.min()),max=int(raw.max())),
          note='Summed T*alpha on both cameras of eligible sparse rays only. Initial RMS approximated on CPU. Original source time markers are audited separately from RGB and pose exposure. No rejection of rows by the trial metric.')
    output(here/f'family_{label}.json',out)
    print(label,out['initialization_stamp'],meta['a17'],flush=True)
if __name__=='__main__':measure(sys.argv[1])
