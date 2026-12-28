"""Read-only UID-matched lifetimes and post-Adam multipliers. No in-place pruning."""
import gc, gzip
import audit_series as a
from audit_series import np, torch, read, save, sha, expit, here
steps=[2000,5000,10000,15000,20000,25000]
root=a.b.R
cfg=read(root/'config_C.json')
assert cfg['ablation_spatial'] and cfg['ablation_annealing']
def digest(v):return np.round(np.percentile(v,[10,50,90]),6).tolist() if len(v) else []
def state(step):
    file=a.a.path(step)/f'complete_{step:06d}.pt'
    assert sha(file)==read(here/f'track_{step}.json')['checkpoint']
    with (gzip.open if file.open('rb').read(2)==b'\x1f\x8b' else open)(file,'rb') as fd:
        z=torch.load(fd,map_location='cpu',weights_only=False)
    tag=z['dynamic'][18].ravel().numpy()
    h=z['local']['dynamic']
    op=expit(z['dynamic'][6].detach().reshape(-1).numpy())
    g,h0,w=[cfg['ablation_'+k] for k in ('confidence_floor','stable_geometry_floor','birth_warmup')]
    c=h['confidence'].numpy()
    warm=np.exp(-(step-h['birth'].numpy())/w)
    mult=(g+(1-g)*c)*np.clip(np.maximum(warm,h['error'].numpy()),h0,1.)
    v=z['dynamic'][14]
    group=next(k for k in v['param_groups'] if k['name']=='opacity')
    assert len(group['params'])==1 and group['lr']==cfg['opacity_lr']
    zero=v['state'][group['params'][0]]['exp_avg_sq'].numpy().ravel()==0
    assert mult.shape==zero.shape==op.shape==tag.shape and np.isfinite(mult).all()
    print(step,len(op),digest(mult),flush=True)
    return tag,z['unique_rows']['dynamic']['uid'].numpy(),op,mult,zero
def group(op,mul,zero):
    out=dict(n=op.shape[1],gates={})
    close=abs(op-.01)<.001
    through=close.all(axis=0)
    out.update(always_near1=int(through.sum()),never_left_dead_10k=int((op[2:]<1./255).all(axis=0).sum()),
        near1_25k=int(close[-1].sum()),near1_25k_with_moments=int((close[-1]&~zero[-1]).sum()),
        always_near1_zero_second_moment_25k=int((through&zero[-1]).sum()))
    for j,s in enumerate(steps):
        out['gates'][str(s)]=dict(multiplier=digest(mul[j]),near1_multiplier=digest(mul[j][close[j]]),median_alpha=float(np.median(op[j])))
    out['policies']={}
    for label,cut in [('raster',1./255),('half',.005),('one',.01),('five',.05)]:
        below=op<cut
        rows={}
        # Dates are decision times. No future information participates in membership.
        for ids in ((1,),(2,),(2,3),(3,4),(2,3,4)):
            end=ids[-1]
            eligible=below[list(ids)].all(axis=0)
            future=op[end+1:,eligible]
            recover=np.any(future>=cut,axis=0)
            rows['+'.join(f'{steps[j]//1000}K' for j in ids)]=dict(n=int(eligible.sum()),
                later_recovered=int(recover.sum()),later_reached_raster=int((future>=1./255).any(axis=0).sum()),
                later_above5=int((future>.05).any(axis=0).sum()),final_near1=int(close[-1,eligible].sum()))
        out['policies'][label]=rows
    return out
def main():
    records=[]
    for step in steps:
        t,u,*v=state(step)
        if records:assert np.array_equal(u,uid) and np.array_equal(t,tags)
        else:
            uid=u.copy();tags=t.copy()
            assert len(np.unique(uid))==len(uid)
        records.append(v)
        gc.collect()
    cols=[np.stack(q) for q in zip(*records)]
    actors={}
    for name in a.keys+['all']:
        mask=tags==int(name[1:])+1 if name!='all' else tags>0
        result=group(*(x[:,mask] for x in cols))
        ref=read(here/'track_25000.json')['actors'][name]
        assert result['n']==ref['n'] and result['near1_25k']==ref['near1']
        actors[name]=result
    save(here/'lifetimes.json',dict(steps=steps,uid_same_order=True,source=sha(__file__),confidence=sha(root/'base_code/confidence.py'),
        config=sha(root/'config_C.json'),checkpoints=[read(here/f'track_{s}.json')['checkpoint'] for s in steps],actors=actors,
        protocol='Baseline only. Near 1% means abs(opacity-.01)<.001. Gate equals post-Adam geometry multiplier reconstructed at each snapshot. Raster, half, one and five test strict <1/255, <.005, <.01 and <.05. Cohorts use only listed decision steps. Follow-up counts any subsequent observed snapshot. No retraining or actual pruning.'))
if __name__=='__main__':main()
