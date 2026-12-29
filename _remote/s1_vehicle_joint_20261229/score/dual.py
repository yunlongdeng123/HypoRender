"""Compare deletion support in both the old coordinates and Z05-corrected coordinates."""
from bridge import *
k.single()
import dual_reference as prior
import numpy as np
r=prior.r
CACHE=k.W/'s1_vehicle_density_20261228/score/road_reference'
def targets():
    manifest=CACHE/'manifest.json'
    assert sha(manifest)=='56a55466bdc2fc6dd35aabd1aa35d3240b2aa1825df576040912046f33a146d7'
    mem=read(manifest)
    assert len(mem['refs'])==13
    for item in mem['refs']:
        i,c=item['raw'],item['camera']
        assert (i,c) in k.ROAD
        path=CACHE/(k.stem(i,c)+'.npz')
        assert sha(path)==item['sha']
        with np.load(path,allow_pickle=False) as f:
            yield item['group'],i,c,f['core'],tuple(f[n] for n in ('old','new','z0','z1'))
def pool(groups):
    out={}
    for key in ('old','new','old_common','new_common'):
        cells=[g[key] for g in groups.values()]
        n=sum(g['n'] for g in cells)
        cover=sum(g['alpha50'] for g in cells)
        hits=sum(g['pass_count'] for g in cells)
        mae=sum((g['mae_if_alpha50'] or 0.)*g['alpha50'] for g in cells)/cover if cover else None
        out[key]=dict(n=n,covered=cover,good=hits,mae_m=mae)
    return out
def main(t):
    configure(t)
    arm0=arm(t)
    blocks={}; rows=[]
    for group,i,c,core,pts in targets():
        path=arm0.root/'depth'/(k.stem(i,c)+'.npz')
        assert sha(path)==arm0.info['depth'][path.name]==read(path.with_suffix('.json'))['sha256']
        with np.load(path,allow_pickle=False) as f:
            alpha,z=[f[n].reshape(320,2,480,2).transpose(0,2,1,3)[core].reshape(-1,4).astype(float) for n in ('delete_alpha','delete_z')]
        block=pts+(alpha.mean(1),(alpha*z).sum(1)/np.maximum(alpha.sum(1),1e-12))
        blocks.setdefault(group,[]).append(block)
        rows.append(dict(group=group,raw=i,camera=c,**r.summarize([block])))
    out={g:r.summarize(v) for g,v in blocks.items()}
    if t=='A':
        previous=B/'coord/records/dual_reference.json'
        assert sha(previous)=='e0808b7f08890e299ea9833ebb2298b33e456d7866090084978e46de5197869f'
        assert out==read(previous)['results']['Z05']
    pooled=pool(out)
    dest=X/'records'/t/'dual.json'
    save(dest,dict(source=sha(__file__),label=t,manifest=arm0.manifest,checkpoint=arm0.checkpoint,
        targets=sha(CACHE/'manifest.json'),groups=out,rows=rows,pooled=pooled,
        convention='Repeated training road support in the eroded a3 core. New applies the per-time world Z offset to witnesses and cameras. No post-edit dense ground truth.'))
    print('PASS dual',t,pooled,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main(sys.argv[1])

