"""Evaluate the two coordinate systems on both references with identical unmodified masks."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'clone'))
import reveal_shift as r
import numpy as np
cv2=r.cv2
job=r.W/here.parent.name
def targets():
    path=r.H/'world_support.npz'
    assert r.sha(path)==r.read(r.pre/'reveal.json')['source']
    with np.load(path) as a:
        xyz=a['xyz'];raws=a['raws'].astype(int)
    assert set(raws)==set(r.train)
    q=xyz.astype(float).copy();q[:,2]+=r.shift[raws]
    assert np.array_equal(np.asarray(r.read(job/'coord/scene/offsets.json')['dz_m']),r.shift)
    views={(v['raw'],v['camera']):v for v in r.read(r.cfg['front3_views'])}
    prep=r.read(r.pre/'pre.json')['views']
    for i in (69,79,84,94,119,134,154,174,194):
        for k in ([1,3] if i<100 else [3]):
            key=f'{i:03}_{k}';name=prep[key]['camera'];p=r.H/f'pre/{key}.npz'
            assert r.sha(p)==prep[key]['sha']
            with np.load(p) as u:
                core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
            v=views[i,name]
            C=np.asarray(v['T_source_world_from_camera']).copy();C[2,3]+=r.shift[i]
            old,a=r.project(xyz,raws,i,v)
            new,b=r.project(q,raws,i,dict(v,T_source_world_from_camera=C.tolist()))
            group=('front' if k==1 else 'right') if i<100 else 'late'
            yield group,i,name,core,(old[core],new[core],a[core],b[core])
def main():
    paths={'D05':job/'init_eval/D05','I05':job/'init_eval/I05','Z05':job/'coord/eval/Z05',
           'H15':r.W/'s1_d_hires_20261227/hires/H15','H20':job/'eval/20000'}
    blocks={k:{} for k in paths}
    for group,i,c,core,pts in targets():
        for tag,path in paths.items():
            p=path/'depth'/f'{i:03}_{c}.npz'
            assert r.sha(p)==r.read(p.with_suffix('.json'))['sha256']
            with np.load(p) as f:
                alpha,z=[f[n].reshape(320,2,480,2).transpose(0,2,1,3)[core].reshape(-1,4).astype(float) for n in ('delete_alpha','delete_z')]
            block=pts+(alpha.mean(1),(alpha*z).sum(1)/np.maximum(alpha.sum(1),1e-12))
            blocks[tag].setdefault(group,[]).append(block)
    out={k:{group:r.summarize(d) for group,d in v.items()} for k,v in blocks.items()}
    assert out['H15']==r.read(r.ROOT/'reveal_shift.json')['groups']
    for key,v in out.items():print(key,[a['new']['pass_count'] for a in v.values()])
    r.save(here/'records/dual_reference.json',dict(source=r.sha(Path(__file__)),base=r.sha(Path(r.__file__)),results=out))
if __name__=='__main__':main()

