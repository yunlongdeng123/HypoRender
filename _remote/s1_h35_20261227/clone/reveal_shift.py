"""Counterfactual ground witness switchover under one fixed H15 deletion readout.
No edits to data, training or checkpoints. New targets require re-scoring all methods together.
"""
from entrances import *
import cv2
cv2.setNumThreads(1)
A=ROOT.parent.parent
pre=A/'s1_a3_visibility_20261225/records'
H=W/'s1_a3_visibility_20261225'
stage=A/'s1_median_seam_20261226/support_pair.py'
assert sha(stage)=='24b9d43a0fbc2a336a79cd358f7507c70f5d260a7d7c9c5c3804d10436d5437c'
code=stage.read_text()
exec(code[code.index('def project('):code.index('def historical(')])
def summarize(data):
    result={}
    mask1,mask2,z1,z2,alpha,Z=map(np.concatenate,zip(*data))
    common=mask1&mask2
    for name,m in [('old',mask1),('new',mask2),('old_common',common),('new_common',common)]:
        ref=z1 if name.startswith('old') else z2
        keep=m&(alpha>=.5)
        result[name]=dict(n=int(m.sum()),alpha50=int(keep.sum()),pass_count=int((keep&(abs(ref-Z)<=.15+.025*ref)).sum()),mae_if_alpha50=float(abs(ref[keep]-Z[keep]).mean()) if keep.any() else None)
    result.update(lost=int((mask1&~mask2).sum()),gained=int((~mask1&mask2).sum()),common=int(common.sum()),common_dz_above_15cm=int((common&(abs(z1-z2)>.15)).sum()),common_dz_q50_95=np.quantile(abs(z1[common]-z2[common]),[.5,.95]).tolist())
    return result
def main():
    t=time.time()
    path=H/'world_support.npz'
    assert sha(path)==read(pre/'reveal.json')['source']
    with np.load(path) as a:
        xyz=a['xyz'];raws=a['raws'].astype(int)
    assert set(raws)==set(train)
    q=xyz.astype(float).copy();q[:,2]+=shift[raws]
    vh=Path(cfg['front3_views'])
    assert sha(vh)==cfg['front3_views_sha256']
    views={(v['raw'],v['camera']):v for v in read(vh)}
    prep=read(pre/'pre.json')['views']
    blocks={};result=dict(points=len(xyz),source=sha(path),offsets=sha(ROOT/'space.json'),projector=sha(stage),rows=[],groups={},method='Fixed original H15 delete predictions. Only training-supported targets and their projections change. This sensitivity is not an ablation of retraining. Same per-raw world translation for source and target camera, train-raw interpolation for held views.')
    for i in (69,79,84,94,119,134,154,174,194):
        for k in ([1,3] if i<100 else [3]):
            key=f'{i:03}_{k}';name=prep[key]['camera'];p=H/f'pre/{key}.npz'
            assert sha(p)==prep[key]['sha']
            with np.load(p) as u:
                core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
            v=views[i,name]
            C=np.asarray(v['T_source_world_from_camera']).copy();C[2,3]+=shift[i]
            old,a=project(xyz,raws,i,v)
            new,b=project(q,raws,i,dict(v,T_source_world_from_camera=C.tolist()))
            h15=W/f's1_d_hires_20261227/hires/H15/depth/{i:03}_{name}.npz'
            assert sha(h15)==read(h15.with_suffix('.json'))['sha256']
            with np.load(h15) as f:
                alpha,z=[f[n].reshape(320,2,480,2).transpose(0,2,1,3)[core].reshape(-1,4).astype(float) for n in ('delete_alpha','delete_z')]
            block=(old[core],new[core],a[core],b[core],alpha.mean(1),(alpha*z).sum(1)/np.maximum(alpha.sum(1),1e-12))
            group=('front' if k==1 else 'right') if i<100 else 'late'
            blocks.setdefault(group,[]).append(block)
            result['rows'].append(dict(raw=i,camera=name,**summarize([block])))
            print(i,k,round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    for group,num in {'front':4434,'right':5133,'late':12163}.items():
        rec=summarize(blocks[group]);print(group,rec)
        assert rec['old']['n']==num
        result['groups'][group]=rec
    save(ROOT/'reveal_shift.json',result)
if __name__=='__main__':main()
