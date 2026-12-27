"""a3 deletion: score 960x640 renders using identical fixed 480x320 road witnesses.
Run with drivingeditor Python -Bu hires_reveal.py. No CUDA or training dependencies.
"""
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
from pathlib import Path
import cv2,numpy as np,json,hashlib
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'s1_d_scale_20261227'
sys.path.insert(0,str(OLD/'geometry'))
from evaluate_road import witnesses, m, sp
assert __debug__ and not Path('/dev/nvidia0').exists()
W=m.W
G=W/HERE.name
REC=HERE/'records'
LABELS=('D15','H15')
CATEGORIES={'front':4434,'right':5133,'late':12163}
PINS={OLD/'geometry/deletion.py':'58496792fced629bea77591f889ed7ee3f43f2c091a2098d916ea832d649b0c0',
      OLD/'geometry/evaluate_road.py':'dd2dbf1929816dd3f0134e7b0c0c7eb0010d597023c0e58ae0734f58a3d927d0',
      OLD/'records/deletion.json':'e4c9acf954794a2fc1cf9205a777e137fa313b0fd360fd7ec85a9f6da041f7f0',
      Path(sp.__file__):'24b9d43a0fbc2a336a79cd358f7507c70f5d260a7d7c9c5c3804d10436d5437c'}
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def mean(x):return float(x.mean(dtype='d')) if x.size else None
def cnt(x):return int(x.sum())

def pool(alpha,z):
    # Four disjoint subrays per coarse cell. Mean transmittance across area,
    # never a serial product. Reconstruct premultiplied Z before normalizing.
    denom=alpha.sum(-1)
    a=1-(1-alpha).mean(-1)
    q=(alpha*z).sum(-1)/np.maximum(denom,1.e-12)
    assert np.allclose(a,alpha.mean(-1),atol=1e-14,rtol=0)
    return a,q

def compare(a,z,ref,core_a):
    # axes: methods, coarse pixels, optional subpixels.
    fa,fz=a,z
    a,z=pool(a,z)
    ca=1-(1-core_a).mean(-1)
    err=z-ref
    tol=sp.tol(ref)
    high=a>=.5
    pair=high.all(0)
    hit=high&(abs(err)<=tol)
    fine=(fa>=.5)&(abs(fz-ref[None,:,None])<=tol[None,:,None])
    weak=a<.1
    out=dict(core=ca.shape[1],supported=ref.size,all_high=cnt(pair),by_method={},
             paired=dict(lost=cnt(hit[0]&~hit[1]),gain=cnt(hit[1]&~hit[0]),retained=cnt(hit[0]&hit[1]),
                         new_weak=cnt(weak[1]&~weak[0]),restored=cnt(weak[0]&~weak[1])))
    for j,n in enumerate(LABELS):
        n_pass=fine[j].sum(-1)
        q=dict(weak=cnt(ca[j]<.1),weak_supported=cnt(weak[j]),strong_supported=cnt(hit[j]),
               high_supported=cnt(high[j]),early_supported=cnt(high[j]&(err[j]<-tol)),
               late_supported=cnt(high[j]&(err[j]>tol)),hit_rate=mean(hit[j]),
               joint_mae_m=mean(abs(err[j,pair])),own_mae_m=mean(abs(err[j,high[j]])),
               fine_hit_rate=mean(n_pass/fine.shape[2]),fine_coverage=mean((fa[j]>=.5).mean(-1)),
               fine_weak_rate=mean((fa[j]<.1).mean(-1)),fine_hit_histogram=np.bincount(n_pass,minlength=1+fine.shape[2]).tolist(),
               pooled_ok_none_fine=cnt(hit[j]&(n_pass==0)),all_fine_ok=cnt(n_pass==fine.shape[2]))
        assert q['high_supported']==q['strong_supported']+q['early_supported']+q['late_supported']
        assert sum(q['fine_hit_histogram'])==ref.size
        out['by_method'][n]=q
    assert cnt(hit[1])-cnt(hit[0])==out['paired']['gain']-out['paired']['lost']
    return out

def collect(chunks):
    # Combine by fixed coarse-cell count. Each row remains one angular support.
    return compare(*[np.concatenate(x,axis=(0 if j==2 else 1)) for j,x in enumerate(zip(*chunks))])

def load_render(path,digest,scale,pc,core):
    assert sha(path)==digest
    with np.load(path,allow_pickle=False) as d:
        alpha=d['delete_alpha'].astype('d')
        z=d['delete_z'].astype('d')
    assert alpha.shape==z.shape==(320*scale,480*scale)
    assert np.isfinite(alpha).all() and np.isfinite(z).all() and alpha.min()>=-1e-5 and alpha.max()<=1.0001
    def cells(x,mask):
        return x.reshape(320,scale,480,scale).transpose(0,2,1,3)[mask].reshape(cnt(mask),scale**2)
    return cells(alpha,pc),cells(z,pc),cells(alpha,core)

def main():
    assert all(sha(p)==h for p,h in PINS.items())
    assert len(os.sched_getaffinity(0))==1
    # A simple counterexample protects against opacity products and unweighted Z.
    a,z=pool(np.array([[.75,.25,0.,0.]]),np.array([[4.,8.,60.,60.]]))
    assert a[0]==.25 and z[0]==5.
    hist=read(OLD/'records/deletion.json')
    old={(r['raw'],r['group']):r for r in hist['by_raw']}
    prep=read(m.REC/'pre.json')
    ids=read(REC/'depth_score.json')
    audit={n:(W/OLD.name if n=='D15' else G)/'15k/audit' for n in LABELS}
    logs={n:read(p/'complete.json') for n,p in audit.items()}
    for n in LABELS:
        assert logs[n]['checkpoint']==ids['checkpoints'][n]['checkpoint']
        assert logs[n]['inputs']==sha(m.REC/'pre.json')
        assert sha(G/'hires'/n/'manifest.json')==ids['checkpoints'][n]['manifest']
    w=witnesses()
    rows=[]; chunks={k:{c:[] for c in CATEGORIES} for k in ('native960','direct480')}
    for (i,k),(obs,ref,prior,v) in w.items():
        key=f'{i:03}_{k}'
        stem=f'{i:03}_{m.CAM[k]}'
        tag=('front' if k==1 else 'right') if i in m.FOUR else 'late'
        p=m.H/'pre'/(key+'.npz')
        assert sha(p)==prep['views'][key]['sha'] and i%5==4 and k in (1,3)
        with np.load(p,allow_pickle=False) as u:
            core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
        pc=core&obs
        assert (cnt(core),cnt(pc))==(old[i,tag]['core'],old[i,tag]['supported'])
        assert np.all((ref[pc]>1)&(ref[pc]<65))
        row=dict(raw=i,group=tag,camera=m.CAM[k],pc_sha256=hashlib.sha256(pc.tobytes()).hexdigest())
        for mode,scale in [('native960',2),('direct480',1)]:
            arrays=[]
            for n in LABELS:
                if scale==2:
                    p=G/'hires'/n/'depth'/(stem+'.npz')
                    q=read(p.with_suffix('.json'))
                    assert q['camera']==m.CAM[k] and q['stem']==stem and q['delete_a3_max']==0
                    assert q['step']==15000 and abs(q['time']-v['model_timestamp'])<1e-6
                    h=q['sha256']
                    assert h==ids['files'][n+'/'+stem]
                else:
                    p=audit[n]/(key+'.npz')
                    q=logs[n]['views'][key]
                    assert q['delete_a3_max']==0 and q['camera_time']==v['model_timestamp']
                    assert q['roster']==prep['views'][key]['world']
                    h=q['sha']
                arrays.append(load_render(p,h,scale,pc,core))
            a,z,ca=map(np.stack,zip(*arrays))
            block=(a,z,ref[pc],ca)
            chunks[mode][tag].append(block)
            row[mode]=compare(*block)
        d=row['direct480']['by_method']['D15']
        for field in ('weak','weak_supported','strong_supported','high_supported','early_supported'):
            assert d[field]==old[i,tag]['by_method']['15k'][field],(key,field)
        rows.append(row)
    assert len(rows)==13
    summary={mode:{tag:collect(blocks) for tag,blocks in cat.items()} for mode,cat in chunks.items()}
    for mode,groups in summary.items():
        for tag,v in groups.items():
            assert v['supported']==CATEGORIES[tag] and v['core']==hist['summary'][tag]['core']
            print(mode,tag,v['supported'],v['all_high'],json.dumps(v['by_method']),v['paired'],flush=True)
    paired_path=REC/'H15/deletion.json'
    if paired_path.exists():
        paired=read(paired_path)['summary']
        for tag in CATEGORIES:
            for field in ('weak','weak_supported','strong_supported','high_supported','early_supported'):
                assert summary['direct480'][tag]['by_method']['H15'][field]==paired[tag]['by_method']['H15'][field]
    result=dict(source=sha(__file__),pinned={str(k):h for k,h in PINS.items()},support=hist['support'],
        depth_record=sha(REC/'depth_score.json'),checkpoints=ids['checkpoints'],
        audits={n:sha(f/'complete.json') for n,f in audit.items()},labels=list(LABELS),
        summary=summary,by_raw=rows,
        protocol=['The historical 480 eroded a3 core and repeated training road projections select exactly the same coarse angular cells for both checkpoints and both resolutions.',
          'Each 960 group of four neighboring rays uses the original coarse road depth proxy. The four rays are not independent LiDAR returns or measured post-deletion ground truth.',
          'Pool by averaging four transmittances, alpha = 1 - mean(1 - alpha_i). Optical Z = sum(alpha_i * Z_i) / sum(alpha_i).',
          'An angular cell passes when alpha >= 0.5 and |Z-reference| <= 0.15 + 0.025 * reference in meters. joint_mae_m requires both methods to reach alpha >= 0.5 on the same supported cells.',
          'fine_hit_rate averages the fraction of passing children per supported cell. fine_hit_histogram counts parent cells by number of passing children, from zero through four. direct480 has one sample per cell.',
          'weak means alpha < 0.1 over the entire eroded car core. weak_supported restricts to supported cells. Remaining vehicles can still occlude the road.'])
    dst=REC/'hires_reveal.json'
    dst.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
    assert read(dst)==result
    print('PASS',sha(dst))
if __name__=='__main__':main()

