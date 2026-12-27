"""CPU paired road replay on the original static rays and disocclusion masks.
python -Bu control/road_check.py --self
python -Bu control/road_check.py --input /path/road --out /path/metrics.json
"""
import sys,os,ast,argparse,json,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np,cv2
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'s1_d_hires_20261227'
GEO=ROOT/'s1_d_scale_20261227/geometry'
sys.path[:0]=[str(BASE),str(GEO)]
import depth_score as ds
from evaluate_road import witnesses,sp
read,sha=ds.data,ds.digest
M=('H15','suppressed')
ds.METHODS=M
ID='1eea6c0cc2b2a48d542d68c899b43fedf537574e65c64bc7bd0c8b24b6cc0209'
PINS={'depth_score.py':'998ce314560f3b1893f1992740cd875157fb0ba1e64bc9df0dc782f6765b806a',
      'hires_reveal.py':'bdc62b4dcf7b1dc8c91fd1a0fc4b419b8c067e16509d14e3d91937c9ed6ac0fc',
      'records/depth_score.json':'5cb4365b0d9513ee4ee1139ca08af1b7a13d2c9a97964d65a531c26167a0f9d7',
      'records/hires_reveal.json':'9c81aff801aa2a9407b60b603a0bf750e7903dbc5506153d1722e848f7e73663'}
assert __debug__ and all(sha(BASE/k)==v for k,v in PINS.items())
DEPTH=read(BASE/'records/depth_score.json')
REVEAL=read(BASE/'records/hires_reveal.json')
assert all(sha(p)==h for p,h in REVEAL['pinned'].items())
assert DEPTH['checkpoints']['H15']['checkpoint']==ID
assert DEPTH['check']==sha(ds.CHECK)
# Reuse the exact, purely numerical reduction without loading the original
# standalone CLI or its independent input-discovery process.
src=BASE/'hires_reveal.py'
functions=[f for f in ast.parse(src.read_bytes()).body if isinstance(f,ast.FunctionDef)
           and f.name in ('pool','compare','collect','mean','cnt')]
assert len(functions)==5
ns=dict(LABELS=M,np=np,sp=sp)
exec(compile(ast.Module(body=functions,type_ignores=[]),str(src),'exec'),ns)
compare,collect=ns['compare'],ns['collect']
expected={(q['raw'],q['group']):q for q in REVEAL['by_raw']}

def load(i,k,folder,manifest):
    stem=f'{i:03}_{ds.CAM[k]}'
    name=stem+'.npz'
    mapping={a:('z' if a=='depth' else a) for fields in ds.LAYERS.values() for a in fields}
    if manifest is None:
        path=ds.G/'hires/H15/depth'/name
        assert sha(path)==DEPTH['files']['H15/'+stem]
        with np.load(path,allow_pickle=False) as f:
            result={key:np.stack([f[key]]*2) for key in mapping}
    else:
        q=manifest['files'][name]
        path=folder/name
        assert q['sha256']==sha(path) and q['raw']==i and q['camera']==ds.CAM[k] and q['delete_a3']
        if 'model_timestamp' in q: assert abs(q['model_timestamp']-ds.V[i,ds.CAM[k]]['model_timestamp'])<1e-6
        with np.load(path,allow_pickle=False) as f:
            result={key:f[field] for key,field in mapping.items()}
            assert f['delete_rgb'].shape==(2,640,960,3)
    for name,x in result.items():
        assert np.isfinite(x).all() and x.shape==(2,640,960)
        if 'alpha' in name:assert x.min()>=-.0001 and x.max()<=1.0001
    return result

def diagnostic(a,core):
    # Full a3 core includes unknown post-deletion road. Report it separately.
    weak=a.mean(-1)<.1
    out={}
    for j,n in enumerate(M):
        mask=np.zeros_like(core,dtype='B')
        mask[core]=weak[j]
        count,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
        out[n]=dict(weak=int(weak[j].sum()),largest=int(stats[1:,4].max()) if count>1 else 0)
    return dict(by_method=out,new_weak=int((weak[1]&~weak[0]).sum()),restored=int((weak[0]&~weak[1]).sum()))

def main(folder,dst):
    test=folder is None
    manifest=None if test else read(folder/'manifest.json')
    if not test:
        assert manifest['checkpoint']==ID and manifest['order']==list(M)
        assert manifest.get('status','PASS')=='PASS' and manifest.get('optimizer_updates',0)==0
        assert manifest.get('restored_exact',True)
    maps=ds.grids(ds.load_meta())
    obs=witnesses()
    visible={name:{layer:{} for layer in ds.LAYERS} for name in ('native','raster')}
    blocks={name:[] for name in ds.EXPECTED}
    rows=[]
    for i,k in ds.PAIRS:
        tag='front' if k==1 else 'right' if i in ds.FOUR else 'late'
        key=f'{i:03}_{k}'
        d=load(i,k,folder,manifest)
        for domain,fields in visible.items():
            q=maps[i,k][domain]
            x,y=q['x'],q['y']
            for layer,(depth,alpha) in ds.LAYERS.items():
                a=d[alpha][:,y,x].T
                dz=d[depth][:,y,x].T-q['z'][:,None]
                fields[layer][i,k]=dict(q,a=a,dz=dz)
        valid,ref,_,_=obs[i,k]
        p=ds.H/'pre'/(key+'.npz')
        assert sha(p)==ds.PRE['views'][key]['sha']
        with np.load(p,allow_pickle=False) as u:
            core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
        pc=valid&core
        historical=expected[i,tag]
        assert hashlib.sha256(pc.tobytes()).hexdigest()==historical['pc_sha256']
        def cells(x,mask):
            g=x.reshape(2,320,2,480,2).transpose(0,1,3,2,4)
            return g[:,mask].reshape(2,-1,4).astype('d')
        a,z=d['delete_alpha'],d['delete_z']
        part=cells(a,pc),cells(z,pc),ref[pc],cells(a,core)
        blocks[tag].append(part)
        row=compare(*part)
        row.update(raw=i,group=tag,camera=ds.CAM[k],core_integrity=diagnostic(part[-1],core))
        for field in ('strong_supported','high_supported','early_supported','late_supported','weak','weak_supported','fine_hit_histogram'):
            assert row['by_method']['H15'][field]==historical['native960']['by_method']['H15'][field],(key,field)
        rows.append(row)
    reveal={g:collect(q) for g,q in blocks.items()}
    for tag,r in reveal.items():
        assert r['supported']=={'front':4434,'right':5133,'late':12163}[tag]
        cohort=[v['core_integrity'] for v in rows if v['group']==tag]
        r.update(largest={n:max(j['by_method'][n]['largest'] for j in cohort) for n in M},
                 new_weak_core=sum(j['new_weak'] for j in cohort),restored_core=sum(j['restored'] for j in cohort))
    scores={}
    for name,fields in visible.items():
        cat='primary' if name=='native' else 'sensitivity'
        scores[cat]={}
        for layer,pieces in fields.items():
            stats=ds.summarize(pieces,cat=='primary' and layer=='static')
            scores[cat][layer]=stats
            prior=DEPTH[cat][layer]
            for tag,x in stats['groups'].items():
                for k in ('covered','accurate','hole','too_near','too_far'):
                    assert x['by_method']['H15'][k]==prior['groups'][tag]['by_method']['H15'][k],(cat,layer,tag,k)
            for k in ('both_ok','covered'):
                assert stats['inside_both']['by_method']['H15'][k]==prior['inside_both']['by_method']['H15'][k]
            if test:
                assert stats['inside_both']['by_method'][M[0]]==stats['inside_both']['by_method'][M[1]]
                assert all(x['by_method'][M[0]]==x['by_method'][M[1]] for x in stats['groups'].values())
    if test:assert all(q['by_method'][M[0]]==q['by_method'][M[1]] for q in reveal.values())
    out=dict(status='SELF_CHECK' if test else 'PASS',source=sha(__file__),inputs=PINS,
        manifest_sha256=None if test else sha(folder/'manifest.json'),mask_sha256=None if test else manifest.get('mask_sha256'),
        checkpoint=ID,labels=M,views=len(rows),visible=scores,delete=dict(summary=reveal,by_raw=rows),
        definition=['visible.primary.static measures the original 960 visible static road returns. visible.primary.visible and visible.primary.delete use the composite renders on those same visible rays.',
        'visible.sensitivity uses the raster center convention. Report each paired error on the common covered set.',
        'delete.summary uses the original 480 eroded a3 core and repeated road witnesses. Four 960 subrays share one reference. Average transmittance, then divide summed alpha-weighted Z by summed alpha.',
        'Strong means alpha >= 0.5 and absolute Z error <= 0.15 + 0.025 Z metres. Weak means alpha < 0.1. Full-core weak counts and largest 8-connected areas include regions with no road evidence.',
        'The deletion proxy does not establish what was physically visible after a3 removal.'])
    print(out['status'],json.dumps(scores['primary']['static']['inside_both']))
    for tag,q in reveal.items():
        print(tag,q['supported'],[(k,q['by_method'][k]['strong_supported'],q['by_method'][k]['weak']) for k in M],q['paired'])
    if not test:
        dst=dst or folder/'road_check.json'
        ds.write(dst,out)
        assert read(dst)['manifest_sha256']==sha(folder/'manifest.json')
        print('SAVED',dst,sha(dst))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path)
    group.add_argument('--self',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    main(args.input,args.out)

