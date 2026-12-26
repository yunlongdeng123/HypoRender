"""Resolve all four runs without confusing the frozen A image and mass locations."""
from mass import *
import cv2
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
M=A.parent/'s1_median_seam_20261226'
OLD=A.parent/'s1_surface_20261226'
assert sha(M/'four.py')=='5f651c5b6f837a02698565e6bf46ec9b6d2a6f257292b98a735a00d0672940dc'
assert sha(M/'support_pair.py')=='24b9d43a0fbc2a336a79cd358f7507c70f5d260a7d7c9c5c3804d10436d5437c'
sys.path.insert(0,str(M))
import four as f, support_pair as sp
from four import m
assert sha(m.HERE/'compare.py')=='43c4ff5b3a04b2e7fe3861e2f543a729214796cf3e7c4d8a2a138b1e7471f0f2'
assert sha(m.HERE/'anchor.py')=='4b037d172cb9e685dbba6deb08d184a84dd755a96093e7e191b8f7526d14dd34'
for p,h in sp.PINS.items():
    assert sha(p)==h,p
REC=A/'records'
BASE=W/OLD.name
STEPS={'A':5000,'D':5000,'10k':10000,'15k':15000}
NAMES=tuple(STEPS)
ROOT={n:(BASE if n in NAMES[:2] else G)/n for n in NAMES}
JOB=dict(ROOT,A=W/'s1_road_fov_20261225'/'road')
APP={n:(BASE/'appearance/A' if n=='A' else ROOT[n]/'appearance') for n in NAMES}
MASS_SOURCE='f840e3664f432684c7d0c38c2e76a8fdb5e5b9a051aa0eb0974eda3b75fed54d'
CHECKPOINT={'A':m.PIN,'D':'c8fa1a8924b6aeb763dc636a43e21a947cfa02992cbab70e3224ecd391c3d8cc'}
def mass_pin(n):
    return MASS_SOURCE if n in CHECKPOINT else sha(HERE/'mass.py')
def logs(names):
    assert tuple(names)==NAMES[:len(names)] and len(names)>=2
    found=[]
    for n in names[1:]:
        f.R=JOB[n]
        prep,pair=f.viewsets()
        if not found:found.append(pair[0])
        assert found[0]==pair[0]
        found.append(pair[1])
    assert len({p['checkpoint'] for p in found})==len(names)
    return prep,found

def verify_inputs(names):
    prep,items=logs(names)
    meta={}
    held={(i,c) for i in range(4,199,5) for c in m.CAM.values()}
    pairs={f'{i:03}_{k}' for i,k in m.pairs('probe') if k!=2}
    for n,log in zip(names,items):
        job=JOB[n]/'job'
        app=APP[n]
        cap=read(app/'capture.json')
        complete=read(job/'complete.json')
        hold=job/'holdout'
        man=read(hold/'manifest.json')
        ps=read(app/'predictions.json')
        mass=read(ROOT[n]/'mass/receipt.json')
        digest=log['checkpoint']
        assert digest==CHECKPOINT.get(n,digest) and len(digest)==64
        assert complete['training_updates']==STEPS[n]==man['step'] and not man['smoke']
        assert complete['checkpoint'] and digest==complete['sha256']==man['checkpoint']==mass['checkpoint']==cap['checkpoint']
        assert mass['name']==n and mass['source']==mass_pin(n) and set(mass['rows'])==pairs
        assert all(0<=v['closure']<5e-5 for v in mass['rows'].values())
        assert sha(hold/'manifest.json')==ps['hashes']['baseline']
        if isinstance(complete['evaluation'],dict) and 'sha256' in complete['evaluation']:
            assert complete['evaluation']['sha256']==ps['hashes']['baseline']
        for key in ('capture','fit'):
            assert ps['hashes'][key]==sha(app/(key+'.json'))
        assert set(cap['held'])==set(range(4,199,5))
        assert set(cap['train'])==set(range(199))-set(cap['held'])
        for group,rows,folder in [('output',man['views'],hold),('color',ps['rows'],app)]:
            assert len(rows)==117 and {(r['raw'],r['camera']) for r in rows}==held
            for row in rows:
                file=f"{row['raw']:03}_{row['camera']}.png"
                info=row.get('output',row)
                assert file==info['file']
                assert sha(folder/'pred'/file)==info['sha' if group=='color' else 'sha256']
        meta[n]=dict(step=STEPS[n],checkpoint=digest,holdout=sha(hold/'manifest.json'),
             predictions=sha(app/'predictions.json'),mass=sha(ROOT[n]/'mass/receipt.json'),
             audit=sha(m.REC/'p01.json' if n=='A' else JOB[n]/'audit/complete.json'))
    return meta
