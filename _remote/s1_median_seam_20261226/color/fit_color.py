"""Spatially uniform per-camera monotone response. Runs on RGB8 output only.

Read only training timestamps during fit. Test observations, photometry, and masks
are loaded for scoring only after the coefficients have been frozen.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,io,hashlib,json,functools
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
from PIL import Image
from scipy.optimize import minimize
K=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
HOME=W/K.parent.name
WORK=HOME/'color'
ROAD=W/'s1_road_fov_20261225/road/score_pred'
sys.path.insert(0,str(K.parents[1]/'s1_road_fov_20261225'))
import score as bench
from score import m,geom as g,read,sha,save
cv2.setNumThreads(1)
assert __debug__ and K.parent.name=='s1_median_seam_20261226'
assert sha(ROAD/'summary.json')=='216d28ac58f1c41a804c616dd7d80aab44580c0fb28b39b644f723bc516e3105'
for p,h in bench.PINS.items():assert sha(p)==h,p
for name in ('rows','native','inputs','quality'):
    assert sha(ROAD/(name+'.json'))==read(ROAD/'summary.json')['files'][name+'.json']
index=read(m.Z/'motion/index.json')['rows']
train=tuple(i for i in range(199) if i%5!=4)
test=tuple(bench.HELD)
assert len(test)==39 and len(train)==160 and not set(test)&set(train)
CAMS=tuple(g.CAM.values())
assert CAMS==('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
LUMA=np.array([.2126,.7152,.0722])
def canvas(x):
    return np.asarray(Image.fromarray(x).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))
def real(i,c):
    v=g.V[i,c]
    assert sha(v['image'])==v['sha256']
    return bench.png(v['image'])
def beams(i):
    with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',index[i]['sha256']))) as z:
        for side,pair in m.SIDES.items():
            a=z[pair]
            if len(a):yield side,pair,a
def summ(items):
    a=np.asarray(items)
    return dict(n=len(a),mean=a.mean(0).tolist(),p10_p50_p90=np.percentile(a,[10,50,90],axis=0).tolist())
def lift(a):
    return a*(1.-a/255.)
def apply(x,weight):
    # The nonlinear camera transfer is evaluated before resampling, with a frozen RGB8 LUT.
    level=np.arange(256,dtype=float)[:,None]
    table=np.rint(level+lift(level)*np.asarray(weight)[None]).astype('i')
    assert table[0].max()==0 and table[-1].min()==255
    assert np.diff(table,axis=0).min()>=0 and table.max()<=255 and table.min()>=0
    lut=table.astype('B').reshape(1,256,3)
    return cv2.LUT(x,lut)
def fit(native=None):
    # The common sample uses the geometric correspondence, never a match selected from RGB residuals.
    gaps={2:[],3:[]}
    spatial=[[],[],[]]
    joint={2:[],3:[]}
    filehash=hashlib.sha256()
    for i in train:
        gt=[real(i,c) for c in CAMS]
        if native:
            pred=[]
            for j,c in enumerate(CAMS):
                p=native/f'{i:03d}_{c}.png'
                x=bench.png(p);pred.append(x)
                filehash.update(x.tobytes())
                q=lift(x.astype(float))
                y=gt[j].astype(float)-x
                spatial[j].append(np.stack([(q*q).mean((0,1)),(q*y).mean((0,1)),(y*y).mean((0,1))]))
        truth=[canvas(v) for v in gt]
        if native:
            rend=[canvas(v) for v in pred]
            # Bilinear resampling of the response basis, without quantization for the train-only fit.
            lifted=[np.stack([canvas(lift(v[:,:,c].astype('f'))) for c in range(3)],axis=2) for v in pred]
        for k,name,p in beams(i):
            s=p[p[:,4]==0]
            if len(s)<30:continue
            a,b=s[:,:2],s[:,2:4]
            u,v=m.interp(truth[0],a),m.interp(truth[k-1],b)
            gap=u-v
            gaps[k].append(gap.mean(0))
            if native:
                residual=gap-m.interp(rend[0],a)+m.interp(rend[k-1],b)
                z0=m.interp(lifted[0],a)
                z1=m.interp(lifted[k-1],b)
            else:
                # Shared appearance null: midpoint of the paired observations, with a fixed zero-sum gauge.
                residual=gap
                z0=z1=lift(.5*(u+v))
            feature=np.zeros((len(a),4,3))
            feature[:,0]=z0
            feature[:,k-1]=-z1
            feature[:,3]=-residual
            joint[k].append(np.einsum('nic,njc->ijc',feature,feature)/len(a))
        if i%50==0:print('fit',i,flush=True)
    assert [len(joint[k]) for k in (2,3)]==[160,139]
    gram=.5*(np.mean(joint[2],0)+np.mean(joint[3],0))
    def value(w):
        weights=np.vstack([w.reshape(3,3),np.ones(3)])
        return np.einsum('ic,ijc,jc->',weights,gram,weights)/3.
    def jac(w):
        weights=np.vstack([w.reshape(3,3),np.ones(3)])
        return (np.einsum('ijc,jc->ic',gram,weights)[:3]*2./3.).ravel()
    data=dict(code=sha(Path(__file__)),method='x+w*x*(1-x) per channel per camera in normalized image RGB; |w|<=1',
        fit_raw=list(train),fit_gt_only=not bool(native),paired_training_frames={m.SIDES[k]:summ(v) for k,v in gaps.items()},
        training_prediction_rgb8_sha=filehash.hexdigest() if native else None,models={})
    if not native:
        cons=[dict(type='eq',fun=lambda w:w.reshape(3,3).sum(0),jac=lambda w:np.tile(np.eye(3),(1,3)))]
        initial=np.zeros((3,3))
        key='paired_real'
    else:
        stats=np.mean(np.asarray(spatial),1)
        aa,bb,cc=(stats[:,i] for i in range(3))
        initial=np.clip(bb/aa,-1.,1.)
        def change(w):
            u=w.reshape(3,3)
            return ((aa*u-2*bb)*u).mean(1)
        def gradient(w):
            u=w.reshape(3,3)
            return -(np.eye(3)[:,:,None]*(2./3.)*(aa*u-bb)[None]).reshape(3,9)
        # Select the response minimizing paired static point MSE subject to non-increasing
        # training whole-image MSE in every camera separately. Bounds ensure monotone endpoints.
        cons=[dict(type='ineq',fun=lambda w:-change(w),jac=gradient)]
        key='paired_constrained'
        data['models']['image_only']=initial.tolist()
    sol=minimize(lambda x:value(x)/1000,initial.ravel(),method='SLSQP',bounds=[(-1.,1.)]*9,
        constraints=cons,jac=lambda x:jac(x)/1000,options=dict(ftol=1e-12,maxiter=400))
    assert sol.success,sol
    chosen=sol.x.reshape(3,3)
    data['models'][key]=chosen.tolist()
    data['train_paired_mse']={k:float(value(np.asarray(v))) for k,v in {'baseline':np.zeros((3,3)),**data['models']}.items()}
    if native:
        data['train_image_mse_delta']={k:change(np.asarray(v)).tolist() for k,v in data['models'].items()}
        assert change(chosen).max()<=1.e-6
    else:assert abs(chosen.sum(0)).max()<1e-9
    return data

if __name__=='__main__':
    assert sys.argv[1] in ('gt','native')
    name=sys.argv[1]
    result=fit(HOME/'native/pred' if name=='native' else None)
    save(K/('fit_'+name+'.json'),result)
    print(result['models'],result['train_paired_mse'])
