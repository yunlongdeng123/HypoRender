"""Regression tests on real inputs, positive/negative controls, and replay."""
import argparse
import copy
import numpy as np
import cv2
from geometry import CAM,D,FOUR,SIDES,read,save,require,check,sha,keep,aliases,SETS
from evaluate import catalog,frames,track,sample
from alignment import peak,valid,gray,patches

def test():
    book,extra=catalog([])
    rejected=[]
    k=(45,CAM[1])
    original,merged,_=book[k]
    for key,value in [('donor_raw',46),('camera',CAM[2]),('offset_m',1.)]:
        bad=copy.deepcopy(merged)
        bad[key]=value
        try:
            keep.pin(*k,original,bad)
        except ValueError:
            rejected.append(key)
    require(len(rejected)==3,'mutation detection')
    reports=[]
    for raw,name,side in [(45,'a17',3),(78,'a3',3),(118,'a7',3),(145,'a1',2)]:
        images=frames(book,extra,raw)
        with np.load(D/f'motion/{raw:03}.npz') as g:
            p=g[SIDES[side]]
        pts=p[:,0:2]
        pts=pts[valid(pts)&(p[:,4]==next(n for n,a in aliases.items() if a==name))]
        require(len(pts)>=30,'control support')
        t=np.array([3.,-2.])
        for j,img in enumerate(images[1]):
            f=gray(img)
            a=patches(f,pts)
            shifted=cv2.warpAffine(f,np.float32([[1,0,3],[0,1,-2]]),(832,480))
            self_score=peak(a,a)
            move=peak(a,patches(shifted,pts))
            d=float(np.linalg.norm(np.array(move['xy'])-t))
            require(not peak(a,np.zeros_like(a))['ok'],'flat support')
            require(d<.45 and np.linalg.norm(self_score['xy'])<.45,'control displacement')
            reports.append(dict(raw=raw,actor=name,route=j,points=len(pts),error_px=d,
                                measured=move['xy'],passed_confidence=move['ok']))
    return dict(negative_controls=rejected,flat_rejections=len(reports),
                displacement_px=[3,-2],controls=reports)

def replay(tag):
    base=D/tag
    full=read(base/'all/results.json')
    book,extra=catalog([__import__('pathlib').Path(p) for p in full['extra']])
    require(full['raws']==SETS['all'],'incomplete')
    n=0
    grad_max=0.
    for split in ('four','clip'):
        part=read(base/split/'results.json')
        def primary(r):
            return {k:v for k,v in r.items() if k!='gradient'}
        cmp=[r for r in full['rows'] if r['raw'] in part['raws']]
        require(list(map(primary,part['rows']))==list(map(primary,cmp)),'changed primary rows')
        for a,b in zip(part['rows'],cmp):
            require(np.allclose(a['gradient'],b['gradient'],atol=1e-5,rtol=0),'gradient diagnostic')
        for i in part['raws']:
            with np.load(base/f'{split}/{i:03}.npz') as one,np.load(base/f'all/{i:03}.npz') as two:
                for key in one.files:
                    if key.endswith('grad'):
                        diff=float(np.max(abs(one[key]-two[key])))
                        require(diff<1.e-5,'gradient')
                        grad_max=max(grad_max,diff)
                    else:
                        require(np.array_equal(one[key],two[key],equal_nan=True),'replay '+key)
            n+=1
    # Independent direct floating bilinear interpolation at quantized 1/32 pixels.
    err=[]
    for i in FOUR:
        ims=frames(book,extra,i)
        with np.load(D/f'motion/{i:03}.npz') as g,np.load(base/f'all/{i:03}.npz') as z:
            for s,pair in SIDES.items():
                p=g[pair]
                def ref(im,xy):
                    u,v=(np.round(xy.astype('d')*32)/32).T
                    x=u.astype(int); y=v.astype(int)
                    a=(u-x)[:,None]; b=(v-y)[:,None]
                    return (1-a)*((1-b)*im[y,x]+b*im[y+1,x])+a*((1-b)*im[y,x+1]+b*im[y+1,x+1])
                for j,(left,right) in enumerate(zip(ims[1],ims[s])):
                    rgb=np.mean(np.abs(ref(left,p[:,:2])-ref(right,p[:,2:4])),axis=1)
                    err.extend(abs(rgb-z[pair+'rgb'][:,j]))
    require(max(err)<2.e-5,'independent interpolation')
    return dict(repeated_raws=n,primary_rows_and_matches_exact=True,auxiliary_gradient_max_abs=grad_max,independent_samples=len(err),
                max_absolute_difference=float(max(err)),results_sha256=sha(check(base/'all/results.json')))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--tag',default='paired')
    arg=parser.parse_args()
    out=test()
    if arg.replay:
        out.update(replay(arg.tag))
    save(D/arg.tag/'tests.json',out)
    print('PASS',len(out['controls']),max(r['error_px'] for r in out['controls']),out.get('max_absolute_difference'))

