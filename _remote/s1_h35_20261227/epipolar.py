"""Unmodified physical intrinsics, static SIFT matches and LiDAR-only height offsets.
No point, camera, Gaussian or depth is fitted to the matches used for evaluation.
"""
from fixed import *
import cv2, numpy as np
from functools import lru_cache
cv2.setNumThreads(1)
cv2.setRNGSeed(65)
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
HERE=Path(__file__).resolve().parent
SSD=W/HERE.name/'epi'
TRAIN=[i for i in range(199) if i%5!=4]
cfg=read(R/'config_C.json')
V={(r['raw'],r['camera']):r for r in read(cfg['front3_views'])}
CACHE=read(G/'rgb/manifest.json')
assert sha(G/'rgb/manifest.json')==read(A/'records/rgb_check.json')['manifest_sha256']
@lru_cache(maxsize=15)
def features(i,c):
    assert i in TRAIN
    f=f'train/physical/{i:03}_{c}.u8'
    v=V[i,c]
    assert sha(G/'rgb'/f)==CACHE[f] and sha(v['semantic'])==v['input_sha256']['semantic']
    image=np.fromfile(G/'rgb'/f,dtype=np.uint8).reshape(640,960,3)
    sem=np.load(v['semantic']);ok=cv2.imread(v['valid'],0)>0
    use=ok&(sem<10)
    mask=cv2.resize(cv2.erode(use.astype('B'),np.ones((5,5),'B')),(960,640),interpolation=cv2.INTER_NEAREST)
    key,desc=cv2.SIFT_create(nfeatures=2400,contrastThreshold=.025).detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),mask*255)
    xy=np.array([u.pt for u in key])
    K=np.diag([2.,2.,1.])@v['K'];T=np.array(v['T_source_world_from_camera'])
    Rw=T[:3,:3]@np.linalg.inv(K)
    return xy,np.c_[xy,np.ones(len(xy))]@Rw.T,T[:3,3],Rw,desc,sem[(xy[:,1]/2).astype(int),(xy[:,0]/2).astype(int)]
def pair(i,j,c,dz):
    p,r,a,K,x,sp=features(i,c);q,s,b,L,y,sq=features(j,c)
    def mutual(x,y):
        return {(v.queryIdx,v.trainIdx) for v,w in cv2.BFMatcher().knnMatch(x,y,k=2) if v.distance<.75*w.distance}
    ids=sorted(mutual(x,y)&{(j,i) for i,j in mutual(y,x)})
    if len(ids)<12:return None
    u,v=np.array(ids).T;use=(sp[u]==sq[v])
    u=u[use];v=v[use]
    r,s=r[u],s[v];t=b-a
    n=np.cross(r,s)
    # Reduce matches to one per 32 x 32 reference cell before any geometric scoring.
    _,ix=np.unique((p[u]//32).astype(int),axis=0,return_index=True)
    if len(ix)<10:return None
    r,s,n=r[ix],s[ix],n[ix]
    def residual(h):
        shift=t+[0,0,h]
        nom=abs(n@shift)
        g=np.linalg.norm(np.cross(shift,s)@K[:,:2],axis=1)
        h=np.linalg.norm(np.cross(shift,r)@L[:,:2],axis=1)
        return .5*nom*(1/np.maximum(1e-9,g)+1/np.maximum(1e-9,h))
    base=residual(0);adjust=residual(dz)
    def m(values):return [round(float(v),4) for v in np.percentile(values,[50,75,90])]
    row=dict(i=i,j=j,cam=c,matches=len(ids),n=len(ix),baseline=round(float(np.linalg.norm(t)),3),dz=round(dz,4),old=m(base),adjust=m(adjust),reverse=m(residual(-dz)),under2=[int((z<2).sum()) for z in [base,adjust]],veg=int((sp[u[ix]]==8).sum()))
    safe=abs(n[:,2])>.01
    est=-n[safe]@t/n[safe,2]
    row['estimated']=m(est) if len(est)>=10 else None
    row['valid_height']=int(safe.sum())
    return row
def main():
    data=read(HERE/'clone/space.json')
    assert data['rank']==159
    offsets={int(i):d for i,d in data['offset_m'].items()}
    assert set(offsets)==set(TRAIN)
    pairs=sorted(set([(i,i+h) for i in [0,1,6,11,16,21,26,31,36,41,46,51,56,61,66,71,76,81,86,91,96,101,106,111,116,121,126,131,141,151,161] for h in [5,10,20,30]]+[(1,30),(1,58),(20,40),(50,80),(120,150)]))
    rows=[]
    for c in CAMS:
        for i,j in pairs:
            r=pair(i,j,c,offsets[i]-offsets[j])
            if r:rows.append(r)
        print(c,len(rows),flush=True)
    summary={}
    for lab,keep in [('early',lambda r:r['i']<55 and r['baseline']>2),('late',lambda r:r['i']>=100),('all',lambda r:True)]:
        for k in [*CAMS,'all']:
            rr=[r for r in rows if (k=='all' or r['cam']==k) and keep(r)]
            if not rr:continue
            vals=np.array([[r[x][0] for x in ['old','adjust','reverse']] for r in rr])
            e=[r for r in rr if r['estimated'] is not None]
            stats=dict(units=len(rr),cells=sum(r['n'] for r in rr),median_px=np.median(vals,axis=0).round(4).tolist(),better=int((vals[:,0]>vals[:,1]).sum()),pass2=[round(sum(r['under2'][i] for r in rr)/sum(r['n'] for r in rr),4) for i in [0,1]],estimate_n=len(e))
            if e:stats['fit_errors']=np.median([[abs(r['estimated'][0]),abs(r['estimated'][0]-r['dz'])]for r in e],axis=0).round(5).tolist()
            summary[lab+'_'+k]=stats
            print(lab,k,stats)
    save(HERE/'epipolar.json',dict(source=sha(__file__),offset=sha(HERE/'clone/space.json'),summary=summary,rows=rows,order=['physical','lidar_vertical_offset','reverse'],description='Static semantic agreement, mutual SIFT ratio 0.75, one match per 32px tile, no pixel-residual rejection, median symmetric point-to-epipolar-line distance at 960; raw%5 !=4. Estimated heights require >=10 nondegenerate ray pairs.'))
if __name__=='__main__':main()
