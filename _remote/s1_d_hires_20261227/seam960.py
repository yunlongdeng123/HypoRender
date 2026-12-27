"""Compare native sky seams at equal angular extent with 960 references before and after frozen calibration."""
from fixed import *
from native_eval import paired
import cv2
import numpy as np
cv2.setNumThreads(1)
sm=mod('strip',A.parent/'s1_median_seam_20261226/seam/seam.py')
assert sha(sm.__file__)=='1887b8ca16bdeba1a958838a095f4a65655429aa4358313715818410c8598b6e'
def run():
    v=read(A/'records/hires_color.json')
    proofs={(x['raw'],x['camera']):x['hashes'] for x in v['views']}
    rows={}
    manifest=read(G/'rgb/manifest.json')
    assert sha(G/'rgb/manifest.json')==read(A/'records/rgb_check.json')['manifest_sha256']
    raw={k:read(G/'hires'/k/'manifest.json')['files'] for k in ('D15','H15')}
    for i in sm.HELD:
        for k,j,label in [(3,1,'right'),(1,3,'front')]:
            c=sm.CAM[k];stem=f'{i:03}_{c}'
            key='holdout/physical/'+stem+'.u8'
            f=G/'rgb'/key
            assert sha(f)==manifest[key]
            imgs=[np.fromfile(f,dtype='B').reshape(640,960,3)]
            for kind in ('pred','corrected'):
                for tag in ['D15','H15']:
                    p=G/'hires'/tag/kind/(stem+'.png')
                    assert sha(p)==(proofs[i,c][tag] if kind=='corrected' else raw[tag][stem+'.npz']['prediction'])
                    imgs.append(cv2.imread(str(p),1)[:,:,::-1])
            u,ok,s=sm.edge(i,k,j)
            a=sm.source(sm.V[i,k])
            mask=cv2.erode(((a['seg']==10)&a['valid']).astype('B'),np.ones((3,3),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            x=np.rint(u).astype(int)[:,None]+s*np.arange(-26,27)
            y=np.arange(320)[:,None]
            idx=y,x.clip(0,479)
            ok&=(x>=0).all(1)&(x<480).all(1)&mask[idx].all(1)&(np.ptp(a['gt'][idx],axis=1)<=16)
            assert ok.sum()==sm.strips(i,k,j,{k:a},'sky',[a['gt']])['rows']
            # Average the original 2x2 footprint of each angular sample *before*
            # taking rowwise absolute errors. Real and trial use the same filter.
            p=np.stack([sum(im[2*y[ok]+dy,2*x[ok]+dx]@np.array([.2126,.7152,.0722]) for dy in (0,1) for dx in (0,1))/4 for im in imgs])
            def strip(z):return p[...,z+3:z+9].mean(-1)-p[...,z-8:z-2].mean(-1)
            v0=strip(26)-.5*(strip(8)+strip(44))
            err=np.abs(v0-v0[0]).mean(1)
            rows.setdefault(label,[]).append(dict(raw=i,n=int(ok.sum()),raw_seam=err[1:3].tolist(),color=err[3:5].tolist(),D15=err[[1,3]].tolist(),H15=err[[2,4]].tolist()))
    q={c:{k:paired(rr,k) for k in ('raw_seam','color','D15','H15')} for c,rr in rows.items()}
    save(A/'records/seam960.json',dict(rows=rows,summary=q,source=sha(__file__),protocol='Fixed sky rows, true 960 reference. Two controls 36 px away. Each original angular cell gets four luma samples.'))
    print(q['front']['color'],q['right']['color'])
if __name__=='__main__':run()
