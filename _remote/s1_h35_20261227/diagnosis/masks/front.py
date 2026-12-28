"""Check same-camera support in native historical RGB coordinates independent of the depth assignment."""
from timeline import *
import cv2
from PIL import Image
cv2.setNumThreads(1)
def run():
    h,_=logs()
    cal=read(MV/'data/calibration.json')['CAM_FRONT']
    k=np.asarray(cal['K']);dist=np.asarray(cal['source_distortion'])
    # Legacy 480 digitized as cv2.resize(1920,1280), samples centres (4u+1.5,4v+1.5).
    # Physical 480 rectified point centres map to Brown samples at 4u,4v at zero distortion.
    xy=np.indices((320,480),dtype='f')[::-1].transpose(1,2,0).copy()
    p=cv2.undistortPoints((xy+.375).reshape(-1,1,2),k,dist,P=k).reshape(320,480,2)
    ok=(p[:,:,0]>=0)&(p[:,:,0]<479)&(p[:,:,1]>=0)&(p[:,:,1]<319)
    allrows={(r['raw']):r for r in read(S/'views.json') if r['raw']%5!=4 and r['camera']=='CAM_FRONT'}
    rows=[]
    for a,rr in sets.items():
        for i in rr:
            m=allrows[i]
            with np.load(D/f'cache/camera_{i:03}.npz') as x:gt=x['gt'].transpose(1,2,0)*255;lab=x['labels'];depth=x['depth'][0]
            img=cv2.imread(m['image'])[:,:,::-1].astype('f')
            fixed=cv2.remap(img,p,None,cv2.INTER_LINEAR)
            inst=cv2.imread(m['instance'],-1)
            sem=np.load(m['semantic'])
            physical=(inst==a)&np.isin(sem,(13,14,15,16,17,18))
            # Strict common interior at least 3 px from the rectified semantic boundary.
            core=cv2.erode(physical.astype('B'),np.ones((7,7),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            support=(cv2.remap(core,p,None,cv2.INTER_NEAREST)>0)&ok
            with Image.open(IN/f'dynamic_masks/dynamic_mask_0/{65000+i:07}.png') as f:
                md=np.array(f.convert('L').resize((480,320),Image.Resampling.NEAREST))>0
            assert not (IN/f'dynamic_masks/shadow_mask_0/{65000+i:07}.png').exists()
            er_bg=cv2.erode((lab==0).astype('B'),np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=1)>0
            mask_bad=support&~md
            def mean(x):return None if not len(x) else round(float(np.mean(x)),5)
            def box(s):
                yy,xx=np.nonzero(s)
                if not len(xx):return []
                return [int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
            row=dict(actor=names[a],raw=i,rect_gt=int(physical.sum()),aligned_gt=int(support.sum()),own_gt=int((lab==a).sum()),core_missed=int(mask_bad.sum()),
                     used_static=int((mask_bad&er_bg&(depth>.5*scale)&(depth<80*scale)).sum()),wrong=int((support&md&(lab!=a)).sum()),
                     core_box=box(support),missed_box=box(mask_bad),early_steps=[s for s in h[i,'F'] if s<=1200],
                     mae_direct=mean(abs(gt[ok]-img[ok])),mae_rect_to_legacy=mean(abs(gt[ok]-fixed[ok])),
                     mae_direct_core=mean(abs(gt[support]-img[support])),mae_remap_core=mean(abs(gt[support]-fixed[support])))
            rows.append(row)
    (out/'front.json').write_text(json.dumps(dict(semantic_source='physical vehicle semantics and projected actor ID, erode 3px, map to historical training coordinates via Brown calibration, valid on both lenses',pixel_box='inclusive xyxy 480x320',rows=rows),separators=(',',':')))
    for a in ['a3','a17']:
        ss=[r for r in rows if r['actor']==a]
        print(a,[(k,sum(s[k] for s in ss)) for k in ('aligned_gt','core_missed','used_static','wrong')],np.mean([s['mae_direct'] for s in ss]),np.mean([s['mae_rect_to_legacy'] for s in ss]))
        for s in ss:
            if s['raw'] in [45,46,53,55,78,80,81]:
                print(s['raw'],s['aligned_gt'],s['core_missed'],s['used_static'],s['missed_box'],s['mae_direct_core'],s['mae_remap_core'])
if __name__=='__main__':run()

