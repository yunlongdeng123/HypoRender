"""Native-image errors at the exact same originally missing label pixels, for all models."""
import sys,os,math,argparse,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
A=HERE.parent/'s1_blackcar_20261230'
sys.path[:0]=[str(HERE),str(A)]
import full_eval as e
from full_eval import np,cv2,read,sha
import dense
def describe(err):
    rgb=err[:,:3].astype('d')
    return dict(pixels=len(err),mae=float(np.mean(abs(rgb))),
        psnr=-10*math.log10(max(1e-12,float(np.mean(rgb**2)))/255**2),
        gradient_mae=float(abs(err[:,3:]).mean(dtype='d')))
def fields(rgb):
    b=rgb.astype('f')
    y=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
    return np.dstack([b]+[cv2.Sobel(y,cv2.CV_32F,u,1-u,ksize=3,scale=1/8) for u in (1,0)])
def go(tags,write):
    scene=e.scene()
    fixed=read(A/'verified_repair.json')
    assert fixed['all']['px']==22453
    images={}
    dig=hashlib.sha256()
    for v in fixed['rows']:
        if not v['px']:continue
        i=v['raw'];key=(i,'CAM_FRONT')
        proxy,_,m=dense.support(scene['rows'][key])
        if not m.any():
            assert i in (114,115)
            continue
        valid=scene['valid'][key[1]]
        m=m&valid
        assert m.any()
        gt=e.gt_at(scene,key)
        dig.update(bytes([i])+m.tobytes()+gt[m].tobytes())
        images[i]=(m,(m&proxy)[m],fields(gt)[m])
    assert len(images)==27
    for tag in tags:
        root=e.WORK/tag
        proof=read(root/'manifest.json')
        assert proof['status']=='PASS' and proof['views']==597 and proof['optimizer_updates']==0
        cells={};errors={};proxies={}
        for i,(mask,proxy,target) in images.items():
            file=e.filename((i,'CAM_FRONT'))
            meta=proof['files'][file]
            rgb=e.image(root/file,meta['native'],pixels=meta['rgb'])
            err=fields(rgb)[mask]-target
            errors[i]=err;proxies[i]=err[proxy]
            cells[str(i)]=describe(err)
        record=dict(tag=tag,step=proof['step'],checkpoint=proof['checkpoint'],images=sha(root/'manifest.json'),
            source=sha(Path(__file__)),repair=sha(A/'verified_repair.json'),support=dig.hexdigest(),raw079=cells['79'],
            all=describe(np.vstack(list(errors.values()))),independent_proxy=describe(np.vstack(list(proxies.values()))),
            historical_480=describe(np.vstack([x for i,x in errors.items() if i%5!=4])),
            historical_117=describe(np.vstack([x for i,x in errors.items() if i%5==4])),
            views=len(images),rows=cells,metric='Native 8-bit RGB error on fixed added labels intersected with valid optical support. Pooled pixels. Gradient MAE compares horizontal and vertical 3x3 Sobel (luma, scale 1/8) at the same pixels, using the full image as context.')
        if write:e.save('region_'+tag,record)
        print(tag,record['all'],record['raw079'],record['support'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+',choices=['U10','U15','V10','Omni40','F10','F25'])
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    go(a.tags,a.write)
