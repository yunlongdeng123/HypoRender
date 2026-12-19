"""Four holdout timestamps. Compare only the original camera, resolution and valid pixels."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import cv2
from PIL import Image


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pixel_metrics(image,gt,valid):
    diff=image.astype(np.float64)-gt
    psnr=-10.*math.log10(np.mean(diff[valid]**2)/255**2)
    def filt(x):
        return cv2.GaussianBlur(x.astype(np.float64),(11,11),1.5)
    x,y=image.astype(np.float64),gt.astype(np.float64)
    a,b=filt(x),filt(y)
    c1,c2=(.01*255)**2,(.03*255)**2
    var=filt(x*x)-a*a+filt(y*y)-b*b
    cov=filt(x*y)-a*b
    values=((2*a*b+c1)*(2*cov+c2))/((a*a+b*b+c1)*(var+c2))
    inner=cv2.erode(valid.astype(np.uint8),np.ones((11,11),np.uint8),
                    borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    def tint(rgb):
        r,g,b=rgb.astype(np.int16).transpose(2,0,1)
        return np.minimum(r,b)-g>15
    extra=tint(image)&~tint(gt)&valid
    return dict(psnr=psnr,ssim=float(values[inner].mean()),extra_magenta=int(extra.sum()))


def paired(bundle=None):
    from evaluation import baseline
    cv2.setNumThreads(1)
    views=baseline._index()[0]
    scores=baseline.MEDIA.parents[1]/'historical_scores.json'
    raw_data=scores.read_bytes()
    assert digest(raw_data)=='fad14404c76564f82284c322c7007d8e21aa863155d8185eb2e9794ac75803a7'
    legacy=json.loads(raw_data)['5000']
    logs={(r['raw'],r['camera']):r for r in legacy['rows']}
    fixed={(r['raw'],r['camera']):r for r in baseline._manifest()['heldout']}
    rows=[]
    for raw in (39,44,49,139):
        for cam in baseline.CAMERAS:
            info=views[raw,cam]
            packet=baseline.get(raw,cam,edges=True)
            gt=packet['reference']
            with Image.open(info['valid']) as im:
                valid=np.asarray(im)>0
            ref=fixed[raw,cam]
            assert digest(gt.tobytes())==ref['gt_rgb_sha']
            assert digest(valid.tobytes())==ref['valid_sha']
            base=pixel_metrics(packet['before'],gt,valid)
            for k in ('psnr','ssim'):
                assert abs(base[k]-ref[k])<1.e-7,(k,ref[k],base[k])
            row=dict(raw=raw,camera=cam,valid=int(valid.sum()),old35k=base,
                     old5k={k:logs[raw,cam][k] for k in ('psnr','ssim')})
            if bundle is not None:
                view=bundle.scene.get_physical(raw,cam)
                assert np.array_equal(view.valid_pixels.detach().cpu().numpy().reshape(320,480),valid)
                image=bundle.render(view,aux=False)['render']
                rgb=(image.detach().clamp(0,1).cpu().permute(1,2,0).numpy()*255).round().astype(np.uint8)
                row['new5k']=pixel_metrics(rgb,gt,valid)
            rows.append(row)
    means={key:{k:float(np.mean([r[key][k] for r in rows])) for k in ('psnr','ssim')}
           for key in ('old5k','new5k','old35k') if key in rows[0]}
    return dict(views=len(rows),old5k_sha=legacy['sha256'],old35k_sha=baseline.MODEL,
                script=digest(Path(__file__).read_bytes()),rows=rows,mean=means)


if __name__=='__main__':
    sys.path.insert(0,str(Path.cwd()))
    print(paired()['mean'])
