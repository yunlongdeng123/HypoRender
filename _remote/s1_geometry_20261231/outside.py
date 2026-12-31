"""Read-only contribution sums on camera-valid non-actor pixels and their gray subset."""
import cv2
import numpy as np

def measure(cam,pkg,lab,rgb,row):
    from native_rgb import get_physical_rgb,get_physical_valid
    c=row['camera']
    gt=np.rint(get_physical_rgb(row['raw'],c).permute(1,2,0).numpy()*255).astype('uint8')
    mask=cv2.resize(((lab==0)|(lab==255)).astype('uint8'),(960,640),interpolation=cv2.INTER_NEAREST).astype(bool)
    mask &= get_physical_valid(c).numpy()
    assert gt.shape==rgb.shape==(640,960,3) and rgb.dtype==np.uint8
    y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    var=cv2.blur(y*y,(7,7))-cv2.blur(y,(7,7))**2
    gray=mask&(np.ptp(rgb,axis=2)<=10)&(y>=64)&(y<=192)&(var<=9)&(cv2.absdiff(rgb,gt).sum(2)>=60)
    a=pkg['alpha'][0].cpu().numpy()
    static=pkg['feature'][4].cpu().numpy()
    isolated=pkg['static_alpha'][0].cpu().numpy()
    assert a.shape==static.shape==isolated.shape==mask.shape
    def sums(m):
        d=dict(n=int(m.sum()),static=float(static[m].sum(dtype='d')),dynamic=float((a-static)[m].sum(dtype='d')),
               environment=float((1-a)[m].sum(dtype='d')),static_alone=float(isolated[m].sum(dtype='d')),
               mostly_env=int((m&(a<.5)).sum()),static_hole=int((m&(isolated<.5)).sum()))
        assert abs(sum(d[k] for k in ['static','dynamic','environment'])-d['n'])<.1
        return d
    return dict(outside=sums(mask),gray=sums(gray))
