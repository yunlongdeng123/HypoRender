"""Apply the native resize before buffering the 199 CameraInfo instances. No change to optics."""
import cv2,numpy as np
seen=[]
def compact(info):
    def make(*args,**kw):
        assert not args and (kw['width'],kw['height'])==(1920,1280)
        wh=(480,320)
        for k in ('image','dynamic_image','sky_mask','object_mask'):
            a=kw.get(k)
            if a is not None and a.shape[:2]!=wh[::-1]:
                kw[k]=cv2.resize(a,wh,interpolation=cv2.INTER_NEAREST if k=='object_mask' else cv2.INTER_LINEAR)
        seen.append(wh)
        return info(**kw)
    return make
def install():
    import scene.waymo_loader2 as loader
    loader.CameraInfo=compact(loader.CameraInfo)
    cv2.setNumThreads(1)

