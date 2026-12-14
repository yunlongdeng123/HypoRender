"""No GPU/model calls: independent no-edit replay through the inherited compositor."""
from pathlib import Path
import numpy as np
from PIL import Image
import pipeline as p

def main():
    pub=p.compositor();rows=[]
    for raw in (0,1,56,57,119,198):
        frame=p.HERE/f'layers/{raw:03d}'
        with np.load(frame/'layers_float32.npz') as f:z={k:f[k] for k in f.files}
        with Image.open(frame/'native_a20_rgba.png') as im:old=np.asarray(im.convert('RGBA')).copy()
        static=pub.road.rgb8(frame/'static.png').astype('f8')/255;zero=np.zeros((320,480,3),'f4')
        capture={};save=pub.png
        pub.png=lambda path,a:capture.update({path.name:pub.disp(a)})
        try:views={s:pub.per_view(z,old,old,static,zero,None,None,s,p.HERE,frame,new_policy=True) for s in ('keep','remove_a9')}
        finally:pub.png=save
        for setting,key in [('keep','joint'),('remove_a9','delete_a9')]:
            with Image.open(frame/(key+'.png')) as im:gold=np.asarray(im.convert('RGB'))
            error=int(abs(capture[setting+'.png'].astype('i2')-gold.astype('i2')).max());assert error==0
            rows.append(dict(raw=raw,view=setting,native_noop_max_pixel_error=error,audit=views[setting]))
    p.write(p.HERE/'cpu_compositor_replay.json',dict(passed=True,checkpoint_sha256=p.EXPECTED,rows=rows,gpu_calls=0,model_calls=0,raw119_approved_anchor=False))
    print('CPU_NATIVE_NOOP_REPLAY_PASSED',len(rows),flush=True)
if __name__=='__main__':main()
