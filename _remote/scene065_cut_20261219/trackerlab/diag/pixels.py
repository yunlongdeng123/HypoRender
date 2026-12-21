"""Controlled image ablations in the recorded L1 history, no target mask or detector labels."""
import sys
from pathlib import Path
import numpy as np
import cv2

D = Path(__file__).resolve().parent
T, J = D.parent, D.parent.parent
sys.path[:0] = [str(T), str(J)]
from inputs import CV_ORDER, sha, image, read, triplet
from world import write
from range_probe import INDEX, TIMES

def alternate(actual, clean, raw):
    # For a small, mean-free detail perturbation take the observed difference
    # between the cleaned front and the deployed ReCam front. Keep cameras fixed.
    base = actual.astype('f')
    diff = clean.astype('f') - base
    low = cv2.GaussianBlur(diff, (0, 0), 1.25)
    high = diff-low
    # A matched-energy surrogate destroys spatial alignment while preserving
    # the spectrum and cross-channel phase differences before rounding/clipping.
    rng = np.random.default_rng(65000+raw)
    phase = np.angle(np.fft.rfft2(rng.standard_normal(base.shape[:2])))
    phase[0,0] = 0
    sham = np.fft.irfft2(np.fft.rfft2(high,axes=(0,1))*np.exp(1j*phase[:,:,None]),
                          s=base.shape[:2],axes=(0,1)).astype('f')
    assert np.allclose(np.mean(sham**2),np.mean(high**2),rtol=1e-5)
    def u8(delta):
        return np.clip(np.rint(base+delta),0,255).astype('uint8')
    yield 'copy', u8(np.zeros_like(diff))
    yield 'clean', clean
    for k,x in [('detail',high),('sham',sham),('tone',low)]:
        # Match RMS after discrete quantization, not only in floating point.
        lo,hi = 0.,8.
        for _ in range(14):
            mid=(lo+hi)/2
            y=u8(x*mid)
            if np.mean((y-base)**2)<4:lo=mid
            else:hi=mid
        yield k, u8(x*hi)
    assert np.array_equal(u8(high+low),clean)

def make():
    cv2.setNumThreads(1)
    assert __debug__ and sha(T/'inputs.json')==INDEX
    seq=read(T/'inputs.json')['frames']
    items=[]
    for i in TIMES:
        v=seq[i//5]['variants']
        a=v['actual']
        p=D/'stimuli'/('raw%03d'%i)
        p.mkdir(parents=True,exist_ok=True)
        def take(k):
            e=v[k]['views']['front']
            return image(J/e['path'],e['sha256'])
        orig=take('actual')
        for k,b in [('actual',orig),*alternate(orig,take('clean'),i),*([('nine',take('nine'))] if i==75 else [])]:
            paths={n:(J/e['path'],e['sha256']) for n,e in a['views'].items()}
            if k in ('actual','clean','nine'):
                e=v[k]['views']['front']
                f=J/e['path']
            else:
                f=p/(k+'.png')
                if not f.exists():assert cv2.imwrite(str(f),b,[cv2.IMWRITE_PNG_COMPRESSION,1])
                assert np.array_equal(cv2.imread(str(f)),b)
            paths['front']=(f,sha(f))
            rgb=triplet(paths)
            assert all(rgb['views'][n]==a['views'][n] for n in CV_ORDER[1:])
            assert (rgb['bgr']==a['bgr'])==(k in ('actual','copy'))
            if k in ('actual','clean','nine'):assert rgb['bgr']==v[k]['bgr']
            delta=b.astype('f')-orig
            rms=float(np.sqrt(np.mean(delta**2)))
            if k in ('sham','detail','tone'):assert abs(rms-2)<.02
            items.append(dict(raw=i,name=k,variant=rgb,rms=rms,mae=float(np.abs(delta).mean()),
                              p99=float(np.percentile(abs(delta),99))))
    assert len(items)==25
    return dict(index=INDEX,source=sha(Path(__file__)),raw=list(TIMES),rows=items)

if __name__=='__main__':
    data=make()
    write(D/'pixels.json',data)
    for r in data['rows']:print(r['raw'],r['name'],round(r['rms'],4),r['p99'])
