"""Causal sensitivity study. Same camera only. No model, labels or real camera image."""
from pathlib import Path
import hashlib,json
import numpy as np
import cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
A=Path(__file__).resolve().parent
D=Path('/root/autodl-tmp/_wsjob')/A.name
C=D/'generation/qwen_full/clip'
OUT=D/'driving/smooth'
sha=lambda b:hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def load(p,pin,pixels):
    b=Path(p).read_bytes()
    assert sha(b)==pin
    v=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_UNCHANGED)
    assert v.shape==(480,832,3) and v.dtype==np.uint8 and sha(v[:,:,::-1].tobytes())==pixels
    return v
def save(p,b):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==b
    else:
        tmp=p.with_suffix('.partial')
        tmp.write_bytes(b)
        tmp.replace(p)
def smooth(native,qwen,history):
    current=qwen.astype('f')-native
    if history is None:return qwen,0.
    prev,residual=history
    x=cv2.cvtColor(native,cv2.COLOR_BGR2GRAY)
    y=cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY)
    grid=np.indices(x.shape,dtype=np.float32)[::-1].transpose(1,2,0).copy()
    flow=lambda a,b:cv2.calcOpticalFlowFarneback(a,b,None,.5,4,19,4,7,1.5,0)
    remap=lambda img,points:cv2.remap(img,points,None,cv2.INTER_LINEAR)
    coords=grid+flow(x,y)
    valid=((coords>=1)&(coords<[830,478])).all(2)&(np.linalg.norm(coords+remap(flow(y,x),coords)-grid,axis=2)<=1)
    mapped=remap(residual,coords)
    out=np.where(valid[:,:,None],native+.5*(current+mapped),qwen)
    out=np.clip(np.rint(out),0,255).astype('uint8')
    assert np.array_equal(out[~valid],qwen[~valid])
    return out,float(valid.mean())
def main():
    meta=read(C/'outputs.json')
    assert meta['input_sha256']==sha((C/'inputs.json').read_bytes())
    assert sha((C/'outputs.json').read_bytes())==read(D/'review/clip/findings.json')['outputs_sha256']
    rows=[]
    history={}
    for r,src in zip(meta['rows'],read(C/'inputs.json')['rows'],strict=True):
        i,cam=r['raw'],r['camera']
        v=src['condition']
        assert (i,cam)==(src['raw'],src['camera']) and r['source_condition_sha256']==v['sha256']
        native=load(v['path'],v['sha256'],v['rgb_sha256'])
        q=load(r['frame_path'],r['frame_sha256'],r['frame_rgb_sha256'])
        if i==39:assert cam not in history
        else:assert history[cam][0]==i-1
        x,used=smooth(native,q,history[cam][1:] if i>39 else None)
        history[cam]=(i,native,x.astype('f')-native)
        assert np.array_equal(x,q)==(i==39)
        path=OUT/cam/f'raw{i:03}.png'
        ok,b=cv2.imencode('.png',x,[cv2.IMWRITE_PNG_COMPRESSION,3])
        assert ok
        save(path,b.tobytes())
        rows.append(dict(raw=i,camera=cam,source_condition_sha256=v['sha256'],qwen_sha256=r['frame_sha256'],
              frame_path=str(path),frame_rgb_sha256=sha(x[:,:,::-1].tobytes()),frame_sha256=sha(path.read_bytes()),history_fraction=used))
    assert len(rows)==39 and len(history)==3
    m=dict(rows=rows,recipe='Same-camera RGB residual EMA on 35K flow, FB<=1px, alpha 0.5. Reset at raw039. No future image.',
           raw_qwen=sha((C/'outputs.json').read_bytes()),script=sha(Path(__file__).read_bytes()),cv2=cv2.__version__)
    save(OUT/'outputs.json',json.dumps(m,indent=1,allow_nan=False).encode())
    print('PASS',len(rows),sha((OUT/'outputs.json').read_bytes()))
if __name__=='__main__':main()
