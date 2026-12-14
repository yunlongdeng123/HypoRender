"""Inspect a20 revealed by a9 slowing. Frozen temporal a9 removal is the only donor."""
from pathlib import Path
import numpy as np, cv2, argparse,json
from PIL import Image
from capture_one import sha,save,dump,read

OLD=Path('/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/diagnostics/temporal_auto_20261212/merged')
PIN='0ccd0beda1e8945e3a1cd74e5d8afddf86f9075ec554510b4ba1b9b009f9d362'

def mask(arr):
    return cv2.resize(arr.astype('uint8'),(832,555),interpolation=cv2.INTER_NEAREST)[38:518].astype(bool)

def check(raw,ref,edited,source,native,out):
    assert ref['raw']==raw==edited['raw']==source['raw']
    assert sha(Path(ref['path']))==ref['sha256'] and sha(Path(edited['path']))==edited['sha256']
    def pixels(path):
        with Image.open(path) as im:return np.array(im)
    def tag(name):
        path=native/f'raw{raw:03d}'/name
        assert sha(path)==source['files'][name]
        return pixels(path)
    orig=tag('base_owner.png')
    now=tag('owner.png')
    frame=pixels(edited['path'])
    proposal=pixels(ref['path'])
    active=mask((orig==10)&(now==21))
    envelope=cv2.morphologyEx(active.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,7),'uint8'))
    soft=cv2.GaussianBlur(envelope.astype('f'),(5,5),.85)
    # The coverage test and the current foreground are intentionally hard constraints.
    soft[~active]=0
    result=np.rint(frame.astype('f')+soft[...,None]*(proposal.astype('f')-frame)).astype('uint8')
    assert np.array_equal(result[~active],frame[~active]) and not (active & mask(now==10)).any()
    def stats(rgb):
        y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
        lp=cv2.GaussianBlur(y,(9,9),1.5)
        return dict(mean=float(y[active].mean()) if active.any() else None,
                    bright=int((y[active]>120).sum()),variation=float(np.abs(y-lp)[active].sum()))
    dest=out/f'raw{raw:03d}.png'
    return dict(raw=raw,area=int(active.sum()),changed=int(np.any(result!=frame,axis=2).sum()),
                before=stats(frame),after=stats(result),path=str(dest),sha256=dump(dest,result))

def run(root,out,probe):
    cv2.setNumThreads(1)
    assert sha(OLD/'complete.json')==PIN
    ref=read(OLD/'complete.json')
    src=root/'native/a9_speed/front'
    previous=root/'preserve/a9_speed/199/complete.json'
    edited=read(previous)
    series=read(src/'complete.json')
    assert ref['checkpoint_sha256']==edited['checkpoint']==series['checkpoint']
    assert ref['route']=='delete_a9_qwen' and ref['steps']==50 and ref['physical_offset_m']==0
    ids=[0,30,50,70,92,99,103,110,119,130,150,180,198] if probe else list(range(199))
    rows=[check(i,ref['rows'][i],edited['rows'][i],series['rows'][i],src,out) for i in ids]
    summary={k:{m:sum(x[k][m] for x in rows) for m in ('variation','bright')} for k in ('before','after')}
    data=dict(checkpoint=series['checkpoint'],method='diagnostic',camera='front',case='a9_speed',donor=PIN,
              prior=sha(previous),probe=probe,rows=rows,summary=summary)
    save(out/'complete.json',data)
    print(summary,[(v['raw'],v['area'],v['before']['bright'],v['after']['bright']) for v in rows if v['raw']%10==0 or v['raw']==119])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--probe',action='store_true')
    a=ap.parse_args()
    run(a.root.resolve(),a.out.resolve(),a.probe)
