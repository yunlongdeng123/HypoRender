"""Photometric landmarks as an independent diagnostic, distinct from ownership or physical sensor checks."""
from pathlib import Path
import json,sys
from PIL import Image
import cv2
import numpy as np

D=Path(__file__).resolve().parent
def red(im):
    r,g,b=np.asarray(im,dtype='float32').transpose(2,0,1)
    mask=((r-g>36)&(r-b>26)&(r>90)).astype('uint8')
    _,_,stats,c=cv2.connectedComponentsWithStats(mask)
    return [dict(pixels=int(stats[k,4]),xy=c[k].round(3).tolist()) for k in range(1,len(stats)) if stats[k,4]>=100]

def pair(im):
    peaks=red(im)
    selected=[]
    for a,b in [(0,288),(288,576)]:
        side=[k for k in peaks if a<=k['xy'][0]<b and k['pixels']>=350]
        if side: selected.append(max(side,key=lambda k:k['pixels'])['xy'])
    return np.array(selected) if len(selected)==2 else None

def info(before,after,clipped):
    a,b=pair(before),pair(after)
    quant=dict(input_red=red(before),generated_red=red(after))
    if clipped:
        return dict(**quant,criterion='no new red connected region >= 100 px in 576x384 crop',
                    ok=not quant['input_red'] and not quant['generated_red'])
    if a is None or b is None:
        return dict(**quant,criterion='requires a visible pair',ok=False)
    middle=(b-a).mean(axis=0)
    d=(b-a)
    width=float(a[1,0]-a[0,0])
    offset=float(np.linalg.norm(middle)/width)
    individual=float(np.max(np.linalg.norm(d,axis=1))/width)
    return dict(**quant,center_shift=middle.round(3).tolist(),shift_relative_to_gap=round(offset,5),
             max_shift_relative_to_gap=round(individual,5),criterion='center < 8% and both lamps < 12% of input lamp gap',
             ok=offset<.08 and individual<.12)

def review(case):
    path=D/case
    s=json.loads((path/'summary.json').read_bytes())
    rows=[]
    logs={r['raw']:r for r in map(json.loads,(path/'memory.jsonl').read_text().splitlines()) if r['status']=='prediction_complete'}
    for r in s['outputs']:
        i=r['raw']
        f='raw%03d.png'%i
        with Image.open(D/'fixed'/f) as x, Image.open(path/'groups/C/a17'/f) as y:
            post=info(x.convert('RGB'),y.convert('RGB'),r['clipped'])
        row=dict(raw=i,old_shape_ok=r['shape']['accepted'],landmark=post,
                 passes_both=bool(r['shape']['accepted'] and post['ok']),forward_calls=logs[i]['transformer_forwards'],
                 seconds=logs[i]['seconds'],peak_reserved_gib=logs[i]['peak_reserved_gib'])
        print(i,row['passes_both'],post.get('shift_relative_to_gap'),row['seconds'],flush=True)
        rows.append(row)
    report=dict(case=case,stage='single_frame_only',source='diff115/L1',landmark_status='posthoc diagnostic',
              placement='text and DiT CPU offload, VAE on GPU; stock runtime label is hard-coded',
              passes_both=sum(t['passes_both'] for t in rows),frames=rows)
    (path/'geometry.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__': review(sys.argv[1])

