"""Compare renderer-defined projected vehicle boxes, not detections or ground truth."""
from pathlib import Path
import json,hashlib,itertools
from PIL import Image,ImageDraw
import numpy as np
import cv2
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'work/clean115/L1'
def image(d,i,tag='raw'):
    if d=='clean':
        return SRC/f'raw{i:03}'/'front.png'
    if d.startswith('clip'):
        return HERE/d/'review'/f'review{i:03}.png'
    return HERE/d/f'{tag}{i:03}.png'
def trace(i):
    f=SRC/f'raw{i:03}'/'sensor.json'
    return json.loads(f.read_bytes())['views']['front']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(f):
    return np.asarray(Image.open(f).convert('RGB'))
def crop(a,b):
    x,y,r,v=b
    return a[y:v,x:r]
def gray(a):
    return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')
def compare(a,b,box):
    # Best translation of a clean template within a small search window on generated pixels.
    x,y,r,v=box
    l,t=max(x-10,0),max(y-10,0)
    z=crop(a,box)
    c=cv2.matchTemplate(gray(b)[t:v+10,l:r+10],gray(z),cv2.TM_CCOEFF_NORMED)
    _,peak,_,(dx,dy)=cv2.minMaxLoc(c)
    u=crop(b,box)
    diff=abs(z.astype(float)-u)
    def sharp(arr):
        g=gray(arr)
        return float(cv2.magnitude(cv2.Sobel(g,-1,1,0),cv2.Sobel(g,-1,0,1)).mean())
    return dict(ncc=float(np.corrcoef(u.ravel(),z.ravel())[0,1]),mae=float(diff.mean()),
                template_corr=peak,dx_px=int(dx+l-x),dy_px=int(dy+t-y),
                sharpness_ratio=sharp(u)/sharp(z))
def assess(indices,labels,name):
    rows=[]
    previous={}
    for i in indices:
        info=trace(i); box=info['owner_boxes']['a17']
        a=fetch(image('clean',i))
        assert digest(image('clean',i))==info['sha256']
        for d in labels:
            p=image(d,i)
            f=fetch(p)
            region=cv2.resize(crop(f,box),(72,44),interpolation=cv2.INTER_LINEAR).astype('f')
            temporal=float(abs(region-previous[d]).mean()) if d in previous else None
            previous[d]=region
            rows.append(dict(raw=i,version=d,sha256=digest(p),box=box,
                             a17=compare(a,f,box),a3=compare(a,f,info['owner_boxes']['a3']),
                             consecutive_a17_box_normalized_mae=temporal))
    summary={}
    for d in labels:
        r=[p for p in rows if p['version']==d]
        summary[d]=dict(temporal_mae=float(np.mean([p['consecutive_a17_box_normalized_mae'] for p in r[1:]])) if name=='seventeen' else None)
        for k in ('a17','a3'):
            z=[p[k] for p in r]
            summary[d][k]=dict(mean_ncc=float(np.mean([m['ncc'] for m in z])),
                        worst_ncc=min(m['ncc'] for m in z),mean_mae=float(np.mean([m['mae'] for m in z])),
                        edge_ratio=float(np.mean([m['sharpness_ratio'] for m in z])),
                        max_shift_px=max(float(np.hypot(m['dx_px'],m['dy_px'])) for m in z))
    # Each tile includes the 35K input, full temporal grid and (when available) abbreviated variant.
    cols=2 if name=='seventeen' else 1
    width,height=(168,110) if name=='seventeen' else (336,200)
    w=len(labels)*width
    sheet=Image.new('RGB',(cols*(w+4),((len(indices)+cols-1)//cols)*(height+20)),(12,20,30))
    draw=ImageDraw.Draw(sheet)
    for n,i in enumerate(indices):
        x,y=(n%cols)*(w+4),(n//cols)*(height+20)
        for col,d in enumerate(labels):
            a=fetch(image(d,i))
            b=[184,155,352,265] if name=='seventeen' else [96,120,432,320]
            layer=Image.fromarray(crop(a,b))
            sheet.paste(layer,(x+col*width,y+19))
            draw.text((x+col*width+4,y+2),f'{i:03}   {d}',fill='#bedfe9')
    sheet.save(HERE/(name+'.jpg'),quality=95,subsampling=0)
    return dict(rows=rows,summary=summary,preview_sha256=digest(HERE/(name+'.jpg')))
if __name__=='__main__':
    obj=dict(kind='ReCamDriving single-camera appearance diagnostic, clean115 L1 front only',
        geometry='a17/a3 native owner boxes used as fixed ROIs. NCC and local patch shift are appearance proxies.',
        scope='17 exposures seen jointly. Only raw060 may be fed back. Normalized box temporal error includes deformation and motion.',
        checkpoint='873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6',
        code=digest(HERE/'serve.py'),original=digest(HERE/'pilot_serve.py'))
    rows=[json.loads(x) for path in ('pilot','temporal','compact') if (HERE/(path+'.jsonl')).exists()
          for x in (HERE/(path+'.jsonl')).read_text().splitlines()]
    for r in rows:
        assert r['ok'] and digest(Path(r['output']))==r['sha256']
        assert max(r['inputs'])==r['raw']
        assert r['input_sha256']==[digest(image('clean',i)) for i in r['inputs']]
        for z in r.get('review_only',[]):
            assert z['review_only'] and digest(image('clip'+str(r['length']),z['raw']))==z['sha256']
    obj['calls']=[{k:r[k] for k in ('grid','raw','inputs','steps','seconds','peak_reserved','sha256','mae','correlation')} for r in rows]
    still=['clean','four']
    if all(image('hold61',i).exists() for i in (45,60,75,90)):still.append('hold61')
    for name,v in [('four_stills',assess((45,60,75,90),still,'stills')),
                   ('seventeen',assess(range(44,61),['clean','clip121','clip61'],'seventeen'))]:
        obj[name]=v
        print(name,v['summary'])
    (HERE/'review.json').write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
