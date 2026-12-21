"""Paired RGB inspection. Sensor views ordered left/front/right. No model input here."""
from geometry import *
from evaluate import catalog,frames,load_image,compute
import argparse
import time
from collections import defaultdict
def review(stage):
    base=D/'generation/qwen_full'/stage
    out=D/'review'/stage
    out.mkdir(parents=True,exist_ok=True)
    book,extra=catalog([])
    index=read(base/'inputs.json')
    inputs={(x['raw'],x['camera']):x for x in index['rows']}
    if (base/'outputs.json').exists():
        log=read(base/'outputs.json')
        rows=log['rows']
        require(log['input_sha256']==sha(check(base/'inputs.json')),'input')
    else:
        files=sorted(sorted((base/'attempts').iterdir())[-1].glob('CAM*/raw*.json'))
        rows=[read(f) for f in files]
    keys={(r['raw'],r['camera']):r for r in rows}
    require(len(keys)==len(rows) and set(keys)<=set(inputs),'keys')
    done=set()
    records=[]
    for raw in sorted({x[0] for x in keys}):
        if not all((raw,c) in keys for c in CAM.values()):continue
        ims=frames(book,extra,raw)
        trip=[]
        views=[]
        for c in [2,1,3]:
            k=raw,CAM[c]
            r=keys[k]
            require(r['source_condition_sha256']==book[k][0]['condition']['sha256'] and r['steps']==8,'source')
            q=load_image(r,'frame_')
            rgba=cv2.imdecode(np.frombuffer(check(r['rgba'],r['rgba_sha256']),np.uint8),-1)
            require(np.array_equal(q,rgba[:,:,:3]),'raw RGB')
            ims[c].append(q)
            real,native,recam,q=ims[c]
            avg=lambda a,b:float(np.mean(cv2.absdiff(a,b)))
            trip.append(dict(camera=CAM[c],raw=raw,alpha_min=r['alpha_minmax'][0],
                        seconds=r['seconds'],peak=r['reserved_bytes'],native_q=avg(q,native),
                        native_real=avg(real,native),q_real=avg(q,real),sha256=r['frame_sha256']))
            views.append(np.vstack([native,q,real]))
        strip=np.hstack(views)
        require(cv2.imwrite(str(out/f'raw{raw:03}.jpg'),cv2.resize(strip,(1872,1080),interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY,94]),'sheet')
        with np.load(D/f'motion/{raw:03}.npz') as geo:
            stats,_=compute(raw,ims,geo)
        records.append(dict(raw=raw,triplet=trip,units=stats))
        done.add(raw)
    save(out/'inspect.json',dict(source=str(base),stage=stage,frames=records,complete=bool((base/'outputs.json').exists() and len(keys)==len(inputs)==len(done)*3)))
    for row in records:
        print(row['raw'],[[x['camera'],round(x['seconds'],1),x['alpha_min'],round(x['native_real'],1),round(x['q_real'],1)] for x in row['triplet']],
             [(u['group'],u['n'],np.round(u['mae'],1).tolist()) for u in row['units'] if u['n']>=30],flush=True)
if __name__=='__main__': review(sys.argv[1])

