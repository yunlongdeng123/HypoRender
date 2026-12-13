"""Leave clean predictions out of the reference pool to measure substitution bias."""
import numpy as np

from evaluate import ROWS, NATIVE, aligned, measure_consensus, body_crop, mae
from temporal import OUT, q, v, candidate_set, premultiplied, export


def assess(ids):
    rows = [dict(r, donor=False) if r['raw'] in ids else r for r in ROWS]
    pool = sorted(set.intersection(*(set(candidate_set(rows,i)) for i in ids)))
    valid = {}
    for j in pool:
        try:
            valid[j] = [aligned(NATIVE[i], j) for i in ids]
        except ValueError:
            pass
    if len(valid)<3 or min(valid)>=ids[0] or max(valid)<=ids[-1]:
        return None
    distances = [measure_consensus(i,[seq[t] for seq in valid.values()]) for t,i in enumerate(ids)]
    medoid = list(valid)[int(np.argmin(np.mean(distances,axis=0)))]
    nearest = min(valid,key=lambda j:abs(j-np.mean(ids)))
    record = dict(raws=ids, candidates=list(valid), medoid=medoid, nearest=nearest, scores={})
    for method,anchor in [('medoid',medoid),('nearest',nearest)]:
        metrics=[]
        for i,registered in zip(ids,valid[anchor]):
            original = v.rgba(export(i)/'a20.png')
            source=NATIVE[i] if rows[i]['preserve_upper'] else original
            test,_=v.keep_source_upper(source,registered)
            a,b=(body_crop(premultiplied(x),i) for x in (original,test))
            mask_a,mask_b=a[...,3]>.5,b[...,3]>.5
            overlap=np.count_nonzero(mask_a & mask_b)/max(1,np.count_nonzero(mask_a | mask_b))
            metrics.append(dict(raw=i,rgba_mae=mae(a,b)*255,alpha_iou=float(overlap)))
        record['scores'][method]=metrics
    return record


def main():
    result={}
    for length in (1,6):
        records=[]
        seen=set()
        for i in range(57,200-length):
            ids=list(range(i,i+length))
            if all(ROWS[j]['donor'] for j in ids) and not seen.intersection(ids):
                trial=assess(ids)
                if trial:
                    records.append(trial)
                    seen.update(ids)
        result[str(length)]=records
        print('HOLDOUT',length,len(records),flush=True)
        for method in ('nearest','medoid'):
            values=[item for trial in records for item in trial['scores'][method]]
            if values:
                print(method, np.mean([x['rgba_mae'] for x in values]), np.mean([x['alpha_iou'] for x in values]), flush=True)
    q.write(OUT/'holdout.json',result)


if __name__=='__main__':
    main()
