"""Exploratory long-range retrieval for segments with nearly static native lamp geometry."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image

from evaluate import (ROWS, ROOTS, NATIVE, OUT, q, v, export, aligned, measure_consensus, mae, features,
                      composer, risk, recompose, evaluate_pairs)
ROOTS['extended']=OUT/'extended'


@lru_cache(maxsize=None)
def cab(i):
    lamps=np.array(ROWS[i]['lamps'])
    span=np.ptp(lamps[:,0])
    x=lamps[:,0].mean()+np.linspace(-.44,.44,50)*span
    y=np.interp(x,lamps[:,0],lamps[:,1])[None,:]+np.linspace(-.33,-.09,18)[:,None]*span
    xy=(y,np.broadcast_to(x,y.shape))
    return np.stack([map_coordinates(a,xy,order=1) for a in NATIVE[i].transpose(2,0,1)],-1)


def geometry(a,b):
    return (abs(a-b)<=50 and abs(np.log(ROWS[a]['span']/ROWS[b]['span']))<np.log(1.03)
            and np.max(np.abs(np.array(ROWS[a]['lamps'])-ROWS[b]['lamps']))<2.
            and mae(cab(a),cab(b))<8.)


def extension(ids):
    candidates=[j for j,row in enumerate(ROWS) if row['donor'] and all(geometry(i,j) for i in ids)]
    item=dict(raws=ids,candidates=candidates,selected=None)
    if len(candidates)<3 or max(candidates)-min(candidates)<10:
        item['reason']='insufficient_stationary_references'
        return item, []
    valid={}
    for j in candidates:
        try:
            valid[j]=[aligned(NATIVE[i],j) for i in ids]
        except ValueError:
            continue
    if len(valid)<3 or max(valid)-min(valid)<10:
        item['reason']='insufficient_valid_registrations'
        return item, []
    dist=np.mean([measure_consensus(i,[seq[t] for seq in valid.values()]) for t,i in enumerate(ids)],axis=0)
    chosen=list(valid)[int(np.argmin(dist))]
    item.update(valid=list(valid),scores=dist.tolist(),two_sided=min(valid)<min(ids) and max(valid)>max(ids))
    values=[]
    for i,warped in zip(ids,valid[chosen]):
        upper=NATIVE[i] if ROWS[i]['preserve_upper'] else v.rgba(export(i)/'a20.png')
        actor,check=v.keep_source_upper(upper,warped)
        assert check['max_rgba_error_protected_upper']==0
        f=features(actor,NATIVE[i])
        if risk(f) or f['tires']<.65:
            item['reason']='remaining_risk'
            return item,[]
        values.append(actor)
    item['selected']=chosen
    return item,values


def main():
    base=q.read(OUT/'hard.json')
    added=[]
    outcomes=[]
    _,p=composer()
    for row in base['outputs']:
        i=row['raw']
        for name in ('a20.png','delete_a9.png'):
            q.link(ROOTS['hard']/f'{i:03}'/name, ROOTS['extended']/f'{i:03}'/name)
    for group in base['segments']:
        if group['selected'] is not None:
            continue
        ids=group['raws']
        plan,actors=extension(ids)
        print('EXTENDED',plan,flush=True)
        outcomes.append(plan)
        for i,actor in zip(ids,actors):
            added.append(recompose(p,i,actor,'extended'))
    changed=[r['raw'] for r in base['outputs']+added]
    after=evaluate_pairs('extended',changed)
    q.write(OUT/'extension.json',dict(added=added,segments=outcomes,after=after))
    print('EXTENDED_DONE',len(added),flush=True)


if __name__=='__main__':
    main()
