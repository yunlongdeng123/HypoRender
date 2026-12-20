"""Secondary scoring. Never use this procedure to move or select an inference mask."""
from score import D,J,Scene,read,h,np,a17,sys,json
import cv2
cv2.setNumThreads(1)

def components(path):
    rec=read(path)
    base=read(path.with_name(path.stem+'_score.json'))
    assert base['sha256']==h(path.read_bytes())
    src=read(D.parent/'inputs.json')
    ref=read(J/src['case']/'rollout.json')
    by_raw={s['raw']:s for s in ref['states'] if 'plan' in s}
    scene=Scene()
    rows=[]
    for item,prior in zip(rec['steps'],base['steps']):
        raw=item['raw']
        assert raw==prior['raw'] and h((D/item['path']).read_bytes())==item['sha256']
        roi,_,center=a17(scene,src['frames'][raw//5],by_raw[raw])
        with np.load(D/item['path'],allow_pickle=False) as logits:
            cars=logits['vehicle'].astype(np.uint8)
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(cars,connectivity=8)
        overlaps=[]
        for label in range(1,n):
            hit=int(((labels==label)&roi).sum())
            if not hit:
                continue
            cells=int(stats[label,cv2.CC_STAT_AREA])
            pos=centroids[label][::-1]*.5-49.75
            overlaps.append(dict(cells=cells,hit=hit,center_m=pos.round(4).tolist(),
                                 offset_m=(pos-center).round(4).tolist(),
                                 iou=round(hit/(cells+prior['total']-hit),5)))
        assert sum(x['hit'] for x in overlaps)==prior['vehicle_hit']
        rows.append(dict(raw=raw,truth=prior['center_forward_left_m'],components=overlaps))
    dest=path.with_name(path.stem+'_components.json')
    data=dict(source=path.name,sha256=base['sha256'],
              method='All 8-connected vehicle regions intersecting the footprint. Coordinates are [forward,left]. Offset is component centroid minus a17 center, not a predicted object ID or box.',
              steps=rows)
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(dest.name,[(r['raw'],[c['offset_m'][0] for c in r['components']]) for r in rows])

if __name__=='__main__':
    for name in sys.argv[1:]:
        components(D/name)
