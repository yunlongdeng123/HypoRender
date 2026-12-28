"""Cross-check against the actual per-step depth-anchor counters. No renders."""
from pathways import *
def run():
    cache=loadcache()
    census={};observed=collections.defaultdict(Counter)
    checks=Counter()
    for p in paths:
        for line in (p/'steps.jsonl').open():
            r=json.loads(line)
            raw=r['raw'];c=codes[r['camera_name']];st=r['step']
            assert raw%5!=4
            observed[raw,c][r['stats']['depth_anchor_pixels']]+=1
            checks['rgb960' if st>10000 else 'rgb480']+=1
    assert len(observed)==480 and sum(checks.values())==20000
    details=[]
    for (i,c),view in sorted(rows.items()):
        if c=='F':
            with np.load(D/f'cache/camera_{i:03}.npz') as d:lab=d['labels']
        else:
            v=rows[i,c]
            with Image.open(v['instance']) as x:source=np.asarray(x)
            with Image.open(v['valid']) as x:valid=np.asarray(x)>0
            sem=np.load(v['semantic'])
            valid&=((source==0)&(sem<=10))|(np.isin(source,actors)&np.isin(sem,(13,14,15,16,17,18)))
            lab=np.where(valid,source,255)
        er_bg=cv2.erode((lab==0).astype('B'),np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=1)>0
        saved=cache[f'{i:03}/'+CAM[c]]
        mask=er_bg&saved['measured'].numpy()
        n=int(mask.sum())
        assert list(observed[i,c])==[n],(i,c,n,observed[i,c])
        checks[c+'_observations']+=1
        checks[c+'_steps']+=observed[i,c][n]
        if c=='F' and (i in sets[4] or i in sets[18]):
            details.append(dict(raw=i,anchors=n,weight=float(saved['geometry'].numpy()[mask].sum())))
    result=dict(status='passed',confidence_sha256=sha(LR/'training_confidence.pt'),logged_depth_anchor_matches=checks,matched_frames=details)
    print(dict(checks));(out/'verify.json').write_text(json.dumps(result,separators=(',',':')))
if __name__=='__main__':run()

