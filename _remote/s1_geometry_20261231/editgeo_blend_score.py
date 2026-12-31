"""Score optional blend and raw edits against the same independent evidence.
Run after editgeo_blend.py and editgeo_score.py. Only pure rendering enters the blend.
"""
from pathlib import Path
import sys,json,argparse
SRC=Path(__file__).resolve()
sys.path.insert(0,str(SRC.parent))
import editgeo_blend as b
import editgeo_score as s
from editgeo_score import np,e,OUT,MASK,q
def stats(rgb,layers,w,m,op):
    key=op+'_'
    old=m[key+'old'];target=m[key+'arrive'];front=m[key+'blocked']
    deleted=layers['delete'];moved=layers[op]
    wt=w.astype('f')/255.
    image=np.rint(rgb['delete']*(1.-wt[:,None])+rgb[op]*wt[:,None]).astype('i2')
    owner=moved[0]*wt
    a=moved[2]*wt;d=deleted[2]*(1.-wt)
    z=(moved[3]*a+deleted[3]*d)/np.maximum(a+d,1e-6)
    before=moved[0]>=.5;after=owner>=.5
    depth=m[key+'z']
    valid=before[target]&(np.abs(moved[3,target]-depth)<=.5+.01*depth)
    kept=after[target]&(np.abs(z[target]-depth)<=.5+.01*depth)
    assert not np.any(after&~before)
    r={}
    def record(name,x):
        if len(x)>=8:r[key+name]=dict(n=len(x),count=int(x.sum()),value=float(100*x.mean()))
    record('arrive_raw_pct',before[target]);record('arrive_blend_pct',after[target])
    record('arrive_z_raw_pct',valid);record('arrive_z_blend_pct',kept)
    record('foreground_raw_pct',before[front]);record('foreground_blend_pct',after[front])
    record('old_raw_pct',before[old]);record('old_blend_pct',after[old])
    for label,p in [('foreground',front),('arrive',target),('old',old)]:
        record(label+'_rgb_raw_pct',s.diff(rgb['delete'][p],rgb[op][p])>=10)
        record(label+'_rgb_blend_pct',s.diff(rgb['delete'][p],image[p])>=10)
    # Denominators below are explicitly conditional on one model's own output.
    # They are never passed to the paired between-model aggregator.
    counts=dict(target_valid=int(valid.sum()),lost_valid=int((valid&~kept).sum()),
          owner_lost=int((valid&~after[target]).sum()),foreground_bad=int(before[front].sum()),
          recovered=int((before[front]&~after[front]).sum()))
    return r,counts
def check():
    n=24;first=np.arange(8);second=first+8;last=first+16
    m=dict(left_old=last,left_arrive=first,left_blocked=second,left_z=np.ones(8)*4)
    raw=np.ones((4,n),'f');raw[3]=4.
    deleted=raw.copy();deleted[0]=0.
    maps=dict(delete=deleted,left=raw)
    images=dict(delete=np.zeros((n,3),'i2'),left=np.full((n,3),100,'i2'))
    w=np.full(n,255,'u1');w[second]=0;w[1]=0
    r,c=stats(images,maps,w,m,'left')
    assert c==dict(target_valid=8,lost_valid=1,owner_lost=1,foreground_bad=8,recovered=8)
    assert r['left_foreground_blend_pct']['value']==0 and r['left_arrive_blend_pct']['value']==87.5
    assert r['left_old_blend_pct']['value']==100
    print('BLEND_SCORE_UNIT_OK')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    check()
    if a.test:return
    assert e.sha(MASK/'manifest.json')==s.PIN
    base=e.read(OUT/'paired.json')
    assert base['script']==e.sha(s.SRC) and base['support']==s.PIN
    methods={t:s.load(t,False) for t in b.TAGS}
    receipt=b.BLEND/'manifest.json';m=e.read(receipt)
    assert m['script']==e.sha(b.SRC) and m['inputs']=={t:v['meta'] for t,v in methods.items()}
    counts={t:{op:{} for op in b.OPS} for t in methods};rows=[]
    for row in e.read(MASK/'manifest.json')['rows']:
        k=s.s.viewkey(row)
        file=MASK/row['file'];assert e.sha(file)==row['sha256']
        with np.load(file,allow_pickle=False) as z:areas={name:z[name] for name in z.files}
        obs=dict(actor=k[0],raw=k[1],camera=k[2],models={})
        for tag,data in methods.items():
            rgb,geo=s.read_sample(tag,data,k)
            vals=obs['models'][tag]={}
            for op in b.OPS:
                loc=tag/b.relative(row)/(op+'.u8')
                blob=(b.BLEND/loc).read_bytes()
                assert e.digest(blob)==m['files'][str(loc)]
                w=np.frombuffer(blob,'u1')
                scores,raw=stats(rgb,geo,w,areas,op)
                vals.update(scores)
                v=counts[tag][op]
                for name,val in raw.items():v[name]=v.get(name,0)+val
        rows.append(obs)
        if len(rows)%10==0:print('SCORED',len(rows),q.photo.resources(),flush=True)
    assert len(rows)==83
    for moves in counts.values():
        for v in moves.values():
            for name,num,den in [('false_suppression_pct','owner_lost','target_valid'),
                                 ('valid_loss_pct','lost_valid','target_valid'),
                                 ('recovery_pct','recovered','foreground_bad')]:
                v[name]=100*v[num]/v[den] if v[den] else None
    metrics=s.summarize(rows)
    for op in b.OPS:
        for label,raw in [('foreground','foreground_overwritten'),('arrive','arrive_owner'),('old','old_owner')]:
            name=op+'_'+label+'_raw_pct'
            if name in metrics:
                assert metrics[name]['equal_actors']==base['metrics'][op+'_'+raw+'_pct']['equal_actors']
    def store(name,obj):
        return q.save(OUT/(name+'.json'),(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode(),a.verify)
    summary=dict(status='OPTIONAL_RENDER_ONLY_COMPOSITE',blend=e.sha(receipt),script=e.sha(SRC),
            support=s.PIN,raw=e.sha(OUT/'paired.json'),rows=store('composition_rows',rows),
            metrics=metrics,pooled=counts,definitions=[
                'Use model-predicted rigid frame and dimensions, deletion alpha and depth, and translated visible owner only. Freeze 840 coefficient maps before reading scoring masks.',
                'Optional linear blend between shifted and deleted renders, also applied to alpha and premultiplied depth. Does not modify Gaussians or raw evaluation.',
                'Matched regions and equal-vehicle averaging as in paired.json. Foreground and old report translated visible mass >=0.5. Arrive reports the same on desired new support. Suffix z additionally tests depth. RGB measures response >=10 of 255.',
                'Pooled counts cover all supported samples including views with <8 hits. False suppression = lost owner among previously valid arrivals, valid loss also includes new depth mismatches. Recovery = previous foreground violations corrected. Denominators are model-specific.'])
    print('COMPOSITION_PASS',store('composition',summary),counts)
    for name,entry in sorted(metrics.items()):print(name,entry['equal_actors'])
if __name__=='__main__':main()
