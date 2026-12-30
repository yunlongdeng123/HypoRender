"""Post-review case study for the only vehicle with a paired regression in both regions."""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contact_review as cv
from build_runtime import J,sha,save,read,put,HERE
Q=J/'score'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def run():
    r=read(Q/'review10.json')
    assert 'paired_actor_regression/a11' in r['problems']
    x,y=r['score']['actors']['a11']['worst']['raw']
    scene=cv.sp.check_inputs()
    prev,old,_,_=cv.sp.source('F10',scene)
    cur,new,_,_=cv.sp.source('I10',scene)
    tab=read(Q/'tracks.json')['actors']['a11']['observations']
    paired={j:{t:row[8]-row[7] for row in tab for t,c in [row[:2]] if c==j and x<=t<=y and row[2]>=128} for j in (0,1)}
    assert set(paired[0])==set(paired[1])==set(range(x,y+1))
    ts=sorted(paired[1]);n=len(ts)
    raw=max(ts,key=paired[1].get)
    rows=[]
    for j in (0,1):
        k=raw,cv.e.CAMS[j]
        (record,cut,mask,_),=[v for v in cv.sp.regions(scene,k) if v[0]['actor']=='a11']
        gt=cv.e.gt_at(scene,k)
        a,b=[cv.pinned_rgb(folder,files,k) for folder,files in ((prev,old),(cur,new))]
        blob,layout=cv.panel([gt[cut],gt[cut],a[cut],b[cut]],mask,11,*k,record['pixels_480'],record['core_480'])
        dest=Q/'extra'/f'a11_{raw:03}_{j}.webp'
        put(dest,blob)
        rows.append(dict(actor='a11',raw=raw,camera=k[1],file=dest.name,sha256=sha(dest),layout=layout,kind='followup',
            window=[x,y],mean_delta=sum(paired[j].values())/n,worse=sum(v>0 for v in paired[j].values()),n=n))
    save(Q/'extra/cases.json',dict(posthoc=True,selection='Largest left increase in worst 10-time paired block, matched front frame',rows=rows,
            source=sha(Path(__file__)),review=sha(Q/'review10.json')))
    print([(p['raw'],p['camera'],p['mean_delta'],p['worse']) for p in rows],sha(Q/'extra/cases.json'))
if __name__=='__main__':run()
