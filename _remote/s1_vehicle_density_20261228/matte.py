"""Read-only alpha/edge comparison on the fixed illustration subset. No inference."""
from quality import z,n,read,sha,save,here,im,np,cv2,cams,crop
refs=read(here/'quality_control.json')['rows']
arms=['A','P05']
src=[read(here/f'screen_{k}.json') for k in arms]
assert src[0]['examples'].keys()==src[1]['examples'].keys()
views=n.cap.views()
def table(r):
    i,t,c=r['raw'],int(r['actor'][1:])+1,r['camera']
    cam=next(k for k in cams if cams[k]==c)
    row=views[i,cam]
    _,valid=n.gt_for(row)
    for k in ['instance','semantic','valid']:assert sha(row[k])==row['input_sha256'][k]
    lab=cv2.imread(row['instance'],-1)
    sem=np.load(row['semantic'],allow_pickle=False)
    m=((lab==t)&(sem>=13)&(sem<=18)&valid[::2,::2]).repeat(2,0).repeat(2,1)&valid
    x0,y0,x1,y1=r['xyxy']
    box=np.s_[y0:y1,x0:x1]
    inside=cv2.erode(m.astype('B'),np.ones((7,7),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)[box]
    outer=(cv2.dilate(m.astype('B'),np.ones((23,23),'B'))[box]>0)&(cv2.dilate(m.astype('B'),np.ones((7,7),'B'))[box]==0)&valid[box]
    body=m[box]
    assert (int(inside.sum()),int(body.sum()),int(outer.sum()))==(r['inner'],r['n'],r['outer'])
    out={}
    for arm,s in zip(arms,src):
        e=s['examples'][r['key']]
        assert e['xyxy']==r['xyxy']
        b=im(e['file'],e['sha'])
        assert b.shape==(y1-y0,2*(x1-x0),3)
        a=b[:,x1-x0:,0].astype('d')/255
        mean=lambda v:float(v.mean()) if v.size else None
        out[arm]=dict(core_alpha=mean(a[inside]),core_covered=mean(a[inside]>=.5),body_covered=mean(a[body]>=.5),
            rim_alpha=mean(a[body&~inside]),outside_alpha=mean(a[outer]),outside_covered=mean(a[outer]>=.5))
    return dict(key=r['key'],actor=r['actor'],n_body=int(body.sum()),n_inside=int(inside.sum()),n_ring=int(outer.sum()),**out)
rows=[table(r) for r in refs if r['key'] in src[0]['examples']]
assert len(rows)==len(src[0]['examples'])
summary={}
for a in sorted(set(r['actor'] for r in rows)) + ['all']:
    rr=[r for r in rows if r['actor']==a or a=='all']
    out={'n':len(rr)}
    for m in rr[0]['A']:
        x=np.array([[r[k][m] for k in arms] for r in rr if r['A'][m] is not None])
        if x.size:out[m]=dict(n=len(x),mean=np.round(x.mean(0),6).tolist())
    summary[a]=out
    print(a,len(rr),*[out[m]['mean'] for m in ('core_alpha','body_covered','outside_alpha')])
save(here/'matte.json',dict(source=sha(__file__),screen=[sha(here/f'screen_{k}.json') for k in arms],arms=arms,
    protocol='Fixed illustrations only. Independent single-car alpha, 8-bit. Core is 7x7 erosion of the same vehicle proxy as quality.py. Rim is interior difference. Outer ring 4-11 px. Independent layer includes occluded surfaces. Outside alpha is descriptive, not an error against a segmentation truth.',rows=rows,summary=summary))
