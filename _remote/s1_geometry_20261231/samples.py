"""Fixed, lossless sample crops for offline side-by-side inspection. No resampling."""
from pathlib import Path
import os,sys,io,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import put,save,sha,read,PRIOR
import score_scan as sc
from score_scan import e,cv,np,Image,CAMS,ROOT,ROB
from types import SimpleNamespace

VIDEOS=('S10','G10','Omni40')
OPS=('identity','delete','left','right')
def selected():
    items=read(ROB/'edit_plan.json')['requests']
    for num in (3,11,7,25,12,20,10,22):
        req=next(r for r in items if r['actor']=='a%d'%num)
        a=req['anchor']
        i,c=a['raw'],CAMS.index(a['camera'])
        with np.load(ROOT/'masks'/('%03d_%d.npz'%(i,c)),allow_pickle=False) as z:
            y,x=np.where(z['physical']==a['code'])
        assert len(x)==a['pixel_count']
        width=min(max(320,2*(int(x.max()-x.min())+1)+156),960)
        height=min(max(220,2*(int(y.max()-y.min())+1)+104),640)
        left=min(960-width,max(0,int(x.min()+x.max()+1)-width//2))
        top=min(640-height,max(0,int(y.min()+y.max()+1)-height//2+12))
        yield num,i,c,(left,top,width,height),True
    for row in read(ROB/'illustrations.json')['rows']:
        if row['actor'] in (3,11):
            yield row['actor'],row['raw'],row['camera'],row['xywh'],False
def make():
    out=ROOT/'examples'
    model=read(ROOT/'score/summary.json')
    assert model['model']=='G10' and model['production']
    ctx=sc.context(SimpleNamespace(test=False,verify=True))
    ctx['sources']['S10']=(PRIOR/'F10',read(PRIOR/'F10/manifest.json')['files'])
    edits={};folders={}
    for tag in VIDEOS:
        root=folders[tag]=ROOT/'editgeo'/tag if tag=='G10' else PRIOR/'edits'/tag
        d=read(root/'manifest.json')
        assert d['status']=='PASS' and d['model']==tag and d['plan']==sha(ROB/'edit_plan.json')
        edits[tag]={('a%d'%int(r['actor'][1:]),r['raw'],r['camera']):({op:v['png'] for op,v in r['ops'].items()} if tag=='G10' else r['sha256']) for r in d['rows']}
    records=[]
    for n,i,c,(x,y,w,h),changed in selected():
        k=i,CAMS[c];a='a%d'%n
        base=cv.frame(ctx['scene'],ctx['sources'],k)
        crop=lambda im:im[y:y+h,x:x+w]
        # First strip is ground truth and three unedited renders.
        rows=[np.hstack([crop(base[key]) for key in ['real',*VIDEOS]])]
        if changed:
            for op in OPS:
                ims=[]
                for tag in VIDEOS:
                    path=folders[tag]/a/('%03d_%s'%k)/(op+'.png')
                    assert sha(path)==edits[tag][a,i,CAMS[c]][op]
                    img=np.array(Image.open(path).convert('RGB'))
                    if op=='identity':
                        assert int(np.abs(img.astype('i')-base[tag]).max())<=2
                    ims.append(crop(img))
                if op!='identity':
                    rows.append(np.hstack([crop(base['real']),*ims]))
        im=np.vstack(rows)
        buf=io.BytesIO()
        Image.fromarray(im).save(buf,format='WEBP',lossless=True,method=4)
        assert np.array_equal(im,np.asarray(Image.open(io.BytesIO(buf.getvalue()))))
        path=out/f'{a}_{i:03}_{c}.webp'
        put(path,buf.getvalue())
        records.append(dict(actor=a,raw=i,camera=CAMS[c],xywh=[x,y,w,h],file=path.name,sha256=sha(path),bytes=path.stat().st_size,edit=changed))
    save(out/'samples.json',dict(columns=['real',*VIDEOS],operations=OPS,unedited_reference_column=0,
        source=sha(Path(__file__)),score=sha(ROOT/'score/summary.json'),rows=records))
    print(len(records),sum(r['bytes'] for r in records))
if __name__=='__main__':
    if sys.argv[1:]==['--plan']:print(list(selected()))
    elif not sys.argv[1:]:make()
    else:raise SystemExit('optional --plan')
