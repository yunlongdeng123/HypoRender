"""Four deterministic mid-time crops on the scored pixels only."""
import sys,os,io,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import H,BASE,cores,maps,e,ROOT,OUT,view,space,K,np,save
from PIL import Image
def main():
    space()
    ctx=maps.data()
    os.sched_setaffinity(0,{cores[0]})
    order=['real','native','soft_32','p6_cold32','p6_warm','omni','clone_32','small_32']
    rows=[]
    dest=OUT/'report_final'
    dest.mkdir(exist_ok=True)
    for tag in ['a10','a1','a19','a23']:
        f='ramp_left_only_'+tag+'.json'
        d=e.read(OUT/f)
        assert e.read(H/('result_'+f))['input']==e.sha(OUT/f)
        pick=d['rows'][len(d['rows'])//2]
        assert e.sha(OUT/pick['file'])==pick['hash']
        gt,pred,body,core,valid,prior=view(ctx,tag,pick['raw'])
        x=pred('G10')
        cells={'real':gt,'native':x,'omni':pred('Omni40')}
        other='more_left_only_'+tag+'.json'
        extra=e.read(OUT/other)
        assert e.read(H/('result_'+other))['input']==e.sha(OUT/other)
        for samples in [d,extra]:
            row,=[r for r in samples['rows'] if r['raw']==pick['raw']]
            assert e.sha(OUT/row['file'])==row['hash']
            for k,v in zip(samples['order'],np.load(OUT/row['file'],allow_pickle=False)):
                if k in order:
                    image=x.copy();image[body]=v;cells[k]=image
        ys,xs=np.where(body)
        bounds=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
        for im in cells.values():im[~body]=128
        im=np.concatenate([cells[k][bounds] for k in order],axis=1)
        bio=io.BytesIO()
        Image.fromarray(im).save(bio,'WEBP',lossless=True,method=5)
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(bio.getvalue()))),im)
        path=dest/(tag+'_detail.webp')
        if path.exists():assert path.read_bytes()==bio.getvalue()
        else:path.write_bytes(bio.getvalue())
        rows.append(dict(actor=tag,raw=pick['raw'],width=im.shape[1]//len(order),height=im.shape[0],
            file=path.name,sha256=e.sha(path),bytes=path.stat().st_size))
    save(dest/'illustrations.json',dict(order=order,rows=rows,script=e.sha(Path(__file__))))
if __name__=='__main__':main()
