"""Four deterministic median-time examples, native resolution, body-only diagnostic signals."""
import sys,os,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_probes import HERE,cores,maps,e,ROOT,OUT,view,record,space,K,np
from PIL import Image
def main():
    space()
    ctx=maps.data()
    os.sched_setaffinity(0,{cores[-1]})
    order=['real','native','clone_0','split_0','ordered_0','clone_64','split_64','ordered_64','omni']
    rows=[]
    for tag in ['a10','a1','a19','a23']:
        f='physical_left_only_'+tag+'.json'
        d=e.read(OUT/f)
        assert e.read(HERE/f)['input']==e.sha(OUT/f)
        pick=d['rows'][len(d['rows'])//2]
        assert e.sha(OUT/pick['file'])==pick['hash']
        gt,pred,body,core,valid,prior=view(ctx,tag,pick['raw'])
        x=pred('G10')
        cells={'real':gt,'native':x,'omni':pred('Omni40')}
        for k,v in zip(d['order'],np.load(OUT/pick['file'],allow_pickle=False)):
            if k in order:
                image=x.copy();image[body]=v
                cells[k]=image
        # Only the scored pixels are comparable. Neutral gray is exactly
        # the fill used by the LPIPS scorer.
        ys,xs=np.where(body)
        bounds=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
        for im in cells.values():im[~body]=128
        im=np.concatenate([cells[k][bounds] for k in order],axis=1)
        bio=io.BytesIO()
        Image.fromarray(im).save(bio,'WEBP',lossless=True,method=5)
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(bio.getvalue()))),im)
        path=OUT/(tag+'_example.webp')
        if path.exists():assert path.read_bytes()==bio.getvalue()
        else:path.write_bytes(bio.getvalue())
        rows.append(dict(actor=tag,raw=pick['raw'],width=im.shape[1]//len(order),height=im.shape[0],
            file=path.name,sha256=e.sha(path),bytes=path.stat().st_size))
    record(HERE/'samples.json',dict(order=order,rows=rows,script=e.sha(Path(__file__))))
if __name__=='__main__':main()
