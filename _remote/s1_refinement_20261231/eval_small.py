"""Verify the two additional controls at equal 32-step budget."""
from pathlib import Path
import sys,os,time,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import H,BASE,cores,maps,e,ROOT,OUT,view,space,K,np
def main():
    space()
    ctx=maps.data()
    assert e.sha(ROOT/'cohort/keys.json')==K
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==ctx[-1]['weights']
    net=ph.vis.network()
    os.sched_setaffinity(0,{cores[-1]})
    with ph.torch.no_grad():
        for tag in ('a23','a19','a10','a1'):
            path=OUT/f'more_left_only_{tag}.json'
            end=time.monotonic()+900
            while not path.exists():
                assert time.monotonic()<end
                time.sleep(4)
            v=e.read(path)
            assert v['actor']==tag and v['keys']==K and v['order']==['clone_32','small_32']
            for f,digest in v['source'].items():assert e.sha(H.parent/f)==digest
            ref=e.read(H/f'result_ramp_left_only_{tag}.json')
            assert v['checkpoint']==ref['checkpoint']
            assert [x['raw'] for x in v['rows']]==[x['raw'] for x in ref['rows']]
            rows=[]
            for r in v['rows']:
                raw=r['raw']
                gt,pred,body,core,valid,prior=view(ctx,tag,raw)
                native=pred('G10')
                f=OUT/r['file'];assert f.parent==OUT and e.sha(f)==r['hash']
                x=np.load(f,allow_pickle=False)
                assert x.shape==(2,body.sum(),3)
                for im in gt,native:im[~body]=128
                rec=dict(actor=tag,raw=raw,lp={},psnr={})
                for k,rgb in zip(['native']+v['order'],[native[body],*x]):
                    im=native.copy();im[body]=rgb
                    rec['lp'][k]=float(ph.lp(net,[gt,im],valid)[0])
                    rec['psnr'][k]=float(-10*np.log10(np.mean(((rgb.astype('d')-gt[body])/255)**2)))
                assert abs(rec['lp']['native']-prior[0])<2.e-6
                rows.append(rec)
            doc=dict(v,scorer=e.sha(Path(__file__)),input=e.sha(path),rows=rows)
            raw=(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
            dest=H/('result_'+path.name)
            if dest.exists():assert dest.read_bytes()==raw
            else:dest.write_bytes(raw)
            print(tag,len(rows),'OK')
    assert not ph.torch.cuda.is_initialized()
if __name__=='__main__':main()
