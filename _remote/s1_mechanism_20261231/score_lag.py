"""Score the single-frame transfer controls with frozen masked LPIPS."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_probes import HERE,cores,maps,e,ROOT,OUT,view,record,space,K,np
def main():
    space()
    ctx=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==ctx[-1]['weights']
    net=ph.vis.network()
    os.sched_setaffinity(0,{cores[-1]})
    rows=[];inputs={}
    assert e.sha(ROOT/'cohort/keys.json')==K
    keys=[r for r in e.read(ROOT/'cohort/keys.json') if r['group']=='left_only']
    with ph.torch.no_grad():
        for tag in sorted({r['actor'] for r in keys}):
            dates={r['raw'] for r in keys if r['actor']==tag}
            targets={(t,s) for t in dates for s in (-1,1) if t+5*s in dates}
            f=OUT/f'lag_{tag}.json'
            d=e.read(f)
            assert d['keys']==K and d['actor']==tag and d['source']==e.sha(HERE/'lag.py')
            assert d['probe']==e.sha(HERE/'probe.py') and d['checkpoint']==e.read(ROOT/'STOP_AT_10000.json')['checkpoint']
            inputs[tag]=e.sha(f)
            for r in d['rows']:
                t,s=r['raw'],r['sign']
                targets.remove((t,s))
                assert [v['source'] for v in r['stats']]==[t,t+s,t+5*s]
                gt,pred,body,core,valid,prior=view(ctx,tag,t)
                native=pred('G10')
                for a in (gt,native):a[~body]=128
                path=OUT/r.pop('file')
                assert e.sha(path)==r.pop('sha')
                frames=[native]
                for rgb in np.load(path,allow_pickle=False):
                    im=native.copy();im[body]=rgb;frames.append(im)
                lp=[float(ph.lp(net,[gt,im],valid)[0]) for im in frames]
                assert len(lp)==7 and abs(lp[0]-prior[0])<2.e-6
                rows.append(dict(actor=tag,**r,lp=lp))
            assert not targets
    assert len(rows)==110 and not ph.torch.cuda.is_initialized()
    record(HERE/'lag.json',dict(order=['native','self_dc','self_plus','near_dc','near_plus','far_dc','far_plus'],
      source=e.sha(Path(__file__)),fit=e.sha(HERE/'lag.py'),inputs=inputs,rows=rows))
if __name__=='__main__':main()
