"""Frozen interventions on the original body mask. Never alter image background."""
import os,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
BASE=H.parent/'s1_mechanism_20261231'
sys.path[:0]=[str(H),str(BASE)]
from extract import seal,D,sha,read
from detail import measure
from score_probes import e,space,maps,view,ROOT,cores,np,K
def evaluate(f,ctx,net,ph,keys):
    d=read(f)
    assert d['keys']==K and d['checkpoint']==read(ROOT/'STOP_AT_10000.json')['checkpoint']
    for src,h in d['code'].items():
        path=next(p/src for p in (H,BASE,BASE.parent/'s1_geometry_20261231') if (p/src).exists())
        assert sha(path)==h
    assert [r['raw'] for r in d['rows']]==sorted(r['raw'] for r in keys if f.name==f"z_{r['group']}_{r['actor']}.json")
    rows=[]
    for r in d['rows']:
        tag,raw=r['actor'],r['raw']
        gt,pred,body,core,valid,prior=view(ctx,tag,raw)
        file=D/r['file']
        assert file.parent==D and sha(file)==r['sha']
        vals=np.load(file,allow_pickle=False)
        assert vals.shape==(3,body.sum(),3) and vals.dtype==np.uint8
        images={k:pred(k) for k in ['G10','Omni40']}
        for key,rgb in zip(d['order'],vals):
            im=images['G10'].copy();im[body]=rgb;images[key]=im
        detail=measure(gt,images,body,core)
        scores={}
        gt[~body]=128
        for k,im in images.items():
            im[~body]=128
            scores[k]=dict(lp=float(ph.lp(net,[gt,im],valid)[0]),
                psnr=float(-10*np.log10(np.mean(((im[body].astype('d')-gt[body])/255)**2))),
                **detail[k])
        err=max(abs(scores[k]['lp']-prior[j]) for k,j in [('G10',0),('Omni40',2)])
        assert err<2e-6,err
        rows.append(dict(actor=tag,raw=raw,group=r['group'],err=err,scores=scores))
    print(f.name,{k:round(float(np.mean([r['scores'][k]['lp'] for r in rows])),6) for k in scores},flush=True)
    seal(H/('score_'+f.name),dict(source=sha(f),reader=sha(BASE/'score_probes.py'),scorer=sha(H/'score.py'),
        detail=sha(H/'detail.py'),rows=rows))
def main():
    space()
    keys=[r for r in read(ROOT/'cohort/keys.json') if r['group'].startswith('left_')]
    assert len(keys)==150 and sha(ROOT/'cohort/keys.json')==K
    ctx=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==ctx[-1]['weights']
    net=ph.vis.network()
    os.sched_setaffinity(0,{cores[-1]})
    files={H/f"z_{r['group']}_{r['actor']}.json" for r in keys}
    assert len(files)==9
    end=time.monotonic()+1800
    with ph.torch.no_grad():
        while files:
            for f in sorted(p for p in files if p.exists() and time.time()-p.stat().st_mtime>1):
                if '--resume' not in sys.argv or not (H/('score_'+f.name)).exists():evaluate(f,ctx,net,ph,keys)
                files.remove(f)
            if files:
                assert '--follow' in sys.argv and time.monotonic()<end
                time.sleep(4)
    assert not ph.torch.cuda.is_initialized()
    print('verified all',flush=True)
if __name__=='__main__':main()
