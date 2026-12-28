"""Cross-camera MAE and signed difference residual on the same 127 groups as eval/metrics."""
import os,sys,io
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'eval'))
import metrics as old
from metrics import np,read,sha,m,save,J,O
def run(tag):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    prior=tag=='20000_H'
    step=int(tag[:5])
    assert step in range(10000,35001,5000)
    base=J/'eval'/'20000' if prior else J/'scale_z'/str(step)/'eval'
    scores=(root.parent/'eval' if prior else root/'views')/'records'/f'metrics_{step}.json'
    ref=read(scores)
    cert=read(base/'manifest.json')
    assert ref['manifest']==sha(base/'manifest.json') and cert['ray_index']==sha(O/'ref/index.json')
    expected={r['name']:r for r in ref['rows']}
    motion=read(m.Z/'motion/index.json')['rows']
    rows={}
    for i in range(4,199,5):
        ims=old.sample_views(i,base,cert)
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                diff=np.stack([m.interp(u,x)-m.interp(v,y) for u,v in zip(ims[1],ims[side])],1)
                for t in np.unique(p[:,4]):
                    sel=p[:,4]==t
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(t),'static');key=f'{i:03}_{pair}_{actor}'
                    assert key not in rows and sel.sum()==expected[key]['n']
                    a=diff[sel];err=abs(a-a[:,:1]).mean((0,2))
                    np.testing.assert_allclose(err,expected[key]['residual'],rtol=0,atol=1e-7)
                    rows[key]=dict(actor=actor,pair=pair,raw=i,mae=abs(a).mean((0,2)),residual=err)
    assert set(expected)==set(rows) and len(rows)==127
    summary={}
    for part in ('static','vehicles'):
        for pair in ('LF','FR','all'):
            subset=[r for r in rows.values() if (r['actor']=='static')==(part=='static') and pair in ('all',r['pair'])]
            summary[part+'_'+pair]=dict(n=len(subset),**{k:np.mean([r[k] for r in subset],0).tolist() for k in ('mae','residual')})
    save(root/'views/records'/('cross_'+tag+'.json'),dict(summary=summary,checkpoint=cert['checkpoint'],metrics=sha(scores),order=ref['order'],source=sha(__file__)))
    print('RGB',summary['vehicles_all'],summary['static_all'])
if __name__=='__main__':run(sys.argv[1])
