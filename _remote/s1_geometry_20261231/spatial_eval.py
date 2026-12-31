"""Masked, exact LPIPS of equal-count spatial and co-located alternatives."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from color_eval import maps,np,e,photo,ROOT,save,space
out=ROOT/'spatial'
def summarize(rows):
    x=np.asarray([r['lp'] for r in rows])
    ps=np.asarray([r['psnr'] for r in rows])
    return dict(n=len(x),lpips=x.mean(0).tolist(),psnr=ps.mean(0).tolist(),
        split_minus_clone=float((x[:,4]-x[:,2]).mean()),delta_before_fit=float((x[:,3]-x[:,1]).mean()),
        split_beats_clone=int((x[:,4]<x[:,2]).sum()),split_beats_original=int((x[:,4]<x[:,0]).sum()),
        alpha_mae=np.mean([r['alpha_mae'] for r in rows],axis=0).tolist(),
        active=np.mean([r['active'] for r in rows],axis=0).tolist(),
        retained=np.mean([r['retained'] for r in rows],axis=0).tolist())
def main():
    space()
    scene,sources,refs,header=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==header['weights']
    net=ph.vis.network()
    cohort=ROOT/'cohort/keys.json'
    assert e.sha(cohort)=='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
    expected={(x['actor'],x['raw'],x['camera']) for x in e.read(cohort) if x['group']=='left_only'}
    records=[];manifest={};counts={}
    with ph.torch.no_grad():
        for tag in sorted({r[0] for r in expected}):
            path=out/(tag+'.json')
            manifest[tag]=e.sha(path)
            doc=e.read(path)
            assert doc['source']==e.sha(HERE/'spatial_split.py') and doc['kernel']==e.sha(HERE/'color_weights.cpp')
            assert doc['checkpoint']==e.read(ROOT/'STOP_AT_10000.json')['checkpoint']
            assert doc['library']==e.sha(HERE/'color_split.py')
            rows={(r['raw'],r['arm']):r for r in doc.pop('rows')}
            for i in sorted({x[0] for x in rows}):
                pair=[rows.pop((i,arm)) for arm in ['clone','split']]
                key=i,pair[0]['camera']
                expected.remove((tag,*key))
                root,files=sources['G10'];name=e.filename(key)
                meta,prior=refs[key][tag]
                (_,cut,body,core),=[v for v in photo.regions(scene,key) if v[0]['actor']==tag]
                gt=e.gt_at(scene,key)[cut].copy()
                native=e.image(root/name,files[name]['native'])[cut].copy()
                for a in gt,native:a[~body]=128
                images=[native]
                for r in pair:
                    assert all(r[k]==v for k,v in meta.items())
                    before=r['before'];after=r['after']
                    assert after==before+before//4 and counts.setdefault(tag,[before,after])==[before,after]
                    f=out/r['file']
                    assert e.sha(f)==r['hash']
                    for vals in np.load(f,allow_pickle=False):
                        im=native.copy();im[body]=vals;images.append(im)
                lp=[float(ph.lp(net,[gt,v],scene['valid'][key[1]][cut])[0]) for v in images]
                psnr=[float(-10*np.log10(np.mean(((v[body].astype(float)-gt[body])/255)**2))) for v in images]
                error=abs(lp[0]-prior[0])
                assert error<2e-6
                records.append(dict(actor=tag,raw=i,lp=lp+[prior[2]],psnr=psnr,error=error,
                    **{k:[r[k] for r in pair] for k in ['active','alpha_mae','retained']}))
            assert not rows
    assert not expected and len(records)==75 and not ph.torch.cuda.is_initialized()
    by_actor={t:summarize([r for r in records if r['actor']==t]) for t in counts}
    parity=[summarize([r for r in records if r['raw']%2==k]) for k in (0,1)]
    result=dict(protocol='Frozen actor. Top quartile by opacity times longest sigma. Two co-located half-opacity clones versus two children at +/-0.6 sigma with 0.8 long-axis scale and 0.625 opacity multiplier. Preserve total mixture mass, mean and variance before compositing. Recompute camera and SH. Replace normalized self-color at original aggregate actor alpha. Fit DC changes on opposite time parity by actor. No geometry updates or training checkpoint writes.',
        source=e.sha(Path(__file__)),inputs=manifest,parameters=doc,max_error=max(v['error'] for v in records),
        order=['G10','clone_unfit','clone_fit','split_unfit','split_fit','Omni40_lpips_only'],counts=counts,
        all=summarize(records),parity=parity,by_actor=by_actor,observations=records)
    file=HERE/'spatial_eval.json'
    if '--verify' in sys.argv:assert file.exists()
    save(file,result)
    print(result['all'],e.sha(file),'PASS')
if __name__=='__main__':main()
