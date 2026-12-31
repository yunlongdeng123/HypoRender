"""Score both residual arms on complementary frames with the original masked Alex LPIPS."""
import sys,hashlib,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import save,space
import attribution_maps as maps
from attribution_maps import np,e,photo,ROOT
out=ROOT/'color'
def stats(rows):
    lp=np.array([r['lp'] for r in rows]);psnr=np.array([r['psnr'] for r in rows])
    return dict(n=len(rows),lpips=lp.mean(0).tolist(),psnr=psnr.mean(0).tolist(),
        wins_parent_vs_native=int((lp[:,1]<lp[:,0]).sum()),wins_split_vs_parent=int((lp[:,2]<lp[:,1]).sum()),
        wins_split_vs_native=int((lp[:,2]<lp[:,0]).sum()),split_delta=float((lp[:,2]-lp[:,1]).mean()),
        retained_mass=float(np.mean([r['retained'] for r in rows])),
        replay_mae8=float(sum(r['core_replay_mae']*r['core_replay_n'] for r in rows)/sum(r['core_replay_n'] for r in rows)))
def run():
    space()
    scene,sources,refs,header=maps.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==header['weights']
    net=ph.vis.network()
    man=e.read(out/'predictions.json')
    assert man['source']==e.sha(HERE/'color_split.py') and man['kernel']==e.sha(HERE/'color_weights.cpp')
    assert man['checkpoint']==e.read(ROOT/'STOP_AT_10000.json')['checkpoint']
    keys={(x['actor'],x['raw'],x['camera']):x['group'] for x in e.read(ROOT/'cohort/keys.json') if x['group'].startswith('left_')}
    assert len(keys)==len(man['views'])==150 and man['keys']==e.sha(ROOT/'cohort/keys.json')
    records=[]
    with ph.torch.no_grad():
        for r in man.pop('views'):
            key=r['raw'],r['camera'];tag=r['actor'];name=e.filename(key)
            assert keys.pop((tag,*key))==r['group']
            root,files=sources['G10']
            meta,prior=refs[key][tag]
            assert all(r[k]==v for k,v in meta.items())
            (_,cut,body,core),=[v for v in photo.regions(scene,key) if v[0]['actor']==tag]
            assert r['core_replay_n'] and r['retained']>.5
            gt=e.gt_at(scene,key)[cut].copy()
            native=e.image(root/name,files[name]['native'])[cut].copy()
            for a in gt,native:a[~body]=128
            path=out/r['file']
            assert e.sha(path)==r['hash']
            images=[native]
            for vals in np.load(path,allow_pickle=False):
                im=native.copy();im[body]=vals;images.append(im)
            lp=[float(ph.lp(net,[gt,im],scene['valid'][key[1]][cut])[0]) for im in images]
            psnr=[float(-10*np.log10(np.mean(((im[body].astype(float)-gt[body])/255)**2))) for im in images]
            error=abs(lp[0]-prior[0])
            assert error<2e-6
            records.append(dict(**{k:r[k] for k in ('actor','raw','group','core_replay_n','core_replay_mae','retained')},
                lp=lp+[prior[2]],psnr=psnr,error=error))
    assert not keys and not ph.torch.cuda.is_initialized()
    groups={}
    for group in ('left_only','left_paired'):
        rows=[r for r in records if r['group']==group]
        by_actor={tag:stats([r for r in rows if r['actor']==tag]) for tag in sorted({r['actor'] for r in rows})}
        groups[group]=dict(overall=stats(rows),by_actor=by_actor,
          by_parity=[stats([r for r in rows if r['raw']%2==k]) for k in (0,1)])
        print(group,groups[group]['overall'])
    doc=dict(groups=groups,parameter=man,source=e.sha(Path(__file__)),data=e.sha(out/'predictions.json'),
        max_error=max(v['error'] for v in records),observations=records,lpips_order=['G10','parent','split','Omni40'],
        psnr_order=['G10','parent','split'],protocol='Post-fit additive DC on fixed isolated G10 Gaussian weights with or without a local longest-axis color contrast. Fit separately per cohort and actor. Predict each time from the opposite parity. The 597-image checkpoint is unchanged. This does not test geometric densification during training.')
    file=HERE/'color_eval.json'
    if '--verify' in sys.argv:assert file.exists()
    save(file,doc)
    print(e.sha(file),'PASS')
if __name__=='__main__':run()
