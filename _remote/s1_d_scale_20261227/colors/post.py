"""Calibrate one D checkpoint with the unchanged 5K appearance model."""
from pathlib import Path
import argparse,os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from colors.capture import HERE,BASE,PIN,STEPS,cap
sys.path.insert(0,str(BASE))
from appearance import fit
from appearance.capture import CAMS,HELD,TRAIN,sha,read,save
from appearance.post import apply,paired,seam_module,physical_layers
from PIL import Image
import cv2
import numpy as np
W = Path('/root/autodl-tmp/_wsjob')
OLD = W/BASE.name
D5K = 'c8fa1a8924b6aeb763dc636a43e21a947cfa02992cbab70e3224ecd391c3d8cc'
assert sha(BASE/'appearance/post.py')=='d73602f9b7b0e0669524ee44fdc5862acac81899c3794a4cba08a0f1ad4b7586'
assert sha(fit.__file__)=='904b04564c53122c3c5aa10454ff1b6ef935ddf4d7e8d38c938c00de5f0ff78e'


def holdout(path,step,digest):
    meta = read(path/'manifest.json')
    assert meta['checkpoint']==digest and not meta['smoke'] and meta['step']==step
    files = {}
    assert len(meta['views'])==117
    for row in meta['views']:
        i,c = row['raw'],row['camera']
        key = f'{i:03}_{c}.png'
        f = path/'pred'/key
        assert row['held'] and i in HELD and c in CAMS
        assert sha(f)==row['output']['sha256']
        files[i,c] = f
    assert len(files)==117
    return files,dict(manifest=sha(path/'manifest.json'))


def run(root, *, replay_d5k=False):
    root = Path(root).resolve()
    assert root.name=='appearance'
    manifest = read(root/'capture.json')
    digest = manifest['checkpoint']
    assert manifest['capture']==PIN and manifest['save_held']
    assert tuple(manifest['held'])==HELD and not set(HELD).intersection(TRAIN)
    if replay_d5k:
        step = 5000
        assert digest==D5K
        baseline = OLD/'D/job/holdout'
    else:
        step = STEPS[root.parent.name]
        baseline = root.parent/'job/holdout'
        stage = read(root/'stage.json')
        assert stage['step']==step and stage['checkpoint']==digest
        assert stage['source']==sha(HERE/'capture.py') and stage['capture_sha']==sha(root/'capture.json')
    # Freeze all parameters before reading the first held-out image.
    result,grid,heads = fit.calibrate(root)
    assert result['checkpoint']==digest
    source,meta = holdout(baseline,step,digest)
    sm = seam_module()
    pred = root/'pred'
    pred.mkdir(exist_ok=True)
    v = cap.views()
    rows = []
    grouped = {}
    sky = []
    out_of_range = []
    for i in HELD:
        data = {k:sm.source(sm.V[i,k]) for k in sm.CAM}
        images = [{},{}]
        for k,c in sm.CAM.items():
            stem = f'{i:03}_{c}'
            item = manifest['files'][stem+'.npz']
            assert sha(source[i,c])==item['prediction']
            x,t = physical_layers(root,stem,item,None)
            y = apply(v[i,c],x,t,grid,heads[k-1])
            assert np.isfinite(y).all()
            pic = np.rint(y.clip(0,1)*255).astype('B')
            target = pred/(stem+'.png')
            if not target.exists():
                assert cv2.imwrite(str(target),pic[:,:,::-1])
            assert np.array_equal(pic,cv2.imread(str(target),-1)[:,:,::-1])
            out_of_range.append(float(((y<0)|(y>1)).mean()))
            before = cv2.imread(str(source[i,c]),-1)
            images[0][k] = sm.luma(before)
            images[1][k] = sm.luma(pic[:,:,::-1])
            def canvas(a):
                return np.asarray(Image.fromarray(a).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518))).astype('d')
            real = canvas(cv2.imread(v[i,c]['image'],1)[:,:,::-1])
            psnr = [0.]+[float(-10*np.log10(np.mean((real-canvas(a))**2)/255**2)) for a in (before[:,:,::-1],pic)]
            rows.append(dict(raw=i,camera=c,file=target.name,sha=sha(target),psnr=psnr))
        for k,j,tag in ((3,1,'R_to_F'),(1,3,'F_to_R'),(2,1,'L_to_F'),(1,2,'F_to_L')):
            for region in ('sky','road'):
                q = sm.strips(i,k,j,data,region,[h[k] for h in images])
                if q:
                    grouped.setdefault(tag+'_'+region,[]).append(q)
        pair = sm.sky_pairs(i,data,images)
        if pair:
            sky.append(pair)
    assert len(sky)==39 and len(rows)==117 and len(list(pred.glob('*.png')))==117
    strips = {k:{label:paired(group,label) for label in ('abs_effect','signed_effect','boundary')} for k,group in grouped.items()}
    visual = {}
    for c in ('all',*CAMS):
        q = paired([x for x in rows if c=='all' or x['camera']==c],'psnr')
        q['mean'] = q['mean'][1:]
        visual[c] = q
    paths = dict(fit=sha(root/'fit.json'),capture=sha(root/'capture.json'),source=sha(__file__),seam=sha(sm.__file__),baseline=meta['manifest'])
    out = dict(checkpoint=manifest['checkpoint'],step=step,replay_A=False,replay_D5K=replay_d5k,hashes=paths,
        methods=['real','raw','calibrated'],psnr_order=['raw','calibrated'],delta='calibrated minus raw',
        psnr=visual,mean_before_clipping_out_of_gamut=float(np.mean(out_of_range)),
        seam=strips,sky={k:paired(sky,k) for k in ('mae','residual','signed')},
        frames=[dict(raw=r['raw'],abs_effect=r['abs_effect'],signed_effect=r['signed_effect']) for r in grouped['R_to_F_sky']])
    save(root/'predictions.json',dict(hashes=paths,rows=rows))
    out['predictions_sha'] = sha(root/'predictions.json')
    save(root/'metrics.json',out)
    print('calibrated',root,'PSNR',visual['all']['mean'],'right sky',strips['R_to_F_sky']['abs_effect']['mean'],'front sky',strips['F_to_R_sky']['abs_effect']['mean'],flush=True)
    return out


def reproduce():
    import tempfile
    src = OLD/'D/appearance'
    # Reuse the recorded native predictions only as immutable input.
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)/'appearance'
        root.mkdir()
        for f in [src/'capture.json', *src.glob('*.npz')]:
            if f.name!='supported.npz':
                (root/f.name).symlink_to(f)
        metrics = run(root,replay_d5k=True)
        archived = read(src/'metrics.json')
        for key in ('checkpoint','seam','sky','psnr','frames','mean_before_clipping_out_of_gamut'):
            assert archived[key]==metrics[key],key
        assert read(src/'predictions.json')['rows']==read(root/'predictions.json')['rows']
        with np.load(src/'supported.npz') as x,np.load(root/'supported.npz') as y:
            for name in ('grid','response'):
                assert np.array_equal(x[name],y[name])
        save(HERE/'refit_5k.json',dict(checkpoint=D5K, source=sha(__file__), capture_sha=sha(src/'capture.json'),
            original_metrics=sha(src/'metrics.json'), exact_png_sha=117, exact_parameters=True,
            identical_metrics=['psnr','seam','sky','frames','mean_before_clipping_out_of_gamut'],
            train=480, held=117, psnr=metrics['psnr']['all']['mean'],
            scope='CPU recalibration using immutable D 5K capture. No new rendering or training.'))
        print('D 5K re-fit verified',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument('root',type=Path,nargs='?')
    arg.add_argument('--replay-D5K',dest='test',action='store_true')
    args = parser.parse_args()
    if args.test:
        reproduce()
    else:
        run(args.root)
