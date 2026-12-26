"""Calibrate a completed capture, export 117 calibrated PNGs, compare seams on held times.

    $P -B appearance/post.py "$G/C/appearance"
    $P -B appearance/post.py "$G/appearance/A" --replay-A
"""
from pathlib import Path
import argparse, hashlib, importlib.util, os, sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from appearance import capture as cap, fit
from appearance.capture import CAMS, HELD, TRAIN, VIEWS, sha, read, save
from PIL import Image
import numpy as np
import cv2
cv2.setNumThreads(1)
DIR = Path(__file__).resolve().parent
PREV = DIR.parents[1]/'s1_median_seam_20261226'
W = Path('/root/autodl-tmp/_wsjob')
A = W/'s1_road_fov_20261225/road/job/holdout'
PIN = '8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
OLD = W/PREV.name


def seam_module():
    p = PREV/'seam/seam.py'
    assert sha(p)=='1887b8ca16bdeba1a958838a095f4a65655429aa4358313715818410c8598b6e'
    spec = importlib.util.spec_from_file_location('appearance_seam',p)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    assert tuple(lib.CAM.values())==CAMS and tuple(lib.HELD)==HELD and lib.VIEWS==VIEWS
    return lib


def physical_layers(root,stem,item,archive):
    if item['stored']:
        assert archive is None
        data = (root/(stem+'.npz')).read_bytes()
    else:
        # A only. Reconstruct the in-memory replay from pinned, unquantized layers.
        p = OLD/'native/layers'/(stem+'.npz')
        assert archive is not None and sha(p)==archive[stem]['layers']
        with np.load(p,allow_pickle=False) as z:
            t = 1-z['alpha']
            env = z['env']
            x = z['rgb'] + t[:,:,None]*env
        data = cap.encoded(x,t*(env!=.5).any(2))
    assert hashlib.sha256(data).hexdigest()==item['sha']
    return cap.decoded(data)


def apply(row,x,t,grid,r):
    y,u = np.indices(t.shape)
    k,w = cap.design(row,u.ravel(),y.ravel())
    diff = np.einsum('nh,nhd->nd',w,grid[k]).reshape(x.shape)
    return (x+t[:,:,None]*diff-.5)@r[:3]+r[3]+.5


def paired(rows,key):
    mat = np.asarray([r[key] for r in rows])
    assert mat.shape==(len(rows),3) and np.isfinite(mat).all()
    delta = mat[:,2]-mat[:,1]
    ids = np.asarray([r['raw']//10 for r in rows])
    rng = np.random.default_rng(65021)
    draw = rng.integers(20,size=(5000,20))
    a = np.bincount(ids,weights=delta,minlength=20)[draw].sum(1)
    b = np.bincount(ids,minlength=20)[draw].sum(1)
    return dict(n=len(rows),mean=mat.mean(0).tolist(),delta=float(delta.mean()),
                ci95=np.percentile(a[b>0]/b[b>0],[2.5,97.5]).tolist(),
                lower=int((delta<0).sum()),higher=int((delta>0).sum()))


B_PIN = '876ef09569e401dc2d8865d1250cd8269ba2bc7baf58dbe4bcf2b852c31b6390'
B_MANIFEST = '744b87d2f28742d23919275f47930a7bca9dec293fccab86e9a46a014a442202'


def baseline_for(root,digest):
    # mass.baseline('B') writes new captures beside the experiment, leaving the
    # original immutable export with the median-depth run.
    if digest==B_PIN:
        baseline = OLD/'road/job/holdout'
        assert sha(baseline/'manifest.json')==B_MANIFEST
        return baseline
    return root.parent/'job/holdout'


def run(root,replay):
    root = Path(root).resolve()
    # No held-out labels or metrics are loaded until after the fit is frozen.
    result,grid,heads = fit.calibrate(root)
    manifest = read(root/'capture.json')
    assert tuple(manifest['held'])==HELD and not set(HELD).intersection(TRAIN)
    archive = None
    if replay:
        assert result['checkpoint']==PIN and not manifest['save_held']
        f = OLD/'native/complete.json'
        assert sha(f)=='cbabf9a035382c8322512c2ee919b24349b150b98e735c9cdcb6ef86da14d9c2'
        archive = {r['name']:r for r in read(f)['views']}
        baseline = A
    else:
        assert manifest['save_held']
        baseline = baseline_for(root,result['checkpoint'])
    sm = seam_module()
    source,meta = sm.holdout(baseline,replay)
    assert meta['checkpoint']==manifest['checkpoint']==result['checkpoint']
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
            x,t = physical_layers(root,stem,item,archive)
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
    out = dict(checkpoint=manifest['checkpoint'],replay_A=replay,hashes=paths,
        methods=['real','raw','calibrated'],psnr_order=['raw','calibrated'],delta='calibrated minus raw',
        psnr=visual,mean_before_clipping_out_of_gamut=float(np.mean(out_of_range)),
        seam=strips,sky={k:paired(sky,k) for k in ('mae','residual','signed')},
        frames=[dict(raw=r['raw'],abs_effect=r['abs_effect'],signed_effect=r['signed_effect']) for r in grouped['R_to_F_sky']])
    if replay:
        previous = read(PREV/'records/restrict_eval.json')
        f = PREV/'records/restrict.json'
        assert sha(f)=='edb0a491a0be0e8a103174db1d408f6cb51c809f4c023be18514e5ce96676c7e'
        ref = read(f)
        assert ref['sensors']['supported']==result['sensors']['supported']
        path = OLD/'angular/supported.npz'
        assert sha(path)==ref['models']['supported']
        with np.load(path) as z:
            assert np.array_equal(grid,z['grid'])
        old = read(OLD/'angular/manifest_restrict.json')
        actual = {(r['raw'],r['camera']):r['sha'] for r in rows}
        expected = {(r['raw'],r['camera']):r['sha'] for r in old['views'] if r['model']=='supported'}
        assert set(actual)==set(expected)
        out['same_png_sha'] = sum(int(actual[k]==expected[k]) for k in actual)
        for tag in strips:
            for label in ('abs_effect','signed_effect'):
                np.testing.assert_allclose(strips[tag][label]['mean'][-1],previous['seam'][tag][label]['mean'][-1],atol=1e-9,rtol=0)
        np.testing.assert_allclose(visual['all']['mean'][-1],previous['quality']['all']['psnr']['mean'][-1],atol=1e-9,rtol=0)
        print('A replay',out['same_png_sha'],flush=True)
    save(root/'predictions.json',dict(hashes=paths,rows=rows))
    out['predictions_sha'] = sha(root/'predictions.json')
    save(root/'metrics.json',out)
    print('calibrated',root,'PSNR',visual['all']['mean'],'right sky',strips['R_to_F_sky']['abs_effect']['mean'],'front sky',strips['F_to_R_sky']['abs_effect']['mean'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--replay-A',dest='replay',action='store_true')
    args = parser.parse_args()
    run(args.root,args.replay)

