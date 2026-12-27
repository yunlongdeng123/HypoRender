"""960 x 640 physical holdout export and reference-fixed RGB/edge evaluation.

In the GPU phase, render.py calls capture(b, 'smoke' or 'H15', checkpoint).
The matched D control uses 'render D15' from this script.  After that, run
'score smoke' or 'score 15' with CUDA disabled. Neither path updates a model.
"""
import argparse, copy, io, os
from types import SimpleNamespace
import numpy as np
import cv2
from fixed import (A, BASE, CAMS, CONTROL, G, R, REFERENCE, SCALE, Path,
                   hashlib, loaders, mem, mod, read, save, sha, sys, time, verify)

cv2.setNumThreads(1)
ROOT = G/'hires'
SAMPLE = (49, 119, 194)
STEPS = dict(smoke=10111, D15=15000, H15=15000)
CAP = BASE/'appearance/capture.py'
assert __debug__ and sha(CAP)=='c2aedd66a32fe0f3bb53f8169041dcbc376b1a6926585fb1a654f058b3b92169'
cap = mod('_native_encoded', CAP)
assert tuple(cap.CAMS)==tuple(CAMS)
HEIGHT, WIDTH = 640, 960


def decoded(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        mask = np.unpackbits(f['mask']).reshape(HEIGHT, WIDTH)>0
        t = np.zeros(mask.shape, dtype='f')
        t[mask] = f['values']
        x = f['rgb']
    assert x.shape==(HEIGHT, WIDTH, 3) and x.dtype==np.float32
    assert np.isfinite(x).all() and np.isfinite(t).all()
    return x, t


def to8(x):
    return np.rint(255*x.clip(0,1)).astype(np.uint8)


def hi_camera(cam, grid, row):
    # K and sensor dimensions scale together, so normalized projection and
    # tan(FOV/2) stay fixed. Camera rays sample the new pixel centres.
    assert (cam.image_width, cam.image_height)==(480,320) and not cam.legacy_front
    assert (cam.raw,cam.camera_name)==(row['raw'],row['camera'])
    K = np.asarray(row['K'])
    np.testing.assert_allclose([cam.fx,cam.fy,cam.cx,cam.cy,cam.timestamp],
        [K[0,0],K[1,1],K[0,2],K[1,2],row['model_timestamp']], rtol=0, atol=1e-7)
    c = copy.copy(cam)
    c.resolution = (WIDTH,HEIGHT)
    c.image_width, c.image_height = c.resolution
    c.fx, c.fy, c.cx, c.cy = 2*cam.fx, 2*cam.fy, 2*cam.cx, 2*cam.cy
    c.grid = grid
    assert grid.shape==(HEIGHT,WIDTH,2)
    assert cam.image_width==480 and c.full_proj_transform is cam.full_proj_transform
    return c


def validate(root, label, digest, rehash=False):
    item = read(root/'manifest.json')
    held = SAMPLE if label=='smoke' else cap.HELD
    assert item['held']==list(held) and item['label']==label and item['step']==STEPS[label]
    assert item['source']==sha(__file__) and item['capture']==sha(CAP)
    assert item['checkpoint']==digest and item['views_sha']==cap.VIEWS_SHA
    assert item['resolution']==[WIDTH,HEIGHT]
    expected = [f'{i:03}_{c}.npz' for i in held for c in CAMS]
    assert list(item['files'])==expected
    if rehash:
        for name,q in item['files'].items():
            assert sha(root/name)==q['sha'] and sha(root/'pred'/(name[:-4]+'.png'))==q['prediction']
    return item


def capture(b, label, p):
    import torch
    from pair_render import settings
    assert not torch.is_grad_enabled() and not b.args.neg_fov and b.handoff is None
    assert b.shadow_enabled and b.bank.enabled_residual and b.step==STEPS[label]
    digest = verify(p, b.step)['sha256']
    if label=='D15':
        assert digest==REFERENCE
    root = ROOT/label
    if (root/'manifest.json').is_file():
        return validate(root,label,digest,True)
    assert mem() > (300_000_000 if label=='smoke' else 1_500_000_000)
    tic = time.monotonic()
    root.mkdir(parents=True,exist_ok=True)
    (root/'pred').mkdir(exist_ok=True)
    held = SAMPLE if label=='smoke' else cap.HELD
    v = cap.views()
    grid = torch.stack(torch.meshgrid(torch.arange(HEIGHT, dtype=torch.float32, device='cuda'),
                                      torch.arange(WIDTH, dtype=torch.float32, device='cuda'),
                                      indexing='ij')[::-1], dim=-1)
    files = {}
    replay = []
    for i in held:
        for c in CAMS:
            low = b.scene.get_physical(i,c)
            stem = f'{i:03}_{c}'
            if label=='D15' and i in SAMPLE:
                x = to8(b.render(low,aux=False)['render'].permute(1,2,0).cpu().numpy())
                ref = cv2.imread(str(SCALE/'15k/job/holdout/pred'/(stem+'.png')),1)[:,:,::-1]
                err = cv2.absdiff(x,ref)
                replay.append(dict(stem=stem, peak=int(err.max()),mae=float(err.mean())))
                assert err.max()<=1 and err.mean()<1e-4,replay[-1]
            cam = hi_camera(low,grid,v[i,c])
            opts = settings(cam,b.args,b.static.active_sh_degree)
            assert (opts.image_height,opts.image_width)==(HEIGHT,WIDTH)
            assert np.array_equal(np.float32([opts.tanfovx,opts.tanfovy]),
                                  np.float32([WIDTH/2/cam.fx,HEIGHT/2/cam.fy]))
            package = b.render(cam, aux=False)
            x = np.ascontiguousarray(package['render'].permute(1,2,0).cpu().numpy())
            t = ((1-package['alpha'][0])*(package['env_rgb']!=.5).any(0)).cpu().numpy()
            del package
            assert x.shape==(HEIGHT,WIDTH,3) and t.shape==(HEIGHT,WIDTH)
            assert t.dtype==x.dtype==np.float32 and np.isfinite(x).all()
            assert t.min()>=-1.e-4 and t.max()<=1.0001
            data = cap.encoded(x,t)
            if i==held[0]:
                y,tr = decoded(data)
                assert np.array_equal(x,y) and np.array_equal(t,tr)
            path = root/(stem+'.npz')
            png = root/'pred'/(stem+'.png')
            if path.exists():
                assert sha(path)==hashlib.sha256(data).hexdigest()
            else:
                with path.open('xb') as out:
                    out.write(data)
            pixels = to8(x)
            if png.exists():
                assert np.array_equal(cv2.imread(str(png),1)[:,:,::-1],pixels)
            else:
                assert cv2.imwrite(str(png),pixels[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
            files[path.name] = dict(sha=hashlib.sha256(data).hexdigest(), stored=True,
                bytes=len(data), prediction=sha(png), png_bytes=png.stat().st_size)
            if i in (69,79,84,94,119,134,154,174,194) and c in ('CAM_FRONT','CAM_FRONT_RIGHT'):
                from native_depth import grab
                grab(b,cam,root,stem)
        if len(files)%30==0:
            print('native export',label,len(files),flush=True)
    result = dict(label=label, checkpoint=digest, step=b.step, files=files, held=list(held),
        resolution=[WIDTH,HEIGHT], views_sha=cap.VIEWS_SHA, elapsed=time.monotonic()-tic,
        replay_480=replay, source=sha(__file__), capture=sha(CAP),
        bytes=sum(f['bytes']+f['png_bytes'] for f in files.values()))
    save(root/'manifest.json',result)
    print('native export',label,len(files),result['bytes'],result['elapsed'],flush=True)
    return validate(root,label,digest)


def render_reference(p):
    assert verify(p,15000)['sha256']==REFERENCE==read(SCALE/'15k/job/complete.json')['sha256']
    out = ROOT/'D15'
    if (out/'manifest.json').is_file():
        return validate(out,'D15',REFERENCE,True)
    out.mkdir(exist_ok=True,parents=True)
    loaders(out)
    sys.path.insert(0,str(R/'code'))
    import train, torch
    from phase_barrier import phase
    assert train.ROOT==R
    torch.set_num_threads(2)
    cli = SimpleNamespace(method='SH', phase='formal', until=15000, resume=str(p), shared=False,
        evaluate_only=True, shadow_objective='domain', shadow_geometry='R', checkpoint_only=True, full_interface=False)
    scene,b,_,counts,_,step,_ = train.setup(cli,out,write_restore_probe=False)
    assert step==15000 and not counts['smoke'] and b.shadow_variant=='domain'
    with torch.no_grad(),phase(True,'native_d15_reference'):
        capture(b,'D15',p)
    assert read(out/'transform.json')['float32_equal']



def derivative(y):
    return (cv2.Sobel(y,-1,1,0,ksize=3,scale=.125), cv2.Sobel(y,-1,0,1,ksize=3,scale=.125))


def ssim(y,q):
    def blur(z):
        return cv2.GaussianBlur(z,(11,11),1.5)
    a,b = blur(y),blur(q)
    c1,c2 = (255*.01)**2,(255*.03)**2
    var1,var2 = np.maximum(blur(y*y)-a*a,0),np.maximum(blur(q*q)-b*b,0)
    cov = blur(y*q)-a*b
    return ((2*a*b+c1)*(2*cov+c2))/((a*a+b*b+c1)*(var1+var2+c2))


def items(row,valid):
    # Physical 480 projected boxes intersected with vehicle semantics, fixed
    # before looking at either prediction. Exclude clipped boxes.
    for key in ('instance','semantic','valid'):
        assert sha(row[key])==row['input_sha256'][key]
    labels = cv2.imread(row['instance'],-1)
    sem = np.load(row['semantic'],allow_pickle=False)
    valid0 = cv2.imread(row['valid'],0)>0
    assert labels.shape==sem.shape==valid0.shape==(320,480)
    assert np.array_equal(valid[::2,::2],valid0)
    pieces = {}
    bodies = (sem>=13)&(sem<=18)&valid0
    for actor in set(map(int,np.unique(labels)))-{0,255}:
        box = labels==actor
        yy,xx = np.where(box)
        if xx.min()<3 or xx.max()>=477 or yy.min()<3 or yy.max()>=317:
            continue
        if max(np.ptp(xx),np.ptp(yy))>=32:
            continue
        mask = box & bodies
        if 16<=mask.sum()<=256:
            pieces[actor] = np.where(mask.repeat(2,0).repeat(2,1)&valid)
    # All visible semantic vehicle borders for a separate high-detail metric.
    band = cv2.morphologyEx(bodies.astype('B'),cv2.MORPH_GRADIENT,np.ones((3,3),'B'))
    return pieces,band.repeat(2,0).repeat(2,1)>0


def measure(row, gt, valid, preds):
    """One view. Inputs are HWC RGB uint8 arrays and one HxW bool validity mask."""
    assert gt.shape==(HEIGHT,WIDTH,3) and gt.dtype==np.uint8
    assert valid.shape==gt.shape[:2] and valid.dtype==bool
    assert all(p.shape==gt.shape and p.dtype==gt.dtype for p in preds)
    support = cv2.erode(valid.astype('B'),np.ones((11,11),'B'),
                        borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    assert support.sum()>.90*gt.size/3
    pieces,body = items(row,valid)
    body &= support
    def luma(x):
        return cv2.cvtColor(x.astype('f'),cv2.COLOR_RGB2GRAY)
    def high(y):
        return y-cv2.GaussianBlur(y,(5,5),1)
    def avg(a,m):
        return float(a[m].mean(dtype='d'))
    y = luma(gt)
    u,v = derivative(y)
    mag = np.hypot(u,v)
    fine = high(y)
    edge = support & (mag>=np.quantile(mag[support],.90))
    base = dict(raw=row['raw'],camera=row['camera'])
    # Individual object-view data keep the source numeric ID for traceability.
    modelled = set(read(R/'config_C.json')['dynamic_actor_ids'])
    objects = {a:dict(**base,label_id=a,modelled=a in modelled,pixels=len(ind[0]),
                      mae=[],grad_err=[]) for a,ind in pieces.items()}
    unit = dict(**base,pixels=int(valid.sum()),support=int(support.sum()),edge_px=int(edge.sum()),
                border_px=int(body.sum()),reference_edge=avg(mag,edge),reference_hf=avg(abs(fine),support))
    for p in preds:
        q = luma(p)
        dx,dy = derivative(q)
        error = np.hypot(dx-u,dy-v)
        intensity = np.hypot(dx,dy)
        detail = high(q)
        dif = p.astype('f')-gt
        mae = np.abs(dif).mean(axis=2)
        mse = avg(dif*dif,valid)
        assert 0<mse<=255**2
        metrics = dict(psnr=float(10*np.log10(255**2/mse)),mae=avg(mae,valid),
            ssim_y=avg(ssim(y,q),support),grad_err=avg(error,support),edge_err=avg(error,edge),
            edge_ratio=avg(intensity,edge)/unit['reference_edge'],hf_err=avg(abs(detail-fine),support),
            hf_ratio=avg(abs(detail),support)/unit['reference_hf'])
        if body.sum()>=100:
            metrics.update(border_err=avg(error,body),border_mae=avg(mae,body))
        for k,x in metrics.items():
            assert np.isfinite(x)
            unit.setdefault(k,[]).append(x)
        for a,ind in pieces.items():
            objects[a]['mae'].append(avg(mae,ind))
            objects[a]['grad_err'].append(avg(error,ind))
    return unit,list(objects.values())


def paired(rows,key):
    values = [x for x in rows if key in x]
    if not values:
        return None
    m = np.asarray([x[key] for x in values],dtype='d')
    assert m.ndim==2 and np.isfinite(m).all()
    out = dict(n=len(m),mean=m.mean(0).tolist())
    if m.shape[1]==2:
        d = m[:,1]-m[:,0]
        blocks = [x['raw']//10 for x in values]
        draw = np.random.default_rng(65021).integers(20,size=(5000,20))
        num = np.bincount(blocks,weights=d,minlength=20)[draw].sum(1)
        den = np.bincount(blocks,minlength=20)[draw].sum(1)
        out.update(delta=float(d.mean()),lower=int((d<0).sum()),higher=int((d>0).sum()),
                   blocks=len(set(blocks)),ci95=np.percentile(num[den>0]/den[den>0],[2.5,97.5]).tolist())
    return out


def summarize(views,objects):
    metrics = ('psnr','mae','ssim_y','grad_err','edge_err','edge_ratio','hf_err','hf_ratio',
               'border_err','border_mae')
    result = {}
    for name in ('all',*CAMS):
        rows = [r for r in views if name=='all' or r['camera']==name]
        small = [r for r in objects if name=='all' or r['camera']==name]
        summary = {k:paired(rows,k) for k in metrics}
        for label,items_ in [('small',small),('small_modelled',[r for r in small if r['modelled']])]:
            summary[label] = dict(n=len(items_),times=len(set(x['raw'] for x in items_)),
                labels=len(set(x['label_id'] for x in items_)),mae=paired(items_,'mae'),grad_err=paired(items_,'grad_err'))
        result[name] = summary
    return result


def gt_for(row):
    from native_rgb import get_physical_rgb, get_physical_valid
    i,c = row['raw'],row['camera']
    assert i in cap.HELD and c in CAMS
    gt = to8(get_physical_rgb(i,c).permute(1,2,0).numpy())
    valid = get_physical_valid(c).numpy()
    assert sha(row['image'])==row['sha256'] and np.array_equal(gt[::2,::2],cv2.imread(row['image'],1)[:,:,::-1])
    return gt,valid


def score(mode):
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_available(), 'Set CUDA_VISIBLE_DEVICES empty for CPU-only scoring'
    labels = ['smoke'] if mode=='smoke' else ['D15','H15']
    held = SAMPLE if mode=='smoke' else cap.HELD
    rows = cap.views()
    manifests = {}
    for k in labels:
        path = ROOT/k
        digest = read(path/'manifest.json')['checkpoint']
        if k=='D15':
            assert digest==REFERENCE
        elif k=='H15':
            assert digest==read(G/'15k/job/complete.json')['sha256']
        manifests[k] = validate(path,k,digest)
    identities = {k:sha(ROOT/k/'manifest.json') for k in labels}
    units,objects = [],[]
    for i in held:
        for c in CAMS:
            row = rows[i,c]
            gt,valid = gt_for(row)
            stem = f'{i:03}_{c}'
            predictions = []
            for k in labels:
                root = ROOT/k
                item = manifests[k]['files'][stem+'.npz']
                f = root/'pred'/(stem+'.png')
                layers = (root/(stem+'.npz')).read_bytes()
                assert sha(f)==item['prediction'] and hashlib.sha256(layers).hexdigest()==item['sha']
                x,t = decoded(layers)
                pic = cv2.imread(str(f),1)[:,:,::-1]
                assert np.array_equal(to8(x),pic)
                predictions.append(pic)
            view,small = measure(row,gt,valid,predictions)
            units.append(view)
            objects.extend(small)
    assert len(units)==len(held)*3
    assert len(objects)==(3 if mode=='smoke' else 44),len(objects)
    summary = summarize(units,objects)
    meta = dict(source=sha(__file__),target=sha(A/'records/rgb_check.json'),mode=mode,labels=labels,
        checkpoints={k:x['checkpoint'] for k,x in manifests.items()},manifest=identities,
        resolution=[WIDTH,HEIGHT],summary=summary,views=units,objects=objects,
        contract=dict(rgb='Physical, rectified RGB, uncalibrated 8-bit predictions and references. PSNR and MAE on all valid pixels.',
            luma='BT.601 Y, 0 to 255. SSIM 11x11 Gaussian sigma 1.5. Exclude all windows intersecting invalid pixels.',
            derivatives='Sobel xy / 8. Vector L2 error. Edge pixels selected by the upper 10 percent of reference gradient magnitudes.',
            high_frequency='Y minus 5x5 Gaussian sigma 1. Report mean absolute residual and ratio of predicted to real mean absolute detail.',
            border='Vehicle semantic classes 13 to 18. 3x3 morphological gradient at 480, nearest doubled. At least 100 valid pixels per view.',
            small='480 label region <=32px span on either axis, 3px inset from boundaries, intersect vehicle semantics and validity, 16 to 256 pixels. Doubled to 960. Not a physical size estimate.',
            reduction='Equal per view, small regions equal per label-view. Paired H minus D. 5000 ten-raw-frame block bootstrap draws, seed 65021.'))
    destination = A/'records'/f'native_{mode}.json'
    save(destination,meta)
    print('scored',destination,labels,len(units),len(objects),summary['all'],flush=True)
    return meta


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ops = ap.add_subparsers(dest='op',required=True)
    gpu = ops.add_parser('render')
    gpu.add_argument('label',choices=['D15'])
    gpu.add_argument('checkpoint',type=Path,default=CONTROL,nargs='?')
    cpu = ops.add_parser('score')
    cpu.add_argument('mode',choices=['15','smoke'])
    args = ap.parse_args()
    if args.op=='render':
        render_reference(args.checkpoint)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        score(args.mode)

