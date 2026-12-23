"""Exactly one training RGB change per copy of scene 065 S1."""
from isolate import *
import grid as g
import numpy as np, cv2
import optics_check as op
from capture import optical
cv2.setNumThreads(1)

def edit(r,path,before,after):
    target=r/path
    s=target.read_text()
    assert s.count(before)==1
    target.write_text(s.replace(before,after))

def rows(name):
    digest=hashlib.sha256()
    scale=np.linalg.norm(np.loadtxt(B/'inputs/transform_matrix.txt')[:3,0])
    for raw,f in op.records(*op.SOURCES['065']):
        if raw%5==4:continue
        k,V=op.archived(raw,f,digest)
        c=next(c for c in f.context.camera_calibrations if c.name==1)
        im=next(i for i in f.images if i.name==1)
        cal=op.calibration(c,im,480,320)
        assert cal['direction']==4
        with np.load(B/f'cache/camera_{raw:03d}.npz') as z:
            assert np.max(abs(k-z['k']))<.00005 and z['raw']==raw
            depth=z['depth'][0].astype('d')/scale
        R,t=g.column_transforms(name,cal,V)
        xy,valid=g.build(k,depth,R,t)
        if raw==0:
            ident,_=g.build(k,depth,*g.column_transforms('readout',cal,V,0.))
            assert np.array_equal(ident,g.sensor)
        yield raw,f,k,V,cal,xy,valid

def apply(name,r):
    assert name in ('readout','pose')
    folder=r/'front_grid'
    folder.mkdir(exist_ok=True)
    counts=[]; offsets=[]; spans=[]; zfiles={}
    for raw,f,k,V,cal,xy,ok in rows(name):
        m=np.linalg.norm(xy-g.sensor,axis=2)
        counts.append(ok.mean())
        offsets.append(m.astype('f'))
        spans.append(cal['duration']*1000)
        path=folder/f'{raw:03}.npy'
        a=np.dstack([2*(xy+.5)/[480,320]-1.,ok&(m>1.e-6)]).astype('f')
        assert np.isfinite(a).all()
        np.save(path,a)
        zfiles[path.name]=sha(path)
    assert len(counts)==160 and min(counts)>.95 and max(np.max(x) for x in offsets)>1
    (r/'base_code'/'grid_seal.py').write_text('GRIDS='+repr(zfiles)+'\n')
    edit(r,'code/rendering.py','class FullRenderer:', '''def front_rgb_sensor(cam,package):
    if not hasattr(cam,'legacy_grid'):
        from grid_seal import GRIDS
        import hashlib,io
        key=f'{cam.raw:03}.npy'
        buf=(ROOT/'front_grid'/key).read_bytes()
        assert cam.raw%5!=4 and hashlib.sha256(buf).hexdigest()==GRIDS[key]
        z=np.load(io.BytesIO(buf),allow_pickle=False)
        a=package['render'].new_tensor(z)
        cam.legacy_grid=(a[None,:,:,:2].contiguous(),a[None,:,:,2].bool())
    grid,keep=cam.legacy_grid
    for field in ('render','render_s','render_d'):
        if field in package:
            x=package[field]
            y=torch.nn.functional.grid_sample(x[None],grid,mode='bilinear',align_corners=False)[0]
            package[field]=torch.where(keep,y,x)
    return package

class FullRenderer:''')
    edit(r,'code/rendering.py','''        return out
    def independent''','''        if training and historical_front(cam):
            out=front_rgb_sensor(cam,out)
        return out
    def independent''')
    result=dict(name=name,train_front=len(counts),direction='right to left',valid=float(np.mean(counts)),duration_ms=float(np.mean(spans)),
        offset_p50_p95_max=np.percentile(offsets,[50,95,100]).tolist(),scale='480x320',
        pose='legacy' if name=='readout' else 'image timestamp',readout='relative to mid-scan' if name=='readout' else 'disabled',
        hash=sha(r/'base_code/grid_seal.py'),identity_exact=True,changed=['render','render_s','render_d'])
    save(r.parent/'intervention.json',result)
    print(result)

