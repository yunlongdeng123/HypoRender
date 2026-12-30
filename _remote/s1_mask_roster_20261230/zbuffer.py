"""Scene 065 physical-grid box depth candidates. Never writes training inputs.
hyporender-cpu/bin/python -IB zbuffer.py --write
hyporender-cpu/bin/python -IB zbuffer.py --verify
Files in /root/autodl-tmp/_wsjob/s1_mask_roster_20261230/zbuffer/
are named 079_CAM_FRONT.npz etc. legacy, z25, z0 use 0=static, 255=ignore,
vehicle IDs=alias+1. _raw arrays precede validity, semantic and ambiguity filtering.
"""
import io,json,os,sys,argparse,hashlib,shutil,time
from pathlib import Path
if not __debug__:raise RuntimeError("Assertions required")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.dont_write_bytecode=True
assert hashlib.sha256((HERE/"clusters.py").read_bytes()).hexdigest()=="8e777e9b85c03adaefd7473c025aa1c23dce8bf0d6442b7908350170a2cc342f"
import clusters as c
from clusters import np,cv2
OUT=c.J/"zbuffer"
SHAPE=(320,480)
EPS=.10
NEAR=.20
xx=np.arange(480,dtype=np.float64)[None,:]
yy=np.arange(320,dtype=np.float64)[:,None]
KEYS=("legacy","z25","z0","legacy_raw","z25_raw","z0_raw","amb25","amb0")
def filename(i,name):
    assert 0<=i<199 and name in c.CAMS
    return OUT/f"{i:03d}_{name}.npz"
def digest_bytes(b):return hashlib.sha256(b).hexdigest()
def put(p,b):
    assert p.parent==OUT and p.resolve()==p and not p.is_symlink()
    h=digest_bytes(b)
    if p.exists():assert c.digest(p)==h,("preserve existing file",p)
    else:
        tmp=p.with_name(f".{p.name}.{os.getpid()}.tmp")
        with tmp.open("xb") as f:f.write(b)
        assert c.digest(tmp)==h
        os.link(tmp,p)
        tmp.unlink()
    return h
def ray_box(Kinv,rect,R,center,half):
    # depth t is the optical-axis Z in metres. Pixel centres are integer (u,v).
    # Vectors transform from camera to box coordinates with R-transpose.
    x0,y0,x1,y1=rect
    A=R.T@Kinv
    origin=-R.T@center
    left=np.full((y1-y0,x1-x0),NEAR)
    right=np.full_like(left,np.inf)
    for j in range(3):
        d=A[j,0]*xx[:,x0:x1]+A[j,1]*yy[y0:y1,:]+A[j,2]
        par=np.abs(d)<1.e-12
        if par.any():
            d=np.where(par,1.,d)
        t=(-half[j]-origin[j])/d
        u=(half[j]-origin[j])/d
        lo=np.minimum(t,u)
        hi=np.maximum(t,u)
        if par.any():
            lo[par]=-np.inf
            hi[par]=np.inf if abs(origin[j])<=half[j] else -np.inf
        np.maximum(left,lo,out=left)
        np.minimum(right,hi,out=right)
    left[right<left]=np.inf
    return left
def assign(detections,K,pad):
    Kinv=np.linalg.inv(K)
    first=np.full(SHAPE,np.inf)
    second=first.copy()
    out=np.zeros(SHAPE,'B')
    for alias,poly,bounds,R,center,half in detections:
        x0,y0,x1,y1=bounds
        # Both candidates are contained by the padded box projection.
        # Search a 1 px margin to include pixels at integer hull truncation.
        roi=max(0,x0-1),max(0,y0-1),min(480,x1+1),min(320,y1+1)
        x0,y0,x1,y1=roi
        sl=np.s_[y0:y1,x0:x1]
        z=ray_box(Kinv,roi,R,center,half+pad)
        a=first[sl];b=second[sl]
        win=z<a
        b[:]=np.minimum(b,np.maximum(a,z))
        a[win]=z[win]
        out[sl][win]=alias+1
    amb=np.isfinite(second)&(second<=first+EPS)
    assert np.array_equal(out>0,np.isfinite(first)) and (second>=first).all()
    return out,amb,first
def effective(old,raw,amb,sem,valid):
    # Unknown foreground, conflicting semantics and removed legacy support
    # remain ignored. Only trusted historical static pixels can stay static.
    result=c.gate(raw,sem,valid)
    result[amb|((result==0)&(old!=0))]=255
    return result
def validate(d,legacy,sem,valid):
    assert set(d)==set(KEYS)
    for name,a in d.items():
        assert a.shape==SHAPE and a.dtype==(np.bool_ if name.startswith("amb") else np.uint8)
    assert np.array_equal(d["legacy_raw"],legacy)
    expected=c.gate(legacy,sem,valid)
    assert np.array_equal(d["legacy"],expected)
    for key,amb in (("z25","amb25"),("z0","amb0")):
        m=d[key]
        raw=d[key+"_raw"]
        assert np.array_equal(m,effective(legacy,raw,d[amb],sem,valid))
        assert not ((m==0)&(expected!=0)).any()
        assert np.isin(m,[0,*c.LIVE,255]).all()
        accepted=(m!=0)&(m!=255)
        assert np.all((sem[accepted]>=13)&(sem[accepted]<=18)&valid[accepted]&~d[amb][accepted])
    assert not ((d["z0_raw"]>0)&(d["z25_raw"]==0)).any()
def calculate(i,camera):
    old,sem,valid,det,K=c.boxes(i,camera)
    oa,aa,da=assign(det,K,.25)
    ob,ab,db=assign(det,K,0.)
    assert (da<=db+1e-8).all()
    a=effective(old,oa,aa,sem,valid)
    b=effective(old,ob,ab,sem,valid)
    d=dict(legacy=c.gate(old,sem,valid),z25=a,z0=b,legacy_raw=old,z25_raw=oa,z0_raw=ob,amb25=aa,amb0=ab)
    validate(d,old,sem,valid)
    return d
def unit():
    I=np.eye(3)
    K=np.array([[100.,0.,240.],[0.,100.,160.],[0.,0.,1.]])
    def box(k,z):
        return (k,None,(215,135,266,186),I,np.array([0.,0.,z]),np.ones(3))
    pair=[box(9,8.),box(20,17.)]
    a,m,d=assign(pair,K,0.)
    b,t,e=assign(pair[::-1],K,0.)
    assert np.array_equal(a,b) and np.array_equal(m,t) and np.array_equal(d,e)
    assert a[160,240]==10 and d[160,240]==7 and not m[160,240]
    a,m,d=assign([box(9,8.),box(20,8.05)],K,.25)
    assert m[160,240] and d[160,240]==6.75
    y=effective(a,a,m,np.full(SHAPE,13),np.ones(SHAPE,bool))
    assert y[160,240]==255
    assert not np.isfinite(ray_box(np.linalg.inv(K),(220,150,222,152),I,np.array([0.,0.,-8.]),np.ones(3))).any()
def counters(z):
    old=z['legacy']
    r={}
    for key in ("legacy","z25","z0"):
        v=z[key]
        r[key]=dict(static=int((v==0).sum()),ignore=int((v==255).sum()),vehicle=int(((v!=0)&(v!=255)).sum()),
                    changed=int((v!=old).sum()),switched=int(((old>0)&(old<255)&(v>0)&(v<255)&(v!=old)).sum()))
    return r
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true")
    g.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    c.verify();unit()
    assert c.HERE==HERE and OUT.resolve()==OUT and os.environ["CUDA_VISIBLE_DEVICES"]==""
    receipt=OUT/"manifest.json"
    if args.write:OUT.mkdir(exist_ok=True)
    else:assert receipt.is_file()
    maps={};source=c.digest(Path(__file__));start=time.monotonic()
    entry={cam:{key:c.Counter() for key in ("legacy","z25","z0")} for cam in c.CAMS}
    for i in range(199):
        for camera in c.CAMS:
            p=filename(i,camera)
            assert p.resolve()==p and not p.is_symlink()
            expected=calculate(i,camera)
            if args.write:
                b=io.BytesIO()
                np.savez_compressed(b,**expected)
                pin=put(p,b.getvalue())
            else:pin=c.digest(p)
            with np.load(p,allow_pickle=False) as z:
                assert set(z.files)==set(KEYS)
                for k in KEYS:assert np.array_equal(z[k],expected[k]),(p,k)
            maps[p.name]=pin
            for k,v in counters(expected).items():entry[camera][k].update(v)
        if i%25==24 or i==198:
            free=shutil.disk_usage(c.J).free
            assert free>11_000_000_000
            print("CHECKED",len(maps),round(time.monotonic()-start,1),free,flush=True)
    assert set(maps)=={p.name for p in OUT.glob("*.npz")} and len(maps)==597
    assert c.digest(Path(__file__))==source
    data=dict(status="PASS",views=597,grid=[480,320],scene="065",camera_names=c.CAMS,source=source,
             clusters=c.digest(HERE/"clusters.py"),view_sha256=c.digest(c.OLD),inputs={str(k):v for k,v in c.PINS.items()},
             codes=dict(static=0,ignore=255,trained=c.LIVE,mode="id = alias index + 1"),
             rules=dict(legacy="Exact 25 cm padded projected hulls in original order. Checked against 597 source rasters.",
                 z25="Nearest positive optical Z from ray intersection with 25 cm padded 3D OBB.",
                 z0="Nearest positive optical Z from ray intersection with unpadded 3D OBB.",
                 near_m=NEAR,ambiguity_m=EPS,pixels="integer optical centers matching floor(uv+0.5)",
                 gate="Valid trained vehicle label and semantic 13..18. Static requires legacy and candidate 0 and semantic 0..10. Ambiguity, unsupported labels and unconfirmed pixels are 255.",
                 fields="_raw precedes gates, includes 255 for unregistered boxes. amb25, amb0 mark nearest two entry depths within ambiguity threshold.",
                 scope="One physical rectified grid per camera. Front differs from the historical native training grid. Box depth is not the measured surface or a silhouette."),
             files=maps,counts=entry,training_updates=0,cuda=False)
    b=(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if args.write:put(receipt,b)
    assert receipt.read_bytes()==b
    print("PASS",c.digest(receipt),sum(p.stat().st_size for p in OUT.iterdir()),flush=True)
if __name__=="__main__":main()

