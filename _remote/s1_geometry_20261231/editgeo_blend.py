"""Optional CPU composition from model-native layers and the predicted rigid body.
Run separately, before requesting the sensor-based scorer. No evaluation masks,
sensor returns, camera RGB or ground-truth annotations are consumed here.
"""
import argparse,sys,os,json,hashlib,shutil
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
SRC=Path(__file__).resolve()
ROOT=Path('/root/autodl-tmp/_wsjob')/SRC.parent.name/'editgeo'
BLEND=ROOT/'blend'
OPS=('left','right')
TAGS=('S10','G10')
def digest(data):return hashlib.sha256(data).hexdigest()
def read(p):return json.loads(p.read_bytes())

def slab(box,shape):
    """Metric depths from a ray to the inflated oriented box, centre pose."""
    A=np.asarray(box['axes'],float)
    p=np.asarray(box['center_m'],float)
    h=np.asarray(box['half_m'],float)
    K=np.asarray(box['K'],float)
    assert A.shape==K.shape==(3,3) and p.shape==h.shape==(3,) and np.all(h>0.)
    # Allow 15 cm plus one centre-grid pixel for uncertain body extent,
    # exposure offsets and sampling. Do not cut at nominal annotation edges.
    h=h+.15+max(0.,p[2])/min(K[0,0],K[1,1])
    ori=-p@A
    matrix=np.linalg.inv(K).T@A
    y,x=np.ogrid[:shape[0],:shape[1]]
    low=np.zeros(shape,float);high=np.full(shape,np.inf)
    for j in range(3):
        ray=x*matrix[0,j]+y*matrix[1,j]+matrix[2,j]
        ray[np.abs(ray)<1e-10]=1e-10
        a,b=(-h[j]-ori[j])/ray,(h[j]-ori[j])/ray
        np.maximum(low,np.minimum(a,b),out=low)
        np.minimum(high,np.maximum(a,b),out=high)
    return low,high>=low

def weights(box,deleted,moved):
    """Return the share of the moved render to keep in linear alpha mixing.
    Suppression is allowed only where the moved model contributes. For an
    in-box ray, prefer the deletion rendering only when a dense visible layer
    is confidently in front of the complete body volume.
    """
    owner=moved[0];alpha,z=deleted[2:4]
    lo,inside=slab(box,owner.shape)
    footprint=cv2.GaussianBlur(inside.astype('f'),(5,5),.85)
    def ramp(x,start,stop):return ((x-start)/(stop-start)).clip(0.,1.)
    dense=ramp(alpha,.80,.98)
    near=ramp(lo-z,.10,.40)*(z>.1)
    veto=np.maximum(1.-footprint,dense*near*inside)
    return np.rint(255.*(1.-veto*ramp(owner,0.,.05))).astype('u1')

def compose(deleted,moved,keep):
    """Combine RGB and opacity probabilities with the same coefficient.
    Preserve every measured 480-grid sample when upsampling to 960.
    """
    if moved.shape[:2]!=keep.shape:
        H,W=moved.shape[:2]
        assert (H,W)==(keep.shape[0]*2,keep.shape[1]*2)
        y,x=np.indices((H,W),dtype='f')*.5
        keep=cv2.remap(keep,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    w=keep.astype('f')/255.
    if moved.ndim==3:w=w[:,:,None]
    return np.rint(deleted*(1.-w)+moved*w).clip(0.,255.).astype('u1')

def test():
    shape=(101,121)
    box=dict(center_m=[0.,0.,10.],axes=np.eye(3),half_m=[1.,1.,2.],
             K=[[100.,0.,60.],[0.,100.,50.],[0.,0.,1.]])
    deleted=np.zeros((4,*shape),'f');moved=deleted.copy()
    moved[0]=1.;deleted[2]=1.;deleted[3]=20.
    w=weights(box,deleted,moved)
    assert w[50,60]==255 and w[1,1]==0
    deleted[3]=6.
    assert weights(box,deleted,moved)[50,60]==0
    deleted[2]=.5
    assert weights(box,deleted,moved)[50,60]==255
    moved[0]=0.
    assert weights(box,deleted,moved).min()==255
    rgb=np.zeros((202,242,3),'u1')
    assert np.array_equal(compose(rgb,rgb+255,w)[::2,::2,0],w)
    box['center_m'][2]=-10.
    assert not slab(box,shape)[1].any()
    print('BLEND_UNIT_OK')

def write(path,data,verify):
    assert path.resolve()==path and path.is_relative_to(BLEND)
    if verify or path.exists():assert path.read_bytes()==data,path
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.part')
        assert not tmp.is_symlink()
        tmp.write_bytes(data);tmp.replace(path)
    return digest(data)
def layers(root,rel,rec,op):
    raw=(root/rel/(op+'.bin')).read_bytes()
    assert digest(raw)==rec['ops'][op]['bin']
    out=np.frombuffer(raw,'<f2').reshape(4,320,480).astype('f')
    assert np.isfinite(out).all()
    return out
def relative(row):
    return Path(row['actor'])/('%03d_%s'%(row['raw'],row['camera']))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    test()
    if a.test:return
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    memo=dict(script=digest(SRC.read_bytes()),files={},inputs={},ops=OPS,grid=[480,320],
              unit='moved-image coefficient in uint8, 255=unchanged; otherwise interpolate towards deletion')
    for tag in TAGS:
        root=ROOT/tag
        m=root/'manifest.json';doc=read(m)
        assert doc['status']=='PASS' and doc['model']==tag and len(doc['rows'])==210
        memo['inputs'][tag]=digest(m.read_bytes())
        for j,row in enumerate(doc['rows']):
            if j%15==0:
                free=min(shutil.disk_usage(d).free for d in ('/',ROOT))
                assert free>10_200_000_000
                print(tag,j,'free',free,flush=True)
            rel=relative(row)
            deleted=layers(root,rel,row,'delete')
            assert deleted[0].max()==0
            for op in OPS:
                moved=layers(root,rel,row,op)
                w=weights(row['ops'][op]['camera_box'],deleted,moved)
                loc=tag/rel/(op+'.u8')
                memo['files'][str(loc)]=write(BLEND/loc,w.tobytes(),a.verify)
    assert len(memo['files'])==840
    print('BLEND_PASS',write(BLEND/'manifest.json',(json.dumps(memo,sort_keys=True)+'\n').encode(),a.verify))
if __name__=='__main__':main()
