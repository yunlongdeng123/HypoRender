"""Build aligned five-frame conditions. Evaluation labels are never opened."""
from pathlib import Path
import os,sys,json,io,ast,hashlib
from functools import lru_cache
import numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'s1_finish25_20270101'),str(H)]
from stage import E,M,sha,save,room
import handoff as h
W=M/'_wsjob';N=W/'s1_geometry_20261231';A=W/'s1_identity_20261230/masks';RGB=W/'s1_d_hires_20261227/rgb'
CLIPS=[('a19','CAM_FRONT_LEFT',194),('a3','CAM_FRONT_RIGHT',97),('a17','CAM_FRONT_RIGHT',53),('a9','CAM_FRONT',139)]
BASES={'F25':('finish25','c610eeeb9e65c5827a2481bea9da62a046f227f22d7bf86b0637cc2472e3f4fd','d477397e1cf5130a4f429d5e728099a4627cc99d6a8a8fdfb5d093273f544c67'),
       'V10':('vis10','3c17b8cf7c92c60c412de2f7dc2dfaad6f2848e8a993da3bdcf40ddf271470cd','4e693cfc535b60f35eb04d9135efbe3635b6568047af91ac8d139feebe3f7f08')}
def indexed(p,digest,rows=True):
    obj=json.loads(h.checked(p,digest))
    data=obj['rows'] if rows else obj
    it={(r['raw'],r['camera']):r for r in data}
    assert len(it)==len(data)==597
    return it
views=indexed(N/'runtime/views.json','0e2a66bc58ad30392859f0da6a1a293a867e43231df8ef76fca149ff67ffeaf0',False)
poses=indexed(N/'rolling/rolling.json','e3f71f4af43a968301c7b1addc30999a43c119f160cc78778263cb04dbd41be9')
masks=indexed(A/'manifest.json','10fa909631690d5eaba4901b0c86699609658d2798c24d02c4a659b69e0a8a8e')
rgb_hash=json.loads(h.checked(RGB/'manifest.json','4f38d8ff46a098a46573d4a2b3bf3a991cb03bae562c3531863420c4fe8b096b'))
scale=json.loads((N/'rolling/rolling.json').read_bytes())['scale']
mat=np.loadtxt(N/'runtime/inputs/transform_matrix.txt')
assert views.keys()==poses.keys()==masks.keys()
TICKS=[1,2,4,7,10,15,20,25,30,40,50,60,75,90,110,130,150,170]
source=ast.parse((H.parent/'s1_geometry_20261231/editgeo_support.py').read_text())
fn=next(f for f in source.body if getattr(f,'name','')=='witnesses')
assert [ast.literal_eval(t.value) for t in fn.body if isinstance(t,ast.Assign) and getattr(t.targets[0],'id','')=='ticks']==[TICKS]
def pose(k):
    v=views[k];P=np.array(poses[k]['c2w'])
    t=mat@v['T_source_world_from_camera'];t[:3,:3]/=scale
    assert np.allclose(t,P,atol=1e-6,rtol=0) and abs(np.linalg.det(P[:3,:3])-1)<1e-5
    P[:3,3]/=scale
    return P
def packed(k):
    v=views[k];K=np.asarray(v['K'])
    return dict(raw=k[0],time=v['timestamp_s'],c2w=(pose(k)@np.diag([1,-1,-1,1])).tolist(),
                lens=[K[0,0]/480,K[1,1]/320,K[0,2]/480,K[1,2]/320,0.,0.,0.,0.])
@lru_cache(None)
def owners(k):
    r=masks[k]
    with np.load(io.BytesIO(h.checked(A/r['file'],r['sha256'])),allow_pickle=False) as f:
        return set(np.unique(f['physical']).tolist())
def frustum(k,other):
    # A field-of-view proxy at three depths, never used as a photometric label.
    u,v=np.meshgrid(np.arange(15,480,30),np.arange(10,320,20))
    rays=np.linalg.inv(views[k]['K'])@np.stack([u.ravel(),v.ravel(),np.ones(u.size)])
    R=np.linalg.inv(pose(other))@pose(k)
    scores=[]
    for z in [5,15,40]:
        p=views[other]['K']@(R[:3,:3]@(rays*z)+R[:3,3:])
        xy=p[:2]/np.maximum(1e-9,p[2])
        scores.append(((xy[0]>=0)&(xy[0]<480)&(xy[1]>=0)&(xy[1]<320)&(p[2]>0)).mean())
    return float(np.mean(scores))
def anchors(keys,actor):
    ineligible={i+d for i,c in keys for dt in [0]+TICKS for d in (-dt,dt)}
    middle=keys[2]
    possibilities=[]
    for t in range(199):
        k=(t,middle[1])
        if t in ineligible:continue
        overlap=frustum(middle,k)
        if overlap>=.5:possibilities.append((-overlap,abs(t-middle[0]),k))
    selected=[];images=[]
    for neg,delta,k in sorted(possibilities):
        if int(actor[1:])+1 in owners(k):continue
        if any(abs(k[0]-s['raw'])<3 for s in selected):continue
        name=('holdout' if k[0]%5==4 else 'train')+f'/physical/{k[0]:03}_{k[1]}.u8'
        data=h.checked(RGB/name,rgb_hash[name])
        ref=np.frombuffer(data,dtype='u1').reshape(640,960,3)[::2,::2].copy()
        v=views[k]
        ref0=h.cv2.imdecode(np.frombuffer(h.checked(Path(v['image']),v['input_sha256']['image']),dtype='u1'),1)
        assert np.array_equal(ref,ref0[:,:,::-1])
        selected.append(dict(**packed(k),frustum=-neg,source_sha256=rgb_hash[name]))
        images.append(ref)
        if len(selected)==4:break
    assert not {r['raw'] for r in selected}&ineligible
    return selected,np.asarray(images,dtype='u1').reshape(-1,320,480,3)
def write(p,a):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert np.array_equal(np.load(p,allow_pickle=False),a)
    else:
        with p.open('xb') as f:np.save(f,a,allow_pickle=False)
    return sha(p)
def main():
    assert __debug__ and room()>20_000_000_000 and not Path('/dev/nvidia0').exists()
    for k in views:pose(k)
    plans={}
    for actor,camera,start in CLIPS:
        keys=[(i,camera) for i in range(start,start+5)]
        seq=[packed(k) for k in keys]
        assert np.all(np.diff([s['time'] for s in seq])>0)
        refs,anchors_rgb=anchors(keys,actor)
        print(actor,'ref',[r['raw'] for r in refs])
        plans[actor]=dict(targets=seq,refs=refs,camera=camera,neighbors=write(E/'input'/actor/'anchors.npy',anchors_rgb),bases={})
        for name,(prefix,src,side) in BASES.items():
            root=N/prefix;ed=root/'edits';aux=root/'handoff'
            doc=json.loads(h.checked(ed/'manifest.json',src))
            m=json.loads(h.checked(aux/'manifest.json',side))
            assert doc['model']==name and doc['checkpoint']==m['checkpoint'] and doc['optimizer_updates']==0
            assert m['script']==sha(Path(h.__file__)) and m['source_manifest']==src
            rows={(v['actor'],v['raw'],v['camera']):v for v in doc['rows']}
            packets=[h.load_packet(ed,aux,rows[(actor,)+k],'delete') for k in keys]
            rgb=np.stack([s['rgb'][::2,::2] for s in packets])
            alpha=np.stack([s['geometry'][2] for s in packets])
            repair=np.stack([s['repair'] for s in packets])
            assert np.isfinite(alpha).all() and alpha.min()>=-0.001 and alpha.max()<=1.002
            assert all(not (s['foreground']&s['repair']).any() and np.array_equal(s['protect'],~s['repair']) for s in packets)
            fields=dict(rendered=rgb,opacity=alpha.clip(0,1),write_mask=repair)
            folder=E/'input'/actor/name
            hashes={k:write(folder/(k+'.npy'),v) for k,v in fields.items()}
            plans[actor]['bases'][name]=dict(hashes=hashes,checkpoint=doc['checkpoint'],editable=[int(s.sum()) for s in repair])
    save(E/'inputs.json',plans)
    print('PASS',room())
if __name__=='__main__':main()
