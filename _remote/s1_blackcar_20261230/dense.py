"""Black sedan, scene 065. Audit composited visible weights, never isolated alpha."""
from pathlib import Path
import os,json,hashlib,re
import cv2
import numpy as np
cv2.setNumThreads(1)
W=Path('/root/autodl-tmp/_wsjob')
Q=W/'s1_blackcar_20261230'
FULL=W/'s1_vehicle_full_20261230'
OLD=W/'s1_h35_20261227/coord/D/runtime/inputs'
CAL=W/'s1_multiview_a9_20261204/data/calibration.json'
CODE=Path(__file__).resolve().parent
FRONT='CAM_FRONT'
RIGHT='CAM_FRONT_RIGHT'
def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,x):
 t=path.with_suffix('.wip')
 t.write_text(json.dumps(x,allow_nan=False,separators=(',',':')))
 t.replace(path)
def support(row):
    c=row['camera'];i=row['raw']
    l=cv2.imread(row['instance'],0)
    sem=np.load(row['semantic'],allow_pickle=False)
    valid=cv2.imread(row['valid'],0)>0
    assert l.shape==sem.shape==valid.shape==(320,480)
    pair=(l==4)&(sem>=13)&(sem<=18)&valid
    def up(a):return a.repeat(2,0).repeat(2,1)
    area=up(pair)
    empty=np.zeros_like(area)
    if c!=FRONT:return area,area,empty
    cal=read(CAL)[c];k=np.array(cal['K'])
    x,y=cv2.initUndistortRectifyMap(np.diag([4.,4.,1.])@k,np.array(cal['source_distortion']),None,np.diag([2.,2.,1.])@k,(960,640),cv2.CV_32FC1)
    path=f"mask/mask_0/Annotations/0065{i:03}.png"
    def warp(p):
        img=cv2.imread(str(p),0)
        assert img.shape==(1280,1920)
        return cv2.remap(img,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)==4
    a=warp(OLD/path)
    fixed=FULL/'fixed'/path
    new=warp(fixed) if fixed.is_file() else a
    assert not (a&~new).any()
    return area,a,new&~a
def groups(c,m):
    proxy,old,add=m
    return {'body_proxy':proxy,'original':old,'repair':add,
            'repair_and_proxy':add&proxy,'core':cv2.erode(proxy.astype('B'),np.ones((9,9),'B'),borderType=cv2.BORDER_REPLICATE)>0}
def digest_arrays(fields,mask):
    f=lambda n:fields[n][mask]
    a=f('owner');s=f('static');o=f('other');env=1-f('alpha')
    da=f('delete_alpha')
    rgb=f('rgb').astype('f')-f('delete_rgb').astype('f')
    err=float(np.max(abs(a+s+o+env-1)))
    assert abs(err)<2e-4 and (a>-1e-5).all() and (s>-1e-5).all()
    assert np.allclose(da,f('delete_static')+f('delete_other'),atol=.0002)
    return dict(n=int(mask.sum()),owner=float(a.sum(dtype=np.float64)),static=float(s.sum(dtype=np.float64)),
        other=float(o.sum(dtype=np.float64)),environment=float(env.sum(dtype=np.float64)),
        owner_half=int((a>=.5).sum()),static_half=int((s>=.5).sum()),
        delete_change=float(np.abs(rgb).mean(-1).sum(dtype=np.float64)),
        delete_revealed=int((da>=.5).sum()),delete_clear=int((da<.5).sum()),closure=err)
def reduce_rows(rows):
    out={}
    for key in ('body_proxy','original','repair','repair_and_proxy','core'):
        z=[r['samples'][key] for r in rows if key in r['samples']]
        if not z:continue
        n=sum(o['n'] for o in z)
        out[key]=dict(n=n,views=len(z),**{k:sum(o[k] for o in z)/n for k in z[0] if k not in ('n','closure')},
                      max_closure=max(o['closure'] for o in z))
    return out
class Dense:
    def __init__(self,tag,metadata):
        import importlib.util as il
        spec=il.spec_from_file_location('body_pairs',CODE/'paired_depth.py')
        mod=il.module_from_spec(spec);spec.loader.exec_module(mod)
        self.pairs=mod.Paired()
        self.tag=tag
        assert re.fullmatch(r'[a-zA-Z0-9_]+',tag)
        self.meta=metadata
        self.dir=Q/tag
        self.dir.mkdir(parents=True,exist_ok=True)
        self.rows=[];self.files={};self.keys=set()
        self.repaired={r['raw'] for r in read(CODE/'repair.json')['rows']}
        self.pins={p:sha(CODE/p) for p in ('dense.py','paired_depth.py','repair.json','verified_repair.json')}
        assert len(self.repaired)==29
    def __call__(self,b,actors,cam,row,pkg,rgb):
        i=int(row['raw']);c=row['camera']
        stem=f'{i:03}_{c}'
        assert stem not in self.keys
        self.keys.add(stem)
        self.pairs.sample(stem,actors,pkg,b.scale)
        if c not in (FRONT,RIGHT):return
        m=support(row)
        roi=m[0]|m[1]|m[2]
        if not roi.any():return
        y,x=np.nonzero(roi)
        x0,y0=max(int(x.min())-10,0),max(int(y.min())-10,0)
        x1,y1=min(int(x.max())+11,960),min(int(y.max())+11,640)
        sl=np.s_[y0:y1,x0:x1]
        assert list(actors)==list(b.args.dynamic_actor_ids)
        j=5+list(actors).index(4)
        import torch
        assert not torch.is_grad_enabled()
        def arr(t):
            z=t.detach()[sl].float().cpu().numpy().copy()
            assert np.isfinite(z).all()
            return z
        def values(v,prefix=''):
            feat=v['feature']
            st=feat[4];o=feat[j]
            return {prefix+k:arr(t) for k,t in dict(owner=o,static=st,other=feat[5:].sum(0)-o,
                    alpha=v['alpha'][0],z=v['depth'][0]/v['alpha'][0].clamp_min(1.e-6)/b.scale).items()}
        fields=values(pkg)
        gone=b.render(cam,delete=4,aux=False)
        assert not gone['feature'][j].count_nonzero()
        fields.update(values(gone,'delete_'))
        fields['rgb']=np.ascontiguousarray(rgb[sl])
        fields['delete_rgb']=np.rint(arr(gone['render'].permute(1,2,0)).clip(0,1)*255).astype('B')
        self.pairs.sample(stem,actors,gone,b.scale,deleted=True)
        del gone
        assert rgb.shape==(640,960,3) and rgb.dtype==np.uint8
        obj=dict(raw=i,camera=c,roi=[x0,y0,x1,y1],samples={})
        for key,mask in groups(c,m).items():
            if mask.any():obj['samples'][key]=digest_arrays(fields,mask[sl])
        self.rows.append(obj)
        # Store quantitative crops, never full tensors on the client.
        if i%5==4 or i in self.repaired or i in (77,82,83):
            name=stem+'.npz'
            path=self.dir/name
            if path.exists():
                with np.load(path,allow_pickle=False) as q:
                    for k,value in fields.items():
                        assert np.allclose(q[k],value,atol=1e-5), (stem,k)
            else:
                with path.with_suffix('.temp').open('wb') as f:
                    np.savez(f,x0=x0,y0=y0,**fields)
                path.with_suffix('.temp').replace(path)
            self.files[name]=sha(path)
        return dict(a3_pixels=int(m[0].sum()),added=int(m[2].sum()))
    def finish(self):
        assert len(self.keys)==597 and len(self.rows)>150
        assert not any(sha(CODE/p)!=h for p,h in self.pins.items())
        front=[r for r in self.rows if r['camera']==FRONT]
        right=[r for r in self.rows if r['camera']==RIGHT]
        assert {r['raw'] for r in front if 'repair' in r['samples']}==self.repaired-{114,115}
        assert all(self.files.get(f'079_{c}.npz') for c in (FRONT,RIGHT))
        summary=dict(status='PASS',tag=self.tag,views=597,actor=4,checkpoint=self.meta['checkpoint'],pins=self.pins,rectified_out_of_frame=[114,115],
            source_manifest=self.meta.get('source_manifest'),rows=self.rows,files=self.files,updates=0,
            regions=dict(front=reduce_rows(front),right=reduce_rows(right),
              affected_train=reduce_rows([r for r in front if r['raw']%5!=4 and r['raw'] in self.repaired]),
              affected_held=reduce_rows([r for r in front if r['raw']%5==4 and r['raw'] in self.repaired]),
              raw079=reduce_rows([r for r in front if r['raw']==79])))
        depth=self.pairs.finish(self.tag)
        summary['paired_depth']=depth
        atomic(self.dir/'manifest.json',summary)
        lightweight={k:v for k,v in summary.items() if k not in ('files','rows')}
        lightweight['manifest_sha256']=sha(self.dir/'manifest.json')
        lightweight['anchors']=[r for r in self.rows if 77<=r['raw']<=82]
        atomic(CODE/('dense_'+self.tag+'.json'),lightweight)
        print('A3_COMPOSITE',self.tag,len(self.rows),summary['regions']['front']['repair'],flush=True)
        return lightweight['manifest_sha256']
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    rows=read(W/'s1_h35_20261227/coord/scene/views.json')
    sizes=[];added=[]
    for v in rows:
        if v['camera'] not in (FRONT,RIGHT):continue
        m=support(v)
        if np.any(m[2]):added.append(v['raw'])
        if any(np.any(x) for x in m):sizes.append(int((m[0]|m[1]|m[2]).sum()))
    assert set(added)=={r['raw'] for r in read(CODE/'repair.json')['rows']}-{114,115}
    print('native crop checks',len(sizes),sum(sizes),added)
