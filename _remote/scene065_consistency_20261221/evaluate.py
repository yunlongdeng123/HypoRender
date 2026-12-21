"""Paired original-trajectory audit. No model invocation, pseudo-images or editor."""
import argparse
from alignment import shifts
import io
import sys
from pathlib import Path
import cv2
import numpy as np
from geometry import A,B,D,CAM,SIDES,SETS,V,aliases,keep,read,require,save,check,sha,SOURCE

PINS={'keep': 'f987a7900add8782f1a5211252e3b0c107a951a2acd9fabfda2267be59594079',
      'CAM_FRONT_LEFT': '899dc2f8c485628b0d422621b36a334bea339b98c6d403be026cede9d9894a73',
      'CAM_FRONT': 'c2d0cd12ad490431a38cd626e7985b5d6fd693a71d2140f5f616ecaf93382185',
      'CAM_FRONT_RIGHT': '6015dd681bf5fbfb8a45555ae03fc2c6a1f809107fc364e6544bb6a6fc8165ee'}
BASE=['real','native','recam']
EXTRA=['recon_recam','qwen','qwen_recam']

def validate(book, extras):
    result={}
    for p in extras:
        manifest=read(p)
        route=manifest['route']
        require(route in EXTRA and route not in result,'unknown or duplicate route')
        rows=manifest['rows']
        table={(r['raw'],r['camera']):r for r in rows}
        require(len(rows)==597 and set(table)==set(book),'incomplete original trajectory')
        for k,r in table.items():
            require(r['source_condition_sha256']==book[k][0]['condition']['sha256'],'35K condition')
            require(Path(r['frame_path']).suffix=='.png' and
                    len(r['frame_sha256'])==len(r['frame_rgb_sha256'])==64,'frame registration')
            require(r['frame_rgb_sha256'] not in (book[k][0]['source']['rgb_sha256'],
                    book[k][0]['condition']['rgb_sha256'],book[k][1]['frame_rgb_sha256']),'copied baseline')
        result[route]=table
    return result

def catalog(extras):
    pins,book=keep.book(B)
    require(pins==PINS,'source pin')
    for k,(v,m,_) in book.items():
        raw,cam=k
        require(v['K_native']==V[k]['K'] and v['timestamp_s']==V[k]['timestamp_s']
                and v['T_source_world_from_camera']==V[k]['T_source_world_from_camera']
                and V[k]['train']==V[raw,CAM[1]]['train'],'view linkage')
        start=0 if raw<99 else 78
        require(m['steps']==50 and m['seed']==0 and m['donor_window']==[start,start+120]
                and m['donor_index']==raw-start,'donor')
    return book,validate(book,extras)

def load_image(rec, prefix=''):
    buf=check(rec[prefix+'path'],rec[prefix+'sha256'])
    img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_UNCHANGED)
    require(img.shape==(480,832,3) and img.dtype==np.uint8 and
            sha(cv2.cvtColor(img,cv2.COLOR_BGR2RGB).tobytes())==rec[prefix+'rgb_sha256'],'RGB bytes')
    return img

def frames(book,extra,raw):
    result={}
    for c,name in CAM.items():
        v,m,_=book[raw,name]
        images=[load_image(v['source']),load_image(v['condition']),load_image(m,'frame_')]
        images.extend(load_image(t[raw,name],'frame_') for t in extra.values())
        result[c]=images
    return result

def sample(im,xy):
    return cv2.remap(im.astype('f'),np.ascontiguousarray(xy[:,None,:]),None,cv2.INTER_LINEAR)[:,0]

def inside(x):
    return ((x>=[8,8])&(x<[824,472])).all(axis=1)

def track(a,b,x,y):
    # Local Lucas–Kanade only, initialized at a physical correspondence.
    # Symmetric estimates start independently; also check the returned track.
    cfg=dict(winSize=(15,15),maxLevel=1,minEigThreshold=1.e-4,
             flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01))
    def lk(u,v,p,q):
        r,status,error=cv2.calcOpticalFlowPyrLK(u,v,np.ascontiguousarray(p),q.copy(),**cfg)
        return r,(status[:,0]>0)&(error[:,0]<25)&inside(r)
    u,ok1=lk(a,b,x,y)
    v,ok2=lk(b,a,y,x)
    x2,ok3=lk(b,a,u,x)
    y2,ok4=lk(a,b,v,y)
    def norm(z):
        return np.linalg.norm(z,axis=1)
    good=inside(x)&inside(y)&ok1&ok2&ok3&ok4
    good&=(norm(x2-x)<=1.)&(norm(y2-y)<=1.)
    good&=(norm(u-y)<=10.)&(norm(v-x)<=10.)
    dist=(norm(u-y)+norm(v-x))/2
    return good,dist,u-y,v-x

def metrics(images,side,points):
    x,y=points[:,:2],points[:,2:4]
    # All color samples are fixed before looking at RGB. Matching only affects
    # the positional diagnostic, with failures and common support both reported.
    color=[]; passed=[]; distance=[]; forward=[]; reverse=[]; contrast=[]
    for a,b in zip(images[1],images[side]):
        color.append(np.mean(abs(sample(a,x)-sample(b,y)),axis=1))
        aa,bb=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (a,b)]
        ok,dist,uv,vu=track(aa,bb,x,y)
        passed.append(ok);distance.append(dist);forward.append(uv);reverse.append(vu)
        def gradient(g,uv):
            dx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3,scale=1/8)
            dy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3,scale=1/8)
            return sample(cv2.magnitude(dx,dy),uv)
        contrast.append(.5*(gradient(aa,x)+gradient(bb,y)))
    uncorrected=np.stack([np.mean(abs(sample(a,points[:,7:9])-sample(b,points[:,9:11])),axis=1)
                          for a,b in zip(images[1],images[side])],1)
    return dict(uncorrected=uncorrected,rgb=np.stack(color,1),ok=np.stack(passed,1),dist=np.stack(distance,1),
                fwd=np.stack(forward,1),rev=np.stack(reverse,1),grad=np.stack(contrast,1))

def row(metrics,points,select):
    m=metrics
    common=select&m['ok'].all(1)
    result=dict(n=int(select.sum()),matches=m['ok'][select].sum(0).tolist(),common=int(common.sum()))
    for out,key in [('mae','rgb'),('gradient','grad'),('mae_uncompensated','uncorrected')]:
        result[out]=m[key][select].mean(0,dtype='d').tolist()
    result['beams']=sha(points[select,6].astype('<i4').tobytes())
    if common.any():
        result['median_px']=np.median(m['dist'][common],axis=0).tolist()
        result['coherent_px']=(.5*sum(np.linalg.norm(np.median(m[k][common],axis=0),axis=1)
                                     for k in ('fwd','rev'))).tolist()
    return result

def compute(raw, images, g):
    data={}
    rows=[]
    for side,pair in SIDES.items():
        p=g[pair]
        if not len(p):
            continue
        require(len(set(p[:,6]))==len(p) and np.isfinite(p).all(),'point support')
        m=metrics(images,side,p)
        for k,matrix in m.items():
            data[pair+k]=matrix
        labels=p[:,4]
        groups={aliases.get(int(i),'static'):labels==i for i in np.unique(labels)}
        for name,sel in groups.items():
            shift=shifts(images,side,p,sel) if name!='static' else None
            rows.append(dict(raw=raw,pair=pair,group=name,shift=shift,**row(m,p,sel)))
    return rows,data

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=SETS)
    parser.add_argument('--extra',action='append',type=Path,default=[])
    parser.add_argument('--tag',default='paired')
    args=parser.parse_args()
    require(args.tag.isidentifier() and (args.tag not in ('base','paired') or not args.extra),'run name')
    book,extra=catalog(args.extra)
    idx=read(D/'motion/index.json')
    require(idx['segment_sha256']==SOURCE and idx['script']==sha(check(A/'geometry.py')),'geometry')
    out=D/args.tag/args.split
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i in SETS[args.split]:
        r=idx['rows'][i]
        require(r['raw']==i,'geometry order')
        with np.load(io.BytesIO(check(D/f'motion/{i:03}.npz',r['sha256'])),allow_pickle=False) as g:
            items,mat=compute(i,frames(book,extra,i),g)
        rows.extend(items)
        np.savez(out/f'{i:03}.npz',**mat)
        if i%20==0 or args.split=='four':
            print(i,[(z['pair'],z['group'],z['n'],z['common'],np.round(z['mae'],2).tolist()) for z in items],flush=True)
    save(out/'results.json',dict(split=args.split,raws=SETS[args.split],routes=BASE+list(extra),
        input_sha256=PINS,extra={str(p):sha(check(p)) for p in args.extra},
        geometry=sha(check(D/'motion/index.json')),evaluator=sha(check(__file__)),alignment=sha(check(A/'alignment.py')),rows=rows))
    print('PASS',args.split,len(rows),flush=True)

if __name__=='__main__':
    main()

