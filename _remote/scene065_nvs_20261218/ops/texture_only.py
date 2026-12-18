"""CPU candidate. Keep physical vetoes intact, inject only supported ReCam bands.
Run after heldout.py. No GPU, additional model, or dependency on heldout scores.
"""
import json
from heldout import fixed,hp,measure,native_grid
from audit_lock import s,cv,P,G,J,np,load_json,digest,require,grey,Path,sys


def merge(source,condition,aligned,original,ban,supported):
    # Protect all known identities, even without a Gaussian asset.
    def low(m,width):
        return cv.GaussianBlur(m,(0,0),width)
    def correlation(a,b):
        x,y=[low(grey(m),1.1)-low(grey(m),5) for m in [a,b]]
        v=low(x*y,4)/np.sqrt((low(x*x,4)+1.)*(low(y*y,4)+1.))
        return np.clip((v-.30)/.45,0.,1.)
    raw=original.astype('f')
    q=source.astype('f')
    a=aligned.astype('f')
    cond=condition.astype('f')
    g=correlation(q,cond)[:,:,None]
    # If reference and rendering structurally disagree, trust the target geometry.
    anchor=q*g+cond*(1-g)
    conf=correlation(anchor,a)[:,:,None]
    # Avoid writing low-frequency composition changes into sharp boundaries.
    diff=a-anchor
    high=diff-low(diff,1.2)
    mid=diff-high-low(diff,4.)
    rebuilt=anchor+conf*(high+.45*mid)+np.clip(low(diff,4.),-6,6)
    # Never update pixels far from neighbouring measured support.
    d=cv.distanceTransform((~ban).astype('uint8'),cv.DIST_L2,5)
    dist=cv.distanceTransform((~supported).astype('uint8'),cv.DIST_L2,5)
    t=np.minimum(np.clip(d/12.,0.,1.),np.clip((55.-dist)/28.,0.,1.))
    t=(t*t*(3-2*t))[:,:,None]
    out=np.clip(np.rint(raw*(1-t)+rebuilt*t),0,255).astype('uint8')
    require(np.array_equal(out[ban],original[ban]),'dynamic leak')
    return out,int((t>0).sum())


def main():
    proof=J/'screen/aa1a9ed9a488/four.json'
    data=load_json(s.pinned(proof,'f67208b5b27669172c4da29c6751bb095d38fd12c86fcd0976257d3761d7c0b3'))
    scene=s.geometry()
    info=dict(code=digest(__file__),metric=digest(J/'ops/heldout.py'),bundle=digest(proof),rows=[],pooled={},
              scope="Texture transfer from archived frames. Not new ReCam. Training disabled.",release=False)
    out=J/'screen'/info['code'][:12]
    for c in s.CAMS:
        allrows=[]
        for i in s.FOUR:
            geo,_=s.fuse(*scene,i,c)
            r,=[row for row in data['rows'] if row['camera']==c and row['raw']==i]
            pair=load_json((G if c=='front_right' else P)/'tri'/c/'0/pair.json')['rows'][i]
            record=load_json(G/f'tri/joint01/{c}/frames.json')['rows'][i]
            def read(m,k):
                return cv.imread(str(s.pinned(Path(m['path']),r['sha256'].get(k,r['final_lock']['sha256']))))
            def mask(key):
                return cv.resize(geo[key].astype('uint8'),(832,555),interpolation=cv.INTER_NEAREST_EXACT)[38:518]>0
            old=read(record,'final')
            b,n=merge(read(pair['source'],'source'),read(pair['condition'],'condition'),read(r['final_lock'],'final_lock'),old,mask('forbid'),mask('valid'))
            f=out/c/f'raw{i:03}.png'
            f.parent.mkdir(exist_ok=True,parents=True)
            if not f.exists():require(cv.imwrite(str(f),b),'write')
            require(np.array_equal(cv.imread(str(f)),b),'replay')
            ref,uv,_=fixed(scene,c,i)
            grid,_=native_grid(b)
            response=cv.remap(hp(grey(grid)*255.),uv.astype('f').reshape(-1,1,2),None,cv.INTER_LINEAR).ravel()
            t=np.c_[ref,response];allrows.append(t)
            info['rows'].append(dict(camera=c,raw=i,sha256=digest(f),path=str(f),region=n,protected_changes=0,scores=measure(t)))
        info['pooled'][c]=measure(np.concatenate(allrows))
        print(c,info['pooled'][c],flush=True)
    dest=out/'texture.json'
    if dest.exists():require(load_json(dest)==info,'metrics')
    else:dest.write_text(json.dumps(info,allow_nan=False,sort_keys=True)+'\n')
    print(dest,digest(dest))

if __name__=='__main__':main()
