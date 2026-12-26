"""Small lossless report mosaics only. Do not commit image files or renderer caches."""
from angular import *
sys.path.insert(0,str(K/'seam'))
import seam as sm
from restrict import supported
samples=[4,69,94,194]
rows=['CAM_FRONT_RIGHT','CAM_FRONT']
tags=['real','road','affine','tied','supported','gradient']
folder=H/'figures'
def write(name,img):
    fn=folder/name
    assert cv2.imwrite(str(fn),img[:,:,::-1])
    assert np.array_equal(cv2.imread(str(fn))[:,:,::-1],img)
    return dict(file=name,sha256=sha(fn),bytes=fn.stat().st_size,shape=img.shape)
def frames():
    folder.mkdir(exist_ok=True)
    manifest=[];extra=[]
    pins={(r['raw'],r['camera'],r['model']):r['sha'] for a in ('restrict','control') for r in read(D/f'manifest_{a}.json')['views']}
    source,_=sm.holdout(sm.BASE,True)
    for i in samples:
        views=[]
        for c in rows:
            k=cam.index(c)+1;j=1 if k==3 else 3
            paths=[Path(v[i,c]['image']),source[i,c]]+[D/t/f'{i:03}_{c}.png' for t in tags[2:]]
            assert sha(paths[0])==v[i,c]['sha256']
            assert all(sha(p)==pins[i,c,a] for p,a in zip(paths[2:],tags[2:]))
            pix=[cv2.imread(str(p))[:,:,::-1] for p in paths]
            views.append(np.hstack(pix))
            data={k:sm.source(sm.V[i,k])}
            z=sm.strips(i,k,j,data,'sky',[sm.luma(z[:,:,::-1]) for z in pix[1:]])
            assert z
            extra.append(dict(raw=i,camera=c,x=z['x'],range=z['y_limits'],rows=z['rows'],profile=z['profile'],err=z['abs_effect']))
        manifest.append(write(f'seam_{i:03}.png',np.vstack(views)))
    old=W/'s1_a3_visibility_20261225/p01'
    hist=read(old/'complete.json');rhs=[]
    with np.load(D/'supported.npz') as a:params=(a['grid'],a['heads'])
    for i in (69,79,84,94):
        for k in [1,3]:
            c=cam[k-1];p=old/f'{i:03}_{k}.npz'
            assert sha(p)==hist['views'][p.stem]['sha']
            with np.load(p) as q:
                inside=np.load(H/'native/layers'/f'{i:03}_{c}.npz')['env']
                use=(inside!=.5).any(2)
                a=q['keep'];b=q['delete']
                def display(y,alpha):
                    zz=apply(i,c,y.astype('d')/255,(1-alpha)*use,*params)
                    return np.rint(zz.clip(0,1)*255).astype('B')
                rhs.append(np.hstack([a,b,display(a,q['alpha']),display(b,q['delete_alpha'])]))
    for j in range(2):manifest.append(write(f'a3_{j}.png',np.vstack(rhs[4*j:4*j+4])))
    save(K/'records/figures.json',manifest)
    save(K/'records/profiles.json',dict(order=tags,cameras=rows,rows=extra,anchors=samples,source=sha(Path(__file__))))
    print([(m['file'],m['bytes']) for m in manifest])
if __name__=='__main__':frames()

