"""Measured ROI and layer arrays from archived outputs. All model-scale data stays remote."""
from score_case import *
from trace import world,pt,seed,projected,fac,expit
from collections import Counter
def emit(key,arr):
    p=fig/(key+'.png')
    assert cv2.imwrite(str(p),np.ascontiguousarray(arr[:,:,::-1] if arr.ndim==3 else arr))
    assert np.array_equal(cv2.imread(str(p),-1),arr[:,:,::-1] if arr.ndim==3 else arr)
    return dict(file=p.name,sha=sha(p),size=p.stat().st_size)
def main():
    cert=read(res/'comparison.json')
    pics=[]
    def add(key,im):
        pics.append(emit(key,im))
    units=read(B/'records/depth.json')['units']
    rows={r['name']:r for r in read(B/'records/registration.json')['rows']}
    ref={}
    for row in cert['samples']:
        i=row['raw'];key=f'{i:03}_LF_a11'
        ref[str(i)]=dict(depth=units[key],px={a:r['px'] if r['ok'] else None for a,r in rows[key]['metrics'].items() if a in ('real','D15','H15','Omni')})
        for j,(c,u,v) in enumerate([(CAMS[0],0,322),(CAMS[1],832,310)]):
            sl=np.s_[v:v+84,u:u+128];stem=f'{i}_{j}'
            real=gt(i,c)
            with get(i,c) as h:
                rgb=h['rgb'];omi=cv2.imread(str(O/'omni/renders'/f'{i:03}_{c}.png'))[:,:,::-1]
                add(stem+'_rgb',np.vstack([im[sl] for im in (real,*rgb,omi)]))
                for k in ['z','a11','static']:
                    values=h[k]
                    scale=80. if k=='z' else 1.
                    tile=np.vstack([im[sl] for im in values])
                    dat=np.rint(np.clip(tile/scale,0,1)*255).astype('B')
                    add(stem+'_'+k,cv2.applyColorMap(dat,cv2.COLORMAP_VIRIDIS)[:,:,::-1])
                if j==1:
                    add(stem+'_frame',cv2.resize(real,(480,320),interpolation=cv2.INTER_AREA))
                x,y=np.array(row['views'][j]['coords']).T
                source=next(a for a in cert['pairs'] if a['actor']=='a11' and a['raw']==i)
                ref[str(i)]['pair']=source
                if j==0:
                    y1,y2=rgb
                    first=[canvas(im[:,:,::-1]) for im in [real,y1,y2,omi]]
                else:
                    side=[canvas(im[:,:,::-1]) for im in [real,*rgb,omi]]
                    pts=[]
                    for k in [1,2]:
                        q=np.load(O/'ref'/f'{key}_{k}.npz');pts.append(q['canvas'][q['valid']])
                    trials=[detail(a.patches(a.gray(t),pts[0]),a.patches(a.gray(r),pts[1])) for t,r in zip(first,side)]
                    assert all(trials[j]['ok']==(source['px'][j] is not None) for j in range(3))
                    ref[str(i)]['score']=trials
    with get(45,CAMS[1],'clip') as h:
        x,y=392,304;sl=np.s_[y:y+84,x:x+128]
        rgb=h['rgb'];alpha=h['alpha']
        loss=(alpha[0]>.9)&(alpha[1]<.5)
        assert loss.sum()==43
        real=gt(45,CAMS[1]);add('hole_rgb',np.vstack([t[sl] for t in (real,*rgb)]))
        add('hole_mask',loss[sl].astype('B')*255)
        add('hole_alpha',cv2.applyColorMap(np.rint(255*np.clip(np.vstack([t[sl] for t in alpha]),0,1)).astype('B'),cv2.COLORMAP_VIRIDIS)[:,:,::-1])
        add('hole_frame',cv2.resize(real,(480,320),interpolation=cv2.INTER_AREA))
    # True XY collapse to an east-height slice. Same bins at every checkpoint.
    stages={}
    for k in ('D02','D05','D10','D15','H14','H15'):
        with np.load(job/(k+'.npz')) as f:
            sel=f['lineage']==seed
            x=world(f['xyz'][sel])-pt
            hit=projected(f['xyz'][sel],np.exp(f['sd'][sel])/fac,f['q'][sel],expit(f['op'][sel])).max(1)>0
            def bins(x):
                pairs=np.floor((x[:,[0,2]]+[1,1])/.04).astype(int)
                return [[int(a),int(b),int(n)] for (a,b),n in Counter(map(tuple,pairs)).items()]
            stages[k]=dict(all=bins(x),occluding=bins(x[hit]))
    focus=np.load(job/'rays/044_LF_a11_2.npz');ev=np.load(job/'lidar/evidence.npz')
    uid=focus['uid'];ix=np.argsort(ev['uid'])[np.searchsorted(np.sort(ev['uid']),uid)]
    assert np.array_equal(ev['uid'][ix],uid)
    mute=np.isin(uid,np.load(job/'mask.npz')['uid'])
    keep=~mute
    w=focus['w'].astype(float)
    def mass(w):return (1-np.cumprod(1-w,0)).mean(1)
    extra=dict(column=int((keep&(ev['column_veto_frames'][ix]>0)).sum()),insufficient=int((keep&ev['support_clear'][ix]).sum()),
        retained=np.percentile((w[keep]>0).sum(0),[0,50,100]).tolist(),before=mass(w).tolist(),after=mass(w*keep[:,None]).tolist(),
        radius_counts=[int(ev[key][ix].sum()) for key in ['remove4','remove','remove8']])
    assert len(pics)==40
    save(res/'plots.json',dict(source=sha(__file__),files=pics,extra=extra,ref=ref,spatial=stages))
    print('done',len(pics),sum(t['size'] for t in pics))
if __name__=='__main__':main()
