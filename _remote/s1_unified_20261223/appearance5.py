"""Diagnostic only. Keep primary signed residual, measure contrast and pair bias separately."""
from paired5 import *
def analyze():
    rows=[]
    groups={}
    idx=read(m.Z/'motion/index.json')
    table={(a['raw'],a['camera']):a['images'] for a in read(out/'score/inputs.json')['rows']}
    old={(a['raw'],a['camera']):a['images']['legacy'] for a in read(dest/'inputs.json')['rows']}
    routes=['real','legacy','updated','native','omni']
    for i in held:
        views={}
        for j,c in m.CAM.items():
            records=dict(table[i,c],legacy=old[i,c])
            paths=[records[a] for a in routes]
            assert all(sha(f['path'])==f['sha256'] for f in paths)
            rgb=[image(f['path']) for f in paths]
            y=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f') for im in rgb]
            grad=[cv2.magnitude(cv2.Sobel(v,-1,1,0,scale=.125),cv2.Sobel(v,-1,0,1,scale=.125)) for v in y]
            views[j]=[np.dstack([a,b]) for a,b in zip(rgb,grad)]
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03d}.npz',idx['rows'][i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p): continue
                a=np.stack([m.interp(z,p[:,:2]) for z in views[1]],axis=1)
                b=np.stack([m.interp(z,p[:,2:4]) for z in views[side]],axis=1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30:continue
                    label=m.aliases.get(int(owner),'static')
                    d=(a-b)[sel,:,:3]
                    error=d-d[:,:1]
                    signed=d.mean(0)
                    terms=dict(residual=np.abs(error).mean((0,2)),mean_color_bias=np.abs(error.mean(0)).mean(1),
                      centered_residual=np.abs(error-error.mean(0,keepdims=True)).mean((0,2)),
                      mean_pair_contrast=np.abs(signed).mean(1),signed_rgb=signed,abs_pair_rgb=np.abs(d).mean((0,2)),
                      gradient=.5*(a[sel,:,3]+b[sel,:,3]).mean(0))
                    values={k:v.tolist() for k,v in terms.items()}
                    rows.append(dict(raw=i,pair=pair,actor=label,values=values))
                    cat='static' if label=='static' else 'vehicle'
                    for key in [cat,cat+'_'+pair]:groups.setdefault(key,[]).append(values)
    metrics={k:dict(n=len(v),**{z:np.mean([u[z] for u in v],axis=0).tolist() for z in v[0]}) for k,v in groups.items()}
    reference=read(dest/'rows.json')
    for a,b in zip(rows,reference):
        assert all(a[k]==b[k] for k in ('raw','pair','actor'))
        np.testing.assert_allclose(np.array(a['values']['residual'])[[0,1,3,4,2]],b['residual'],rtol=0,atol=1e-6)
    assert len(rows)==len(reference)
    save(g/'appearance.json',dict(routes=routes,groups=metrics,rows=len(rows),source=sha(Path(__file__))))
    for k,t in metrics.items():
        print(k,t['n'],'res/bias/center/absmean/gradient')
        print(np.round([t[z][:3] for z in ('residual','mean_color_bias','centered_residual','mean_pair_contrast','gradient')],2).T.tolist())
if __name__=='__main__':analyze()
