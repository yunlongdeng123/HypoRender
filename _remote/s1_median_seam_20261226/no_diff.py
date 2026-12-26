"""Fixed support, fixed affine capacity. Compare with or without the sky difference loss.
Mixed training/test views never enter the fit. No model selection inside this script.
"""
from restrict import *
import forward
# Resolve baseline metric imports independently.
del sys.modules['control']
sys.path.insert(0,str(K/'seam'))
import seam as sm

def run():
    assert read(K/'records/forward.json')['source']==sha(K/'forward.py')
    forward.layers=supported
    try:data=forward.prepare()
    finally:forward.layers=layers
    cfg=read(K/'records/restrict.json')
    assert cfg['source']==sha(K/'restrict.py') and cfg['training']==tr
    assert [int(q[3,3]) for g,p,q in data]==cfg['samples']
    r,g,curve,_=solve(data)
    name='no_diff'
    digest,sensors=control.emit(name,r,g)
    with np.load(D/(name+'.npz')) as q:grid,heads=q['grid'],q['heads']
    folder=D/name;folder.mkdir(exist_ok=True)
    old=[q for q in read(D/'manifest_restrict.json')['views'] if q['model']=='supported']
    assert len(old)==117
    rows=[];stats={};sky=[]
    for i in sm.HELD:
        data={k:sm.source(sm.V[i,k]) for k in sm.CAM}
        pred=[{},{}]
        for k,c in sm.CAM.items():
            x,t=supported(i,c);fn=folder/f'{i:03}_{c}.png'
            a=apply(i,c,x,t,grid,heads)
            assert np.isfinite(a).all()
            y=np.rint(a[:,:,::-1].clip(0,1)*255).astype('B')
            assert cv2.imwrite(str(fn),y)
            ref=D/'supported'/fn.name
            assert sha(ref)==next(o['sha'] for o in old if o['raw']==i and o['camera']==c)
            pred[0][k]=sm.luma(y);pred[1][k]=sm.luma(cv2.imread(str(ref)))
            rows.append(dict(raw=i,camera=c,sha=sha(fn)))
        for k,j,label in ((3,1,'R_to_F'),(1,3,'F_to_R'),(2,1,'L_to_F'),(1,2,'F_to_L')):
            for attr in ['sky','road']:
                z=sm.strips(i,k,j,data,attr,[q[k] for q in pred])
                if z:stats.setdefault(label+'_'+attr,[]).append(z)
        sky.append(sm.sky_pairs(i,data,pred))
    save(D/'manifest_no_diff.json',dict(views=rows,source=sha(__file__)))
    effects={}
    for tag,pool in stats.items():
        effects[tag]={k:sm.mean(pool,k) for k in ('abs_effect','signed_effect','abs_boundary')}
        np.testing.assert_allclose(effects[tag]['abs_effect'][-1],read(K/'records/restrict_eval.json')['seam'][tag]['abs_effect']['mean'][-1],atol=1e-9,rtol=0)
        v=np.array([x['abs_effect'] for x in pool])
        effects[tag].update(n=len(pool),improved=int((v[:,2]<v[:,1]).sum()))
    print({k:np.round(v['abs_effect'],3) for k,v in effects.items()})
    save(K/'records/no_diff.json',dict(source=sha(__file__),parent=sha(K/'records/restrict.json'),manifest=sha(D/'manifest_no_diff.json'),
          training=tr,models={name:digest},sensors=sensors,iterations=curve,methods=['real','no_diff','supported'],seam=effects,
          sky={k:sm.mean(sky,k) for k in ('mae','signed','residual')}))
if __name__=='__main__':run()

