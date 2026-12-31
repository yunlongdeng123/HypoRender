"""Signed LPIPS diagnostic atlas. Only four selected crops leave the server.
Run on CPU after attribution_maps.py has produced CAM_FRONT_LEFT.json.
"""
import sys,json,os,argparse,io
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import attribution_maps as m
from attribution_maps import e,OUT,np,cv2,photo,sc,CAMS,ROOT
from PIL import Image
KEY='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
PALETTE=['247bdc','75d4ff','141b27','fa674b','ffe398']
GAP=4
W=340
def pool(full,small):
    # Integrate piecewise-constant layer cells over every 960-crop pixel.
    coord=np.arange(full+1)[:,None]
    lattice=np.arange(small+1)[None,:]*(full/small)
    coef=np.maximum(0.,np.minimum(coord[1:],lattice[:,1:])-np.maximum(coord[:-1],lattice[:,:-1]))
    assert np.max(np.abs(coef.sum(1)-1.))<1e-10
    return coef
def spatial(net,ph,features,gt,pred,valid,body):
    x,y=gt.copy(),pred.copy()
    x[~body]=128;y[~body]=128
    features.clear();score,=ph.lp(net,[x,y],valid)
    H,W=body.shape;heat=np.zeros(body.shape,'d')
    for value in features:
        grid=value[0].astype('d')
        h,w=grid.shape
        heat+=pool(H,h)@grid@pool(W,w).T
    assert abs(heat.mean()-score)<2.e-6
    return heat,score
def color(delta,lim):
    cmap=np.array([list(bytes.fromhex(s)) for s in PALETTE],float)
    return np.rint(np.stack([np.interp(delta,np.linspace(-lim,lim,5),v) for v in cmap.T],axis=-1)).astype('u1')
def border(mask):
    return mask&(cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)==0)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    scene,sources,refs,header=m.data()
    sys.path.insert(0,str(e.H/'init_eval'))
    import photo as ph
    assert ph.vis.WEIGHTS==header['weights'] and ph.torch.get_num_threads()==1
    net=ph.vis.network()
    assert not net.training and not ph.torch.cuda.is_initialized()
    features=[]
    def record(module,inputs,output):features.append(output[:,0].detach().cpu().numpy())
    hooks=[module.register_forward_hook(record) for module in net.lins]
    f=OUT/'CAM_FRONT_LEFT.json';previous=e.read(f)
    assert previous['header']==header
    assert e.sha(ROOT/'cohort/keys.json')==KEY
    keys={(x['actor'],x['raw']) for x in e.read(ROOT/'cohort/keys.json') if x['group']=='left_only'}
    rows=[r for r in previous['rows'] if (r['actor'],r['raw']) in keys]
    assert len(rows)==75
    entries=[];cells=[]
    for actor in ('a10','a1','a19','a23'):
        r=max((v for v in rows if v['actor']==actor),key=lambda v:v['score'][0]-v['score'][2])
        key=r['raw'],CAMS[1]
        meta,cut,body,core=next(z for z in photo.regions(scene,key) if z[0]['actor']==actor)
        assert core is not None and meta['region_hash']==r['hash']
        valid=scene['valid'][CAMS[1]][cut]
        im=sc.cv.frame(scene,sources,key)
        gt,ours,omni=[im[t][cut] for t in ('real','G10','Omni40')]
        mark=gt.copy()
        mark[border(body)]=[14,237,238]
        mark[border(core)]=[255,211,66]
        first,g=spatial(net,ph,features,gt,ours,valid,body)
        second,o=spatial(net,ph,features,gt,omni,valid,body)
        assert g==r['score'][0] and o==r['score'][2]
        diff=first-second
        expected=np.subtract(r['region'][0],r['region'][2]).sum(0)
        area=np.array([diff[mask].sum()/diff.size for mask in [core,body&~core,~body]])
        assert np.max(np.abs(expected-area))<2e-6
        entries.append(dict(actor=actor,raw=key[0],camera=key[1],xyxy=meta['xyxy'],G10=g,Omni40=o,
                  delta=g-o,heat_mean=float(diff.mean()),heat_check_max=float(np.max(np.abs(expected-area)))))
        cells.append([gt,ours,omni,mark,diff])
    for h in hooks:h.remove()
    # Shared signed scale. Robust clipping is for display only.
    p99=float(np.percentile(np.concatenate([np.abs(x[-1]).ravel() for x in cells]),99))
    lim=float(np.ceil(p99*10)/10)
    heights=[round(W*x[0].shape[0]/x[0].shape[1]) for x in cells]
    canvas=np.empty((sum(heights)+(len(heights)-1)*GAP,W*5+4*GAP,3),'u1')
    canvas[:]=[10,15,23];y=0
    for info,group,h in zip(entries,cells,heights):
        heat=group[-1]
        info.update(display_y=y,display_h=h,clipped=float(np.mean(np.abs(heat)>lim)))
        group[-1]=color(heat,lim)
        for j,im in enumerate(group):
            x=(W+GAP)*j
            canvas[y:y+h,x:x+W]=cv2.resize(im,(W,h),interpolation=cv2.INTER_LINEAR)
        y+=h+GAP
    output=io.BytesIO();Image.fromarray(canvas).save(output,'WEBP',lossless=True,method=5)
    data=output.getvalue();path=OUT/'attribution_panel.webp'
    assert np.array_equal(canvas,np.asarray(Image.open(io.BytesIO(data))))
    if a.verify:assert path.read_bytes()==data
    else:
        m.resources()
        assert path.resolve()==path
        path.write_bytes(data)
    stats=dict(sha256=e.digest(data),cohort=KEY,inputs=e.sha(f),code=e.sha(__file__),rows=entries,
         width=W,gap=GAP,columns=['Real','G10','Omni40','Real with body and core borders','G10 minus Omni40 signed LPIPS density'],
         border=dict(body='0e ed ee',core='ff d3 42'),color=dict(hex=PALETTE,knots=np.linspace(-lim,lim,5).tolist(),abs_p99=p99),
         rules=['Largest positive difference within each of four actors, left_only 75. No text labels inside the image.',
          'Shared original physical crop. Body box plus 12 pixels, at least 96 per dimension, clipped by shifting at image edges. Each row displayed at fixed width retaining aspect ratio.',
          'Only the LPIPS calculation uses neutral grey outside the body. The first three columns show unmasked RGB.',
          'Project each unpooled AlexNet distance grid to common crop-normalized coordinates by exact area overlap, sum five layers, subtract Omni from G10. Unclipped spatial mean reproduces the gap.',
          'Warm = larger distance in G10, blue = smaller. Common symmetric scale rounded up to tenths from the 99th percentile absolute value.'])
    print(m.save(OUT/'attribution_panel.json',stats,a.verify),len(data),stats,flush=True)
if __name__=='__main__':main()
