"""Compare a same-exposure handoff against kept, unmodified ReCam windows."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from seam_check import docs, frame, weight, gradient, diff, KEEP, sha
from pickup_soft import put, save

FLOW_RADIUS = 9.
WIDTH = 8


def luminance(x):
    return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)


def remap(x,xy,method=cv2.INTER_LINEAR):
    return cv2.remap(x,xy,None,method,borderMode=cv2.BORDER_REFLECT_101)


def aligned(a,b,t):
    """Estimate a small mismatch between two predictions for the exact same camera and raw."""
    g,h = luminance(a),luminance(b)
    grid=np.indices(g.shape,dtype='f')[::-1].transpose(1,2,0).copy()
    def flow(x,y):
        op=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        op.setFinestScale(0)
        return op.calc(x,y,None)
    f=flow(g,h)
    d=flow(h,g)
    def side(im,other,v,u,w):
        pos=grid+v
        fb=np.linalg.norm(v+remap(u,pos),axis=2)
        radius=np.linalg.norm(v,axis=2)
        residual=diff(im,remap(other,pos))
        conf=np.exp(-np.square(fb/1.65)-np.square(residual/30.))
        conf*=np.clip((FLOW_RADIUS-radius)/2.,0,1)
        conf=cv2.GaussianBlur(conf,(5,5),1)
        safe=v*np.minimum(1,FLOW_RADIUS/np.maximum(.001,radius))[...,None]*conf[...,None]
        p=grid-w*safe
        p=grid-w*remap(safe,p)
        return remap(im,p,cv2.INTER_CUBIC),float(conf.mean()),float(np.linalg.norm(p-grid,axis=2).max())
    left,ca,da=side(a,b,f,d,t)
    right,cb,db=side(b,a,d,f,1-t)
    return cv2.addWeighted(left,1-t,right,t,0),dict(confidence=(ca+cb)/2,max_warp_px=max(da,db))


def check(root,case,dest):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    merged,native,rows,windows,local,pins=docs(root,case,KEEP)
    cut=merged['join']['first_of_second']
    out=dest/case
    out.mkdir(exist_ok=True,parents=True)
    table=[]
    selected=[]
    context=[]
    for i,cur in enumerate(merged['rows']):
        assert cur['raw']==i
        if not cut-5<=i<=cut+4:
            selected.append(cur)
            continue
        cond,_,views=frame(i,cut,native,rows,windows,None,case)
        curview=views['recam']
        a,b=curview['a'],curview['b']
        t=weight(i,cut,WIDTH)
        metadata={}
        if 0<t<1:
            rgb,metadata=aligned(a,b,t)
            assert metadata['max_warp_px']<=FLOW_RADIUS+.01
            filename=out/f'raw{i:03d}.png'
            selected.append(dict(raw=i,path=str(filename),sha256=put(filename,rgb)))
            context.append(i)
        else:
            selected.append(cur)
            rgb=curview['hard']
        curview['aligned']=rgb
        if i>cut-5:
            quiet=cv2.erode((diff(cond,prevcond)<=3).astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
            parent=.5*(diff(a,prev['a'])+diff(b,prev['b']))
            ref=(1-t)*gradient(a)+t*gradient(b)
            row=dict(raw=i,weight=t,flow=metadata,within=float(parent.mean()))
            for key in ('hard','soft8','aligned'):
                image=curview[key]
                d=diff(image,prev[key])
                row[key]=dict(mae=float(d.mean()),excess=float((d-parent).mean()),
                              quiet_excess=float((d-parent)[quiet].mean()),
                              edge_loss=float(1.-gradient(image).mean()/ref.mean()),
                              nearest=float(min(diff(image,a).mean(),diff(image,b).mean())),
                              condition_mae=float(diff(cond,image).mean()))
            table.append(row)
        prev,prevcond=curview,cond
    assert context==list(range(cut-4,cut+4)) and len(selected)==199
    assert all(sha(r['path'])==r['sha256'] and r['raw']==i for i,r in enumerate(selected))
    stats={}
    for key in ('hard','soft8','aligned'):
        stats[key]={k:max(r[key][k] for r in table) for k in table[0][key]}
        stats[key]['cut_mae']=table[4][key]['mae']
    record=dict(case=case,method='aligned',camera='front',checkpoint=merged['checkpoint'],
                frames=199,rows=selected,source=pins['merge'],pins=pins,cut=cut,
                code=sha(__file__),changes=context,diagnostics=table,peaks=stats,
                note='Two independent predictions at identical physical exposure. 8 same-raw mixes. No time interpolation.')
    save(out/'complete.json',record)
    print(case,stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('case',choices=['a9_speed','ego_right_1','a7_delete'])
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    check(args.root.resolve(),args.case,args.dest.resolve())
