"""Cropped-view-only follow-up. Condition on glass from raw010 projected into the actual current support."""
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
from lamp_geometry import red,review
import bound
from bound import D,q

def guide(photo,mask):
    # Select glass well above the high-mounted lamp. No body, road or lighting below y=113.
    # Place fixed glass inside the connected visible sheet, without changing image 1 or output geometry.
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    use=1+np.argmax(stats[1:,4])
    visible=(labels==use)
    assert visible[-1].any() and visible.sum()>.98*mask.sum()
    y,x=np.indices(mask.shape,dtype=np.float32)
    left=np.argmax(visible,axis=1)
    right=mask.shape[1]-1-np.argmax(visible[:,::-1],axis=1)
    cols=np.where(visible.any(1))[0]
    t=np.clip((y-cols.min())/max(1,cols.max()-cols.min()),0,1)
    u=np.clip((x-left[:,None])/np.maximum((right-left)[:,None],1),0,1)
    # Curved roof trim, followed by the tinted reflective glass.
    sx=231+148*u+6*t
    sy=np.clip(66+46*t+3*(u-.5)**2,66,112)
    sample=cv2.remap(photo,sx.astype('float32'),sy.astype('float32'),cv2.INTER_LINEAR)
    assert not red(sample)
    layer=np.where(visible[...,None],sample,127).astype('uint8')
    return np.asarray(Image.fromarray(layer).resize(q.DIMS,Image.Resampling.LANCZOS))

def prepare(folder):
    orig=D/'pe'
    plan=q.read(orig/'manifest.json')
    j=next(k for k in plan['jobs'] if k['raw']==95)
    b=j['new_source_binding']
    pefile=D/'prompts/raw095.json'
    assert b['pe_sha256']==q.sha(pefile)
    pe=q.read(pefile)
    assert pe['inputs']==[q.sha(orig/'raw095.png'),q.sha(orig/'a17_fixed.png')]
    assert pe['answer']['rewritten_prompt']==j['prompt']
    proof=q.read(orig/'raw095.json')
    assert q.sha(orig/'raw095.json')==b['proof'] and proof['clipped']
    assert q.sha(Path(proof['source']))==proof['source_sha256']
    for suffix in ('.png','.json','_support.png'):
        q.store(folder/('raw095'+suffix),(orig/('raw095'+suffix)).read_bytes())
    assert q.sha(folder/'raw095.png')==b['input_sha256']
    with Image.open(orig/'raw095_support.png') as m:
        weights=np.asarray(m)
    assert q.digest(weights)==proof['mask_sha256']
    x,y,u,v=proof['crop']
    ref=guide(q.load_image(orig/'a17_fixed.png'),weights[y:v,x:u]>0)
    refpath=folder/'glass.png'
    q.png(refpath,ref)
    b.update(raw010_original_sha256=b['fixed_reference_sha256'],fixed_reference_sha256=q.sha(refpath),
             guide_sha256=q.sha(Path(__file__)),reference_area='raw010 glass only x231..385 y66..112')
    # Retain actual PE appearance and background clauses. Override incompatible visibility clauses.
    paint=j['prompt'].split("paint finish (")[1].split("),")[0]
    background='Keep the plain neutral gray background'+j['prompt'].split('Keep the plain neutral gray background')[1]
    j['prompt']=('In <image1>, sharpen only the extremely close cropped upper rear glass surface, which fills '
                 'the bottom edge. Transfer only the dark tinted glass texture and the narrow roof trim with '
                 +paint+' from <image2>. Keep the exact silhouette in <image1>, same contour touching the '
                 'bottom edge, same apparent size, same position. Only the upper part of the window is inside '
                 'the frame. No lower body is visible. Retain exclusively cool blue-gray and neutral gray tones. '
                 +background)
    plan['jobs']=[j]
    plan['references']={'a17':refpath.name}
    q.save(folder/'manifest.json',plan)
    print('glass prepared',j['raw'],q.sha(refpath),flush=True)

if __name__=='__main__':
    folder=D/'glass'
    if sys.argv[1]=='prepare':
        prepare(folder)
    else:
        bound.prepare=prepare
        bound.finish(folder)
        review('glass')
        from conditional import choose
        choose('glass')

