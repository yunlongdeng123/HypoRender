"""Coach the skeleton from original training images. Never load a held-out image."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import cv2
from torchvision.models.detection import keypointrcnn_resnet50_fpn

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'scene065_ped31_20261219'
STAGES={'four':[38,51,58,77],'clip':list(range(48,65)), 'all':list(range(199))}
PTH='fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'
EDGES=[(5,6),(6,8),(8,10),(5,7),(7,9),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]

def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def proj(p,r,trans):
    with np.load(BASE/f'runtime/cache/camera_{r:03}.npz') as z:
        return np.diag([4.,4.,1.])@z['k']@z['w2c'][:3]@trans@p['T_source_actor'][r]

def image(p,r,trans):
    assert r%5!=4 and p['present'][r]
    mat=proj(p,r,trans)
    xyz=np.array([[x,y,z,1] for x in [-.21,.21] for y in [-.20,.20] for z in [-.765,.765]])
    h=xyz@mat.T
    box=h[:,:2]/h[:,2:3]
    c=np.round(box.mean(0)).astype(int)
    height=np.ptp(box[:,1])
    radius=int(round(height*1.35))
    path=BASE/f'runtime/inputs/image/image_0/0065{r:03}.png'
    im=cv2.imread(str(path))
    assert im.shape==(1280,1920,3)
    x,y=np.maximum(c-radius,0)
    img=im[y:c[1]+radius,x:c[0]+radius]
    return img,np.array([x,y]),c,height,mat

def choose(det,offset,center,h):
    boxes=det['boxes'].cpu().numpy().reshape(-1,2,2)+offset
    scores=det['scores'].cpu().numpy()
    best=0; out=None
    for i,box in enumerate(boxes):
        d=np.linalg.norm((box.mean(0)-center)/h)
        scale=(box[1,1]-box[0,1])/h
        val=scores[i]*np.exp(-d*d*12-3*np.log(scale)**2)
        if d>.37 or not .45<scale<1.52 or val<.18 or val<=best:continue
        best=val
        out=(det['keypoints'][i,:,:2].cpu().numpy()+offset,det['keypoints_scores'][i].cpu().numpy(),float(scores[i]))
    return out

@torch.inference_mode()
def main(stage,out):
    out.mkdir(parents=True,exist_ok=False)
    p=np.load(BASE/'observations/poses.npz')
    trans=np.loadtxt(BASE/'runtime/inputs/transform_matrix.txt')
    path=ROOT/'assets/kp.pth'
    assert sha(path)==PTH
    net=keypointrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=640,max_size=960)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net=net.eval().cuda()
    rows=[]; images=[]; times=[]
    for r in STAGES[stage]:
        if r%5==4 or not p['present'][r]:continue
        im,off,c,height,mat=image(p,r,trans)
        start=time.perf_counter()
        det=net([torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float().cuda()/255])[0]
        obs=choose(det,off,c,height)
        times.append(time.perf_counter()-start)
        row=dict(raw=r,score=0.,projection=mat.tolist(),height=float(height))
        if obs:
            xy,conf,sc=obs
            row.update(score=sc,uv=xy.tolist(),quality=conf.tolist())
        rows.append(row)
        if stage=='four' or r in [48,51,55,58,63,136,138,140,176]:
            tile=cv2.resize(im,(300,300))
            a=tile.copy()
            if obs:
                uv=np.round((xy-off)*[300/im.shape[1],300/im.shape[0]]).astype(int)
                for l,k in EDGES:
                    cv2.line(a,tuple(uv[l]),tuple(uv[k]),(0,255,200) if min(conf[l],conf[k])>=1 else (80,120,220),2)
            cv2.putText(tile,f'raw{r:03} {row["score"]:.2f}',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),2)
            images.append(np.hstack([tile,a]))
    if images:cv2.imwrite(str(out/'preview.jpg'),np.vstack(images))
    receipt=dict(stage=stage,source='torchvision keypointrcnn_resnet50_fpn_coco',sha256=PTH,fit_only=True,
                 accepted=sum(r['score']>0 for r in rows),inputs=len(rows),seconds=sum(times),views=rows)
    (out/'pose.json').write_text(json.dumps(receipt,allow_nan=False))
    print({k:v for k,v in receipt.items() if k!='views'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=STAGES);p.add_argument('out',type=Path)
    args=p.parse_args();main(args.stage,args.out)
