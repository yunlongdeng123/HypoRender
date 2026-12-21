"""CPU Keypoint R-CNN on rectified, associated training crops; scene 065 selection adapted to 692."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from prepare_actor import ROOT, TARGET, SOURCE, STAGES, sha, dump

PTH='fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'

def choose(det,offset,center,h,linked):
    boxes=det['boxes'].cpu().numpy().reshape(-1,2,2)+offset
    scores=det['scores'].cpu().numpy()
    best=0; out=None
    a,b=linked[:2],linked[2:]
    for i,box in enumerate(boxes):
        d=np.linalg.norm((box.mean(0)-center)/h)
        scale=(box[1,1]-box[0,1])/h
        area=np.maximum(0,np.minimum(box[1],b)-np.maximum(box[0],a)).prod()
        iou=area/(np.prod(b-a)+np.prod(box[1]-box[0])-area)
        val=scores[i]*np.exp(-d*d*12-3*np.log(scale)**2)
        if d>.37 or not .45<scale<1.52 or val<.18 or iou<.30 or val*iou<=best:continue
        best=val*iou
        out=(det['keypoints'][i,:,:2].cpu().numpy()+offset,det['keypoints_scores'][i].cpu().numpy(),float(scores[i]),float(iou))
    return out

@torch.inference_mode()
def main(stage):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(692)
    cv2.setNumThreads(1)
    path=ROOT.parents[1]/'scene065_smpl31_20261219/assets/kp.pth'
    assert sha(path)==PTH
    d=json.loads((ROOT/'inputs.json').read_bytes())
    assert d['target']==TARGET and d['source']==SOURCE
    net=keypointrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=640,max_size=960)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net.eval()
    rows=[]; times=[]
    cache=ROOT/'cache'
    cache.mkdir(exist_ok=True)
    for sample in d['candidates']:
        r=sample['raw']
        assert r%5!=4
        if r not in STAGES[stage]:continue
        p=ROOT/'inputs'/f'{r:03d}.png'
        assert sample['sha']==sha(p)
        key=hashlib.sha256((sha(Path(__file__))+PTH+torch.__version__+json.dumps(sample)).encode()).hexdigest()
        fp=cache/(key+'.json')
        if fp.exists():
            rows.append(json.loads(fp.read_bytes()))
            continue
        im=cv2.imread(str(p))
        start=time.perf_counter()
        det=net([torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255])[0]
        obs=choose(det,np.array(sample['origin']),np.array(sample['center']),sample['height'],np.array(sample['box']))
        times.append(time.perf_counter()-start)
        row=dict(**sample,score=0.)
        if obs:
            xy,conf,sc,iou=obs
            row.update(score=sc,uv=xy.tolist(),quality=conf.tolist(),iou=iou)
        dump(fp,row)
        rows.append(row)
        print('raw',r,row['camera'], round(row['score'],3),round(row.get('iou',0.),3),round(times[-1],2),flush=True)
    receipt=dict(stage=stage,source='torchvision keypointrcnn_resnet50_fpn_coco',sha256=PTH,fit_only=True,
                 inputs_sha=sha(ROOT/'inputs.json'),detector_sha=sha(Path(__file__)),torch=torch.__version__,
                 accepted=sum(r['score']>0 for r in rows),inputs=len(rows),views=rows)
    dest=ROOT/stage
    dest.mkdir(exist_ok=True)
    dump(dest/'pose.json',receipt)
    print({k:v for k,v in receipt.items() if k!='views'},sum(times))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=STAGES)
    args=p.parse_args();main(args.stage)

