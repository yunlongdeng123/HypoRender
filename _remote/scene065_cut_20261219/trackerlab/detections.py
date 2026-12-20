"""SSDLite detector only. The detector reads RGB and the frozen RGB index, never labels or tracks."""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import hashlib
import json

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights

HERE=Path(__file__).resolve().parent
J=HERE.parent
WEIGHTS=Path(torch.hub.get_dir())/'checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
WEIGHT_SHA='a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'
TIMES=[45,60,75,95]
SOURCES=('actual','native','clean','nine')
FLOOR=.05

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path,doc):
    data=(json.dumps(doc,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.exists():
        require(path.read_bytes()==data,'non-reproducible '+path.name)
        return
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)

def load():
    require(sha(WEIGHTS)==WEIGHT_SHA,'wrong weights')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=91).eval().cpu()
    model.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True),strict=True)
    require(all(p.device.type=='cpu' for p in model.parameters()),'must be CPU')
    label=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta['categories'].index('car')
    require(label==3 and model.score_thresh<FLOOR,'model settings')
    return model,label

def read(view,stretch):
    p=J/view['path']
    require(J in p.resolve().parents and sha(p)==view['sha256'],'unbound RGB')
    img=cv2.imread(str(p),cv2.IMREAD_COLOR)
    require(img.shape==(320,480,3) and img.dtype==np.uint8,'resolution')
    if stretch:
        img=cv2.resize(img,(1600,900),interpolation=cv2.INTER_LINEAR)
        require(hashlib.sha256(img.tobytes()).hexdigest()==view['bgr'],'BGR verification')
    return img

@torch.inference_mode()
def predict(model,label,bgr):
    h,w=bgr.shape[:2]
    rgb=torch.from_numpy(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div_(255.)
    pred,=model([rgb])
    keep=(pred['labels']==label)&(pred['scores']>=FLOOR)
    xyxy=pred['boxes'][keep].double()*torch.tensor([480/w,320/h,480/w,320/h],dtype=torch.float64)
    values=torch.cat((xyxy,pred['scores'][keep,None].double()),dim=1)
    require(bool(torch.isfinite(values).all()),'nonfinite')
    boxes=values.tolist()
    for l,t,r,b,s in boxes:
        require(0<=l<r<=480 and 0<=t<b<=320 and FLOOR<=s<=1,'invalid car')
    return boxes

def execute(probe):
    src=HERE/'inputs.json'
    stream=json.loads(src.read_bytes())
    require(stream['schema']=='trackerlab-1' and stream['code']==sha(HERE/'inputs.py'),'input manifest')
    frames=stream['frames']
    require([r['raw'] for r in frames]==list(range(0,96,5)),'history')
    version=torchvision.__version__.split('+')[0]
    require(version in ('0.22.1','0.17.2'),'unexpected torchvision version')
    suffix='' if version=='0.22.1' else '_v017'
    proof=HERE/f'detections{suffix}_probe.json'
    if not probe:
        archive=json.loads(proof.read_bytes())
        require(archive['index_sha256']==sha(src) and archive['code']==sha(Path(__file__)),'probe out of date')
    model,label=load()
    cases={}
    memo={}
    for stretch in (True,False):
        for variant in SOURCES:
            name=variant if stretch else variant+'480'
            rows=cases[name]=[]
            for frame in frames:
                i=frame['raw']
                if probe and i not in TIMES:
                    continue
                v=frame['variants'][variant]['views']['front']
                bgr=read(v,stretch)
                key=(v['sha256'],stretch)
                if key not in memo:
                    memo[key]=predict(model,label,bgr)
                rows.append(dict(raw=i,boxes=memo[key]))
            print(name,len(rows),'ticks',sum(len(r['boxes']) for r in rows),'boxes',flush=True)
            if probe:
                require(all(any(b[-1]>=.30 for b in r['boxes']) for r in rows),'probe lacks cars')
            else:
                require([r for r in rows if r['raw'] in TIMES]==archive['cases'][name],'probe mismatch')
    data=dict(code=sha(Path(__file__)),model='ssdlite320_mobilenet_v3_large',weights='COCO_V1',
        weights_sha256=WEIGHT_SHA,index_sha256=sha(src),torch=torch.__version__,torchvision=torchvision.__version__,
        opencv=cv2.__version__,device='cpu',threads=2,camera='front',class_id=label,score_floor=FLOOR,
        model_postprocess=dict(score_thresh=model.score_thresh,nms_thresh=model.nms_thresh,
            detections_per_img=model.detections_per_img,topk_candidates=model.topk_candidates),
        box_format='xyxy_score',size=[480,320],pre_resize=[1600,900],no_pre_resize_suffix='480',
        actual_calls=len(memo),verified_probe=None if probe else sha(proof),cases=cases)
    path=proof if probe else HERE/f'detections{suffix}.json'
    save(path,data)
    print(path.name,len(memo),'distinct CPU forwards',sha(path))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--probe',action='store_true')
    execute(parser.parse_args().probe)
