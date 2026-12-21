"""No model or CUDA call. Compare official parser inputs on the paired original trajectory."""
import os
import sys
import math
import hashlib
import resource
from types import SimpleNamespace
from queue import Queue
from textwrap import dedent

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import real
from real import D,T,J,sha,read,require
import cv2
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
U=J/'uniad'
sys.path[:0]=[str(T/'sparsedrive'),str(T/'vad'),str(U/'mmdetection3d-1.0.0rc6')]
import adapter
import views

L2E=views.L2E
REAR=read(U/'rear.json')['rear']
PIN={U/'serve.py':'88ad385f2f7c1d7cce2d314c0aae52327410f10b2895a89c9b32a6578ba01e10',
     U/'repo/tools/closeloop/dataparser.py':'c30c9c231c08bfa1c321e277a39406715a0411950d0cbeafe4a93c7620e3c7c7',
     U/'repo/tools/closeloop/e2e.py':'44a7bd614b5a8b953048e734a0cbc625ccb9cb31087ad16e2689d9cbf1187a30',
     T/'vad/views.py':'18d7e1fa790352e896efaac07d422c7df82acf1f09d55b599afaaa3679bfd18f',
     T/'sparsedrive/adapter.py':'bf0e27f7386b5a51a091a42933168ab7b2793c17bd320fd3e602e98da583cdb2'}


def uniad_parser():
    # Copy just the frozen parser and pre-forward service function into a fresh namespace.
    folder=U/'repo/tools/closeloop'
    raw=(folder/'dataparser.py').read_text()
    require(raw.count('.cuda()')==2,'unexpected transfers')
    ns=dict(cv2=cv2,math=math,np=np,Queue=Queue,L2E=L2E)
    exec(raw.replace('.cuda()',''),ns)
    specs='    cameras = '+(folder/'e2e.py').read_text().split('    cameras = ')[1].split('    os.makedirs(args.output')[0]
    exec(dedent(specs),ns)
    source='    def run(self,q):'+(U/'serve.py').read_text().split('    def run(self,q):')[1].split('        row=self.model(')[0]
    exec(dedent(source+'        return proc,data,meta\n'),ns)
    return ns


def uniad(ns,row,arm,first):
    agent=SimpleNamespace(cams=ns['cameras'],norm=ns['img_norm_cfg'],hist=ns['history'],parse=ns['parse_raw'],
                          token='test',last=-np.inf,zero=np.array(first['T_map_ego']),rear=REAR)
    v=row['variants'][arm]
    q=dict(row,timestamp=(row['timestamp_us']-first['timestamp_us'])*1e-6,
           views={k:dict(c,path=str(J/v['views'][k]['path'])) for k,c in row['rig'].items()})
    proc,data,meta=ns['run'](agent,q)
    require(hashlib.sha256(b''.join(m.tobytes() for m in proc[:3])).hexdigest()==v['bgr'],'BGR')
    require(all(not a.any() for a in proc[3:]),'rear')
    require(data['img'].shape==(1,6,3,900,1600) and torch.isfinite(data['img']).all(),'UniAD image')
    for i,k in enumerate(real.CV_ORDER):
        c=row['rig'][k]
        a,b=1600/480,900/320
        K=np.array([[a,0,.5*a-.5],[0,b,.5*b-.5],[0,0,1.]])@c['K']
        p=K@(np.linalg.inv(c['T_map_camera'])@row['T_map_ego']@L2E)[:3]
        require(np.allclose(p,meta['lidar2img'][i][:3],rtol=0,atol=1e-6),'UniAD projection')
    return hashlib.sha256(data['img'].numpy()).hexdigest(),np.r_[np.ravel(meta['lidar2img']),meta['can_bus']]


def parse(name,row,arm,first,ns):
    if name=='uniad':
        return uniad(ns,row,arm,first)
    if name=='vad':
        # VAD's public parser wrapper accepts only a fixed set of strings.
        data,m=views.prepare(dict(row,variants={'actual':row['variants'][arm]}),'actual',
                             np.linalg.inv(first['T_map_ego']),REAR)
        return m['image_sha256'],m['rig_can_sha256']
    data,m=adapter.parse(row,arm,first,REAR)
    return m['image_tensor_sha256'],data['projection_mat'].numpy()


if __name__=='__main__':
    assert __debug__
    for p,k in PIN.items():
        require(sha(p)==k,'drift '+str(p))
    views.setup(cpu=True)
    ns=uniad_parser()
    digests={}
    for name in ('uniad','vad','sparsedrive'):
        completed=[]
        for phase in real.PHASES:
            rows=real.frames(phase)
            for j in (0,11,15,26):
                row=rows[j]
                left,gl=parse(name,row,'real',rows[0],ns)
                right,gr=parse(name,row,'native',rows[0],ns)
                require(left!=right and np.array_equal(gl,gr),'image-only pair')
                completed.append(dict(raw=row['raw'],real=left,native=right))
        print(name,len(completed),resource.getrusage(0).ru_maxrss,flush=True)
        digests[name]=completed
    target=D/'real_parser.json'
    result=dict(index=sha(real.INDEX),source=sha(D/'real.py'),
        code=sha(D/'real_parser.py'),pins={str(k.relative_to(J)):v for k,v in PIN.items()},
        image_sha256=digests,matches_geometry=True,forward_count=0)
    if target.exists():
        previous=read(target)
        previous.pop('peak_rss_KiB')
        require(previous==result,'archived preprocessor comparison changed')
    else:
        real.world.write(target,dict(result,peak_rss_KiB=resource.getrusage(0).ru_maxrss))
