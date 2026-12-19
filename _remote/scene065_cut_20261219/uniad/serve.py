"""One independent UniAD_SIM runtime. Stdin and stdout carry JSONL only."""
import sys,os,json,math,hashlib,traceback
from pathlib import Path
OUT=os.fdopen(os.dup(1),'w')
os.dup2(2,1)
import cv2,torch
cv2.setNumThreads(1)
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.get_device_properties(0).total_memory)
import numpy as np
for n,v in [('float',float),('int',int),('bool',bool),('complex',complex),('object',object)]:
    if n not in np.__dict__:setattr(np,n,v)
import mmdet3d.models
from mmdet.core.bbox.match_costs.builder import MATCH_COST
MATCH_COST.module_dict.pop('DiceCost', None)
from mmdet.models.builder import LOSSES
LOSSES.module_dict.pop('DiceLoss', None)

U=Path(__file__).resolve().parent
ROOT=U/'repo'
CK=U/'u.pth'
L2E=np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,1.8],[0.,0.,0.,1.]])
WEIGHT='6ff75dfae3a7aaa036e474cdf308ed8190d89dcb09445d9d63efb1931da1eee9'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def load():
    f=ROOT/'tools/closeloop/e2e.py'
    assert sha(f)=='44a7bd614b5a8b953048e734a0cbc625ccb9cb31087ad16e2689d9cbf1187a30'
    assert sha(f.with_name('dataparser.py'))=='c30c9c231c08bfa1c321e277a39406715a0411950d0cbeafe4a93c7620e3c7c7'
    assert sha(CK)==WEIGHT
    sys.path[:0]=[str(ROOT),str(f.parent)]
    src=f.read_text().split('    os.makedirs(args.output')[0]
    src='\n'.join(line for line in src.splitlines() if 'visualizer import' not in line)
    src+='\n    return model,cameras,img_norm_cfg,history,parse_raw,checkpoint\n'
    sys.argv=[str(f),'projects/configs/stage2_e2e/base_e2e.py',str(CK),'--launcher','none','--eval','bbox','--tmpdir',str(U/'tmp'),'--output',str(U/'tmp')]
    ctx=dict(__file__=str(f),__name__='policy_constructor')
    exec(compile(src,str(f)+'[constructor]','exec'),ctx)
    model,cams,norm,hist,parse,checkpoint=ctx['main']()
    ref=checkpoint['state_dict']
    current=model.module.state_dict()
    print('state keys',len(ref),len(current),'unexpected',sorted(set(ref)-set(current)),flush=True)
    assert all(torch.equal(x.cpu(),ref[k]) for k,x in current.items())
    return model,cams,norm,hist,parse
class Agent:
    def __init__(self):
        self.model,self.cams,self.norm,self.hist,self.parse=load()
        self.rear=json.loads((U/'rear.json').read_bytes())['rear']
        self.token=None

    def reset(self,token):
        mod=self.model.module
        mod.test_track_instances=None
        mod.prev_frame_info.update(prev_bev=None,scene_token=None,prev_pos=0,prev_angle=0)
        mod.prev_bev=None
        mod.track_base.clear()
        self.token=token
        self.zero=None
        self.last=-np.inf
        return dict(ok=True,token=token,weight=WEIGHT,plan_axes='right_forward_m',dt_s=.5)

    @torch.no_grad()
    def run(self,q):
        assert self.token is not None and q['timestamp']>self.last
        ego=np.asarray(q['T_map_ego'],dtype=float)
        assert ego.shape==(4,4) and np.isfinite(ego).all()
        if self.zero is None:self.zero=ego
        rel=np.linalg.inv(self.zero)@ego
        x,y,z=rel[:3,3]
        yaw=math.atan2(rel[1,0],rel[0,0])
        cams=dict(self.rear)
        imgs={k:np.zeros((320,480,3),np.uint8) for k in cams}
        for c in self.cams[:3]:
            item=q['views'][c[4:].lower()]
            im=cv2.imread(item['path'])
            if im is None:raise FileNotFoundError(item['path'])
            imgs[c]=im
            a,b=1600/im.shape[1],900/im.shape[0]
            K=np.array([[a,0,.5*a-.5],[0,b,.5*b-.5],[0,0,1.]])@item['K']
            intr=dict(W=800,H=450,cx=K[0,2]/2,cy=K[1,2]/2,fovx=2*math.atan(800/K[0,0]),fovy=2*math.atan(450/K[1,1]))
            cams[c]=dict(intrinsic=intr,l2c=(np.linalg.inv(item['T_map_camera'])@ego@L2E).tolist())
        info=dict(timestamp=q['timestamp'],ego_rot=[0.,-yaw,0.],ego_pos=[-y,-z,x],
                  ego_velo=q['speed'],ego_steer=0.,accelerate=0.,steer_rate=-q['yaw_rate'],command=2,cam_params=cams)
        data=self.parse(({'rgb':imgs},info),self.cams,self.norm,self.hist)
        proc=data.pop('raw_imgs')
        meta=data['img_metas'][0][0]
        meta['scene_token']=self.token
        meta['can_bus'][-1]=math.degrees(yaw)
        T=np.linalg.inv(self.zero@L2E)@ego@L2E
        for key,v in [('l2g_t',T[:3,3]),('l2g_r_mat',T[:3,:3].T)]:
            data[key]=data[key].new_tensor(v.copy())
        row=self.model(return_loss=False,rescale=True,**data)[0]
        plan=row['planning']['result_planning']['sdc_traj'][0].detach().cpu().numpy()
        assert plan.shape==(6,2) and np.isfinite(plan).all()
        self.last=q['timestamp']
        result=dict(ok=True,raw=q['raw'],plan=plan.tolist(),speed=q['speed'],
                    bgr_sha256=hashlib.sha256(b''.join(x.tobytes() for x in proc[:3])).hexdigest(),
                    reserved_MiB=torch.cuda.max_memory_reserved()/2**20,tracks=[])
        if row.get('boxes_3d') is not None:
            boxes=row['boxes_3d'].tensor.detach().cpu().tolist()
            result['tracks']=[dict(box=b,score=float(s),label=int(k),id=int(i)) for b,s,k,i in zip(
                boxes,row['scores_3d'],row['labels_3d'],row.get('track_ids',[-1]*len(boxes)))]
        return result

def main():
    agent=Agent()
    for line in sys.stdin:
        try:
            q=json.loads(line)
            if q['op']=='reset':ret=agent.reset(q['token'])
            elif q['op']=='step':ret=agent.run(q)
            elif q['op']=='stop':break
            else:raise ValueError('unknown op')
            resp=json.dumps(ret,allow_nan=False)
        except Exception as ex:
            agent.token=None
            traceback.print_exc()
            resp=json.dumps(dict(ok=False,error=str(ex)))
        print(resp,file=OUT,flush=True)
if __name__=='__main__':main()
