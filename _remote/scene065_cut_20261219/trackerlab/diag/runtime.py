"""Single-policy process. No actor data in the policy interface."""
import os, sys, random, copy, hashlib
from pathlib import Path
import cv2
import numpy as np
import torch

D = Path(__file__).resolve().parent
T, J, U = D.parent, D.parent.parent, D.parent.parent/'uniad'
sys.path[:0]=[str(T),str(J)]
from inputs import read

class Policy:
    def __init__(self, name, device):
        self.name, self.device = name, device
        assert name in ('vad','sd','uniad')
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)
        self.rear=read(U/'rear.json')['rear']
        cpu=device=='cpu'
        if cpu:
            assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
        else:
            assert device=='cuda' and torch.cuda.is_available()
            torch.cuda.set_per_process_memory_fraction(7040*2**20/torch.cuda.get_device_properties(0).total_memory)
        if name=='sd':
            sys.path.insert(0,str(T/'sparsedrive'))
            import adapter as sd
            self.sd=sd
            self.weight=sd.WEIGHTS_SHA
            self.model,_=sd.build(device)
            h=self.model.head
            bank='cached_feature cached_anchor metas mask confidence temp_confidence instance_id prev_id'
            self.attrs=[(h.det_head.instance_bank,bank),(h.map_head.instance_bank,bank),
                        (h.motion_plan_head.instance_queue,'metas prev_instance_id prev_confidence period instance_feature_queue anchor_queue prev_ego_status ego_period ego_feature_queue ego_anchor_queue')]
        elif name=='vad':
            sys.path.insert(0,str(T/'vad'))
            import bridge, views
            self.vad=bridge
            self.weight=bridge.WEIGHT
            assert views.signature()==read(T/'vad/input_check.json')['signature']
            self.model,meta=bridge.build()
            assert meta==read(T/'vad/cpu_check.json')['model']
            views.setup(cpu=cpu)
            if cpu:
                import cpu_stream
                cpu_stream.install(self.model)
            else:self.model.to(device)
            self.capture=[]
            self.model.pts_bbox_head.register_forward_hook(lambda *a:self.capture.append(bridge.decode(*a)))
            self.attrs=[(self.model,'prev_frame_info')]
        else:
            assert not cpu
            sys.path[:0]=[str(J/'trackwhy'),str(U)]
            import probe, pose101, serve
            pose101.activate()
            a=self.agent=serve.Agent()
            self.weight=serve.WEIGHT
            m=self.model=a.model.module
            self.trace=probe.install(m)
            self.attrs=[(a,'prev reference token zero last'),(m,'test_track_instances prev_bev prev_frame_info timestamp scene_token l2g_r_mat l2g_t'),
                        (m.track_base,'max_obj_id')]
        self.skip=False
        self.had_history=None
        if name!='sd':
            def change(mod,args,kw):
                assert 'prev_bev' in kw
                self.had_history=kw['prev_bev'] is not None
                if self.skip:
                    assert self.had_history
                    kw=dict(kw,prev_bev=None)
                    return args,kw
            self.model.pts_bbox_head.transformer.encoder.register_forward_pre_hook(change,with_kwargs=True)
        self.reset()

    def reset(self):
        if self.name=='sd':
            for obj,_ in self.attrs:obj.reset()
        if self.name=='vad':
            self.model.prev_frame_info.update(prev_bev=None,prev_pos=0,prev_angle=0,scene_token=None)
        if self.name=='uniad':
            self.agent.reset('scene065_diag')

    def snapshot(self):
        state=[{k:getattr(obj,k,None) for k in keys.split()} for obj,keys in self.attrs]
        return (copy.deepcopy(state),torch.get_rng_state(),np.random.get_state(),random.getstate(),
                torch.cuda.get_rng_state() if self.device=='cuda' else None)

    def restore(self,s):
        for (obj,_),attrs in zip(self.attrs,copy.deepcopy(s[0])):
            for key,val in attrs.items():setattr(obj,key,val)
        torch.set_rng_state(s[1])
        np.random.set_state(s[2])
        random.setstate(s[3])
        if s[4] is not None:torch.cuda.set_rng_state(s[4])

    @torch.no_grad()
    def run(self,frame,variant,first,skip=False):
        self.skip=skip
        self.had_history=None
        f=dict(frame,variants={'actual':variant})
        raw=f['raw']
        self.pre=None
        if self.name=='sd':
            x,w=self.sd.parse(f,'actual',first,self.rear)
            kw={k:[v] if k=='img_metas' else v.to(self.device).unsqueeze(0) for k,v in x.items()}
            o=self.model.forward(kw.pop('img'),**kw)[0]['img_bbox']
            v=self.sd.result(o)
            v['plan']=(np.array(v['plan'])-self.sd.M[:2,3]).tolist()
            sha=w['bgr_sha256']
        elif self.name=='vad':
            data,w=self.vad.prepare(f,'actual',np.linalg.inv(first['T_map_ego']),self.rear)
            self.capture.clear()
            out=self.model(return_loss=False,rescale=True,**data)[0]['pts_bbox']
            assert len(self.capture)==1
            v=dict(tracks=self.capture.pop(),plan=self.vad.plan(out))
            sha=w['bgr']
        else:
            # Exactly the relative seconds used by world.Scene.t. No target position in metadata.
            q={k:f[k] for k in ('raw','T_map_ego','speed','yaw_rate')}
            q['timestamp']=(f['timestamp_us']-first['timestamp_us'])*1.e-6
            q['views']={k:dict(f['rig'][k],path=str(J/item['path'])) for k,item in variant['views'].items()}
            for k,it in variant['views'].items():
                assert hashlib.sha256((J/it['path']).read_bytes()).hexdigest()==it['sha256']
            st=self.trace
            st.clear()
            st.update(keep=.35,active=.35)
            out=self.agent.run(q)
            assert out['pose_check']['max_error']<1e-4
            sha=out['bgr_sha256']
            v=dict(tracks=out['tracks'],plan=out['plan'])
            self.pre=[dict(id=int(st['post'][j]),label=int(st['labels'][j]),score=float(s),
                           box=st['box'][j,:2].tolist()) for j,s in enumerate(st['score']) if st['pre'][j]!=-2]
        assert sha==variant['bgr'] and np.isfinite(v['plan']).all()
        assert not skip or self.had_history
        return dict(v,raw=raw,bgr=sha,prev_bev=self.had_history)
