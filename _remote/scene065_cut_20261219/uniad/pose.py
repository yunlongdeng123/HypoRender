"""Experimental live UniAD_SIM adapter with signed inter-frame ego odometry."""
import json,sys
import numpy as np
import serve

class PoseAgent(serve.Agent):
    def __init__(self):
        super().__init__()
        model=self.model.module
        original=model.get_bevs
        def checked(img,metas,*args,**kwargs):
            can=metas[0]['can_bus']
            delta=np.array([can[0],can[1],can[-1]])
            err=float(np.max(np.abs(delta-self.expected)))
            has_prev=kwargs.get('prev_bev') is not None
            self.check=dict(raw=self.raw,history=has_prev,actual=delta.tolist(),
                expected=self.expected.tolist(),max_error=err,units=['m','m','deg'])
            print('pose_check',json.dumps(self.check,allow_nan=False),file=sys.stderr,flush=True)
            if has_prev!=(self.prev is not None) or not np.isfinite(err) or err>1e-4:
                raise RuntimeError('BEV motion mismatch '+str(self.check))
            return original(img,metas,*args,**kwargs)
        model.get_bevs=checked

    def reset(self,token):
        self.prev=None
        self.reference=None
        return dict(**super().reset(token),odometry='signed_pose_delta')

    def run(self,q):
        self.check=None
        self.raw=q['raw']
        T=np.array(q['T_map_ego'])
        if self.reference is None:self.reference=T
        local=np.linalg.solve(self.reference,T)
        current=np.array([*local[:2,3],np.degrees(np.arctan2(local[1,0],local[0,0]))])
        self.expected=np.zeros(3) if self.prev is None else current-self.prev
        # UniAD_SIM tracks prev_bev separately from the CAN history marker.
        model=self.model.module
        model.prev_frame_info['prev_bev']=model.prev_bev
        out=super().run(q)
        if self.check is None:raise RuntimeError('BEV hook not reached')
        self.prev=current
        return dict(**out,pose_check=self.check)

if __name__=='__main__':
    serve.Agent=PoseAgent
    serve.main()
