"""UniAD v1.0.1 global keep-alive ablation. No simulator labels in the policy."""
import os,sys,json
from pathlib import Path
import numpy as np
import torch,serve
from pose import PoseAgent
from pose101 import activate
activate()
U=serve.U
torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
class GateAgent(PoseAgent):
    def __init__(self):
        super().__init__()
        self.mode=os.environ.get('TRACK_GATE','both')
        assert self.mode in ('both','stay')
        tracker=self.model.module.track_base
        assert tracker.filter_score_thresh==.35 and tracker.score_thresh==.4
        tracker.filter_score_thresh=.12 if self.mode=='both' else .35
        previous=tracker.update
        def update(t,*args,**kwargs):
            gate=tracker.filter_score_thresh
            tracker.filter_score_thresh=.12
            try:
                ret=previous(t,*args,**kwargs)
                idx=t.obj_idxes>=0
                self.live={int(j):[float(s),int(h)] for j,s,h in zip(
                    t.obj_idxes[idx].tolist(),t.scores[idx].tolist(),t.disappear_time[idx].tolist())}
                return ret
            finally:tracker.filter_score_thresh=gate
        tracker.update=update
        motion=self.model.module.motion_head
        original=motion.forward_test
        def measured(*args,**kwargs):
            t=kwargs['outs_track']
            ids=t['track_ids'].tolist()
            scores=t['scores_3d'].tolist()
            assert len(ids)==len(scores)==len(t['track_query_embeddings'])
            y=original(*args,**kwargs)
            after=y[1]['track_scores'][0].detach().cpu().tolist()
            assert after==scores
            self.motion=ids
            return y
        motion.forward_test=measured

    def reset(self,token):
        return dict(**super().reset(token),gate=self.mode,keep_alive=.12,
                    active_gate=self.model.module.track_base.filter_score_thresh,new_score=.4)

    def run(self,q):
        self.motion=None
        out=super().run(q)
        assert self.motion==[x['id'] for x in out['tracks']]
        return dict(**out,gate=self.mode,live=self.live,motion_ids=self.motion)

def audit():
    sys.path.insert(0,str(U.parent))
    import world
    from audit_pose import rows
    sc=world.Scene()
    folder=U.parent/'work/native115/L1'
    dr=json.loads((folder/'driver.json').read_bytes())
    for mode in ['both','stay']:
        os.environ['TRACK_GATE']=mode
        ag=GateAgent()
        result=dict(init=ag.reset(dr['token']),code_sha256=serve.sha(Path(__file__)),
                    rollout_sha256=serve.sha(folder/'rollout.json'),steps=[])
        for row,q in rows(sc,folder):
            out=ag.run(q)
            assert out['bgr_sha256']==row['uniad']['bgr_sha256']
            delta=np.subtract(out['plan'],row['plan'])
            i=row['raw']
            target=next((t for t in out['tracks'] if t['id']==0),None)
            xy=(np.array(row['actors']['a17'][:2])-np.array(q['T_map_ego'])[:2,3])@np.array(q['T_map_ego'])[:2,:2]@np.array([[0.,1.],[-1.,0.]])
            miss=None if target is None else float(np.linalg.norm(xy-target['box'][:2]))
            step=dict(raw=i,plan=out['plan'],input_sha256=out['bgr_sha256'],peak=out['reserved_MiB'],
                delta_max_m=float(abs(delta).max()),delta_m=delta.tolist(),id0=out['live'].get(0),dist_m=miss,
                active=target is not None,id0_track=target,motion_ids=out['motion_ids'],
                reference_ids=[t['id'] for t in row['uniad']['tracks']])
            result['steps'].append(step)
            print('gate',mode,i,step['id0'],miss,step['delta_max_m'],out['motion_ids'],flush=True)
        assert [x['raw'] for x in result['steps']]==list(range(0,96,5))
        (U/f'gate_{mode}.json').write_text(json.dumps(result,allow_nan=False))
        del ag
        import gc
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    if os.environ.get('TRACK_AUDIT')=='1':audit()
    else:
        serve.Agent=GateAgent
        serve.main()
