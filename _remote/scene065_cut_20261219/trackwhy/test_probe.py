"""CPU plumbing check on small test tensors. No checkpoint or neural network."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import ast
import sys
import importlib.util
from types import SimpleNamespace as NS
import torch
import numpy as np
from probe import D,M,TRACKER,install,read,sha,write

def make_model():
    tree=ast.parse(TRACKER.read_text())
    tree.body=[v for v in tree.body if isinstance(v, ast.ClassDef) and v.name=='RuntimeTrackerBase']
    ns={'Instances':object}
    exec(compile(tree,str(TRACKER),'exec'),ns)
    tracker=ns['RuntimeTrackerBase'](.4,.35,5)
    attr='projects.mmdet3d_plugin.core.bbox.util'
    spec=importlib.util.spec_from_file_location(attr, M/'core/bbox/util.py')
    util=importlib.util.module_from_spec(spec)
    sys.modules[attr]=util
    spec.loader.exec_module(util)
    def select(t,index):
        order=t.scores[index].argsort(descending=True)
        return dict(bbox_index=order,mask=torch.ones_like(order,dtype=torch.bool))
    def motion(outs_track):
        return None,dict(track_scores=outs_track['scores_3d'][None])
    def occ(out):
        score=out['track_scores']
        logits=torch.zeros(1,score.shape[1],1,200,200)
        pred=logits.sigmoid()*score[:,:,None,None,None]
        return dict(pred_ins_logits=logits,pred_ins_sigmoid=pred,
                    seg_out=(pred.max(1)[0]>.1).long().unsqueeze(2))
    return NS(training=False, track_base=tracker,select_active_track_query=select,
              motion_head=NS(forward_test=motion),occ_head=NS(forward_test=occ,
              test_with_track_score=True,test_seg_thresh=.1),
              bbox_coder=NS(with_nms=False,max_num=300,score_threshold=0.,pc_range=None))

class Queries:
    def __init__(self):
        self.obj_idxes=torch.tensor([0,1,-2])
        self.disappear_time=torch.zeros(3,dtype=torch.long)
        self.pred_boxes=torch.zeros((3,10))
        self.pred_boxes[:,7]=1.
    def __len__(self): return 3

def main():
    ref=read(D/'audit.json')['cases']['native115/L1']['steps'][12:18]
    arms={}
    for key,keep,active in [('default',.35,.35),('keep',.12,.35),('forward',.12,.12)]:
        model=make_model()
        cap=install(model)
        q=Queries()
        rows=[]
        for rec in ref:
            cap.clear();cap.update(keep=keep,active=active)
            b=rec['best_before_filter']
            q.pred_logits=torch.full((3,10),-20.)
            q.pred_logits[:,0]=torch.logit(torch.tensor([b['score'],.85,.45]))
            q.scores=q.pred_logits.sigmoid().max(-1).values
            trk=model.track_base
            trk.update(q,None)
            idx=(q.obj_idxes>=0)&(q.scores>=trk.filter_score_thresh)
            sel=model.select_active_track_query(q,idx)
            ix=sel['bbox_index']
            t=dict(track_ids=q.obj_idxes[idx][ix],scores_3d=q.scores[idx][ix])
            _,motion=model.motion_head.forward_test(outs_track=t)
            model.occ_head.forward_test(motion)
            assert cap['ids'][0]==1 and (0 in cap['ids'])==(rec['raw']==60 or key=='forward')
            assert int(cap['post'][0])==(b['after'] if key=='default' else 0)
            assert int(cap['miss'][0])==(b['sleep'] if key=='default' else 0)
            assert cap['weighted'].shape==(len(cap['ids']),200,200)
            rows.append([rec['raw'],int(cap['post'][0]),int(cap['miss'][0]),cap['ids']])
        arms[key]=rows
    assert not torch.cuda.is_initialized()
    write(D/'test_probe.json',dict(scope='CPU synthetic adapter tests on stored ID 0 scores',
        model_calls=0,weights_loaded=False,preflight=sha(D/'preflight.json'),
        code=sha(D/'test_probe.py'),columns=['raw','id_after','miss','motion_ids'],arms=arms))
    print('CPU synthetic hook tests passed',sum(len(a) for a in arms.values()))

if __name__=='__main__':main()
