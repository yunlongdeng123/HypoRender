"""Passive replay of the native115 scene. All actor matching occurs after inference."""
import json,sys,os
from pathlib import Path
import numpy as np
import serve,torch
U=Path(__file__).resolve().parent
torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
sys.path.insert(0,str(U.parent))
import world,pose101
from audit_pose import rows
pose101.activate()
from projects.mmdet3d_plugin.core.bbox.util import denormalize_bbox

def cpu(t):return t.detach().cpu().numpy().copy()

def match(sc,row,cap,out):
    i=row['raw']
    T=sc.rear(i,row['actors']['ego'])
    A=T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
    xy={n:(np.array(p[:2])-T[:2,3])@A for n,p in dict(sc.log[i],**row['actors']).items()
        if n!='ego' and sc.dims[i][n][0]>2}
    keys=list(xy)
    d=np.linalg.norm(cap['box'][:,None,:2]-np.array(list(xy.values()))[None,:,:],axis=-1)
    dist=d[:,keys.index('a17')]
    nearest=d.argmin(axis=1)
    valid=cap['pre']!=-2
    car=valid&(cap['label']==0)
    hit=(dist<=2.5)&(nearest==keys.index('a17'))
    def row_for(mask,merit):
        ids=np.where(mask)[0]
        if not len(ids):return None
        j=int(ids[merit[ids].argmax()])
        return dict(q=j,box=cap['box'][j].tolist(),score=float(cap['score'][j]),car=float(cap['car'][j]),
            label=int(cap['label'][j]),d=float(dist[j]),nearest=keys[nearest[j]],
            before=int(cap['pre'][j]),after=int(cap['post'][j]),sleep=int(cap['sleep'][j]),
            active=bool(cap['active'][j]),topk=bool(cap['topk'][j]),kept=bool(cap['kept'][j]))
    best=row_for(car&hit,cap['score'])
    visible=row_for(car&hit&cap['kept']&(cap['score']>=.30),cap['score'])
    return dict(raw=i,xy=xy['a17'].tolist(),plan_max_error=float(np.max(np.abs(np.subtract(out['plan'],row['plan'])))),
        input_sha256=out['bgr_sha256'],queries=int(valid.sum()),near_cars=int((car&hit).sum()),front_pixels=row['sensor']['px']['a17'][1],
        best=best,visible=visible,near_all=row_for(valid&hit,cap['score']),
        closest_car=row_for(car,-dist),strongest_within5=row_for(car&(dist<=5),cap['score']),
        old_track=row_for((cap['pre']>=0)&car,-dist))

def main():
    sc=world.Scene()
    agent=serve.Agent()
    m=agent.model.module
    tracker=m.track_base
    old=tracker.update
    active=m.select_active_track_query
    cap={}
    def update(t,*args,**kwargs):
        cap.clear()
        cap.update(pre=cpu(t.obj_idxes),score=cpu(t.scores),label=cpu(t.pred_logits.argmax(-1)),
                   car=cpu(t.pred_logits[:,0].sigmoid()),box=cpu(denormalize_bbox(t.pred_boxes,m.bbox_coder.pc_range)))
        ret=old(t,*args,**kwargs)
        cap.update(post=cpu(t.obj_idxes),sleep=cpu(t.disappear_time))
        return ret
    def select(t,index,*args,**kwargs):
        cap['active']=cpu(index)
        ret=active(t,index,*args,**kwargs)
        order=np.where(cap['active'])[0][cpu(ret['bbox_index'])]
        cap['topk']=np.zeros_like(cap['active'])
        cap['kept']=np.zeros_like(cap['active'])
        cap['topk'][order]=True
        cap['kept'][order[cpu(ret['mask'])]]=True
        return ret
    tracker.update=update
    m.select_active_track_query=select
    for label in os.environ.get('TRACE_CASES','L1,base').split(','):
        root=U.parent/'work/native115'/label
        init=json.loads((root/'driver.json').read_bytes())
        assert agent.reset(init['token'])==init
        cfg=dict(label=label,weight=init['weight'],rollout_sha256=serve.sha(root/'rollout.json'),
                trace_sha256=serve.sha(Path(__file__)),new_score=tracker.score_thresh,filter_score=tracker.filter_score_thresh,
                miss=tracker.miss_tolerance,nms=m.bbox_coder.with_nms,max_num=m.bbox_coder.max_num,
                decode_score=m.bbox_coder.score_threshold,steps=[])
        for row,q in rows(sc,root):
            if q['raw']>95:break
            out=agent.run(q)
            assert out['bgr_sha256']==row['uniad']['bgr_sha256']
            assert out['tracks']==row['uniad']['tracks']
            rec=match(sc,row,cap,out)
            assert rec['plan_max_error']==0
            assert int(cap['kept'].sum())==len(out['tracks'])
            cfg['steps'].append(rec)
            print('trace',label,rec['raw'],rec['best'],flush=True)
        assert [x['raw'] for x in cfg['steps']]==list(range(0,96,5))
        cfg['peak_reserved_MiB']=out['reserved_MiB']
        path=U/('track_'+label+'.json')
        path.write_text(json.dumps(cfg,allow_nan=False,ensure_ascii=False))
        print('saved',path,flush=True)

if __name__=='__main__':main()
