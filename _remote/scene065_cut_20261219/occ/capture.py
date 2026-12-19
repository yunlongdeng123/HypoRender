"""Read-only, exact replay of UniAD. No simulated actors or occupancy labels enter the policy."""
import sys, json, os
from pathlib import Path
O=Path(__file__).resolve().parent
J=O.parent
U=J/'uniad'
sys.path[:0]=[str(U),str(J)]
import serve, torch, numpy as np, world, pose101
from audit_pose import rows
torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
pose101.activate()
def extract(t):
    return t.detach().cpu().numpy().copy()
def main():
    sc=world.Scene()
    agent=serve.Agent()
    mod=agent.model.module
    occ,plan=mod.occ_head,mod.planning_head
    cap={}
    f=occ.forward_test
    def track_occ(*a,**kw):
        r=f(*a,**kw)
        cap['mask']=extract(r['seg_out'])[0,:,0]
        cap['scores']=extract(r['pred_ins_sigmoid'].max(1)[0])[0]
        cap['queries']=r['pred_ins_sigmoid'].shape[1]
        assert np.array_equal(cap['scores']>occ.test_seg_thresh,cap['mask'])
        return r
    occ.forward_test=track_occ
    original=plan.collision_optimization
    def trace(t,mask):
        cap['pre']=extract(t)[0]
        assert np.array_equal(cap['mask'],extract(mask)[0,:,0])
        ret=original(t,mask)
        cap['shared']=ret is t
        cap['post']=extract(ret)[0]
        return ret
    plan.collision_optimization=trace
    def observe(m,args,kw):
        cap['shape']=list(kw['img'].shape)
        cap['keys']=sorted(kw)
        cap['command']=int(kw['command'][0].item())
    mod.register_forward_pre_hook(observe,with_kwargs=True)
    for name in os.environ.get('CASES','diff115,native115,clean115').split(','):
        root=J/'work'/name/'L1'
        init=world.read(root/'driver.json')
        assert agent.reset(init['token'])==init
        cfg=dict(branch=name,model=init['weight'],source=serve.sha(root/'rollout.json'),
            capture=serve.sha(Path(__file__)),occ_head=bool(mod.with_occ_head),
            optimize=plan.use_col_optim,training=plan.training,radius=plan.occ_filter_range,
            threshold=occ.test_seg_thresh,track_weighted=occ.test_with_track_score,
            cameras=agent.cams,norm={k:np.asarray(v).tolist() for k,v in agent.norm.items()},steps=[])
        for r,q in rows(sc,root):
            i=q['raw']
            if r['uniad'].get('diffused_front'):q['views']['front']['path']=str(root/f'raw{i:03}'/'recam.png')
            cap.clear()
            out=agent.run(q)
            assert out['bgr_sha256']==r['uniad']['bgr_sha256']
            assert out['tracks']==r['uniad']['tracks'] and out['plan']==r['plan']
            rec=dict(raw=i,bgr=out['bgr_sha256'],plan=out['plan'],keys=cap['keys'],shape=cap['shape'],command=cap['command'],
                     tracks=len(out['tracks']),occ_queries=cap.get('queries',0),entered='pre' in cap,unchanged=cap.get('shared'))
            if 'pre' in cap:
                assert cap['post'].tolist()==out['plan']
                rec.update(before=cap['pre'].tolist(),mask_counts=cap['mask'].sum((1,2)).tolist())
                np.savez_compressed(O/(name+f'_{i:03}.npz'),mask=cap['mask'].astype(np.uint8),scores=cap['scores'])
            cfg['steps'].append(rec)
            print('CAPTURE',name,i,rec['occ_queries'],rec['unchanged'],flush=True)
        assert [x['raw'] for x in cfg['steps']]==list(range(0,96,5))
        cfg['peak_MiB']=out['reserved_MiB']
        world.write(O/(name+'_capture.json'),cfg)
if __name__=='__main__':main()
