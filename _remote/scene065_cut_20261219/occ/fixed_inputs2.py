"""Replay the same history with only cross-view-corrected decision RGB replacing the front ReCam image."""
from pathlib import Path
import sys
O=Path(__file__).resolve().parent
J=O.parent
U=J/'uniad'
sys.path[:0]=[str(U),str(J)]
import serve,torch,numpy as np,world,pose101
from audit_pose import rows
from review import check_tracks
from run import Tracker
torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
pose101.activate()

def controls(sc,seq,r,plan):
    i=r['raw']
    ctrl=Tracker()
    ctrl.set_plan(plan,r['actors']['ego'],r['speed'])
    ctrl.acc=seq[i-1]['applied']['accel']
    ctrl.steer=seq[i-1]['applied']['steer']
    return ctrl.command(r['actors']['ego'],r['speed'],0,sc.t[i+1]-sc.t[i])

def hits(sc,r,mask):
    g=np.arange(200)*.5-49.75
    xy=np.stack(np.meshgrid(g,g),axis=-1)
    i=r['raw']
    e=sc.rear(i,r['actors']['ego'])
    origin=e[:2,3]
    axis=e[:2,:2]@np.array([[0.,1.],[-1.,0.]])
    num=[];total=[]
    for t in range(5):
        j=i+5*t
        a=sc.cut[j]
        center=(a[:2]-origin)@axis
        rotation=world.rot(a[2]).T@axis
        half=.5*np.array(sc.dims[j]['a17'][:2])
        inside=(abs((xy-center)@np.linalg.inv(rotation))<=half).all(-1)
        total.append(int(inside.sum()))
        num.append(int(mask[t][inside].sum()) if mask is not None else 0)
    return num,total

def main():
    case='diff115'
    src=J/'work'/case/'L1'
    version='inputs2'
    corr=J/'mvcheck'/version
    receipt=world.read(corr/'metrics.json')
    assert receipt['protect_all'] and receipt['stage']=='policy' and receipt['name']==version
    verify={r['raw']:r for r in receipt['rows'] if r['source']==case}
    cfg=world.read(O/(case+'_capture.json'))
    assert cfg['source']==serve.sha(src/'rollout.json')
    baseline={row['raw']:row for row in world.read(O/'coverage.json')[case]['stats']}
    init=world.read(src/'driver.json')
    seq=world.read(src/'rollout.json')['states']
    sc=world.Scene()
    agent=serve.Agent()
    assert agent.reset(init['token'])==init
    mod=agent.model.module
    cap={}
    original=mod.occ_head.forward_test
    def hook(*a,**kw):
        ret=original(*a,**kw)
        cap['mask']=ret['seg_out'].detach().cpu().numpy()[0,:,0]
        cap['queries']=ret['pred_ins_sigmoid'].shape[1]
        return ret
    mod.occ_head.forward_test=hook
    steps=[];pre=[]
    for r,q in rows(sc,src):
        i=q['raw'];row=verify[i]
        assert row['measured_bgr']==r['uniad']['bgr_sha256'] and row['state']==r['state']
        assert row['recam_in_policy']==(i>=60)
        if i>=60:
            path=corr/case/f'raw{i:03}'/'front.png'
            q['views']['front']['path']=str(path)
        cap.clear()
        ret=agent.run(q)
        assert ret['bgr_sha256']==row['fixed_bgr']
        hit,total=hits(sc,r,cap.get('mask'))
        old=baseline[i]
        assert old['total']==total
        if i<60:
            assert row['measured_bgr']==row['fixed_bgr']
            assert r['plan']==ret['plan'] and r['uniad']['tracks']==ret['tracks'] and hit==old['hit']
            pre.append(i)
            continue
        assert row['measured_bgr']!=row['fixed_bgr']
        before=controls(sc,seq,r,r['plan'])
        assert abs(before['accel']-r['applied']['accel'])<1e-8
        after=controls(sc,seq,r,ret['plan'])
        delta=np.linalg.norm(np.subtract(ret['plan'],r['plan']),axis=1)
        rec=dict(raw=i,state=r['state'],original_rgb=row['measured_bgr'],corrected_rgb=row['fixed_bgr'],
            corrected_sha=serve.sha(path),before_match=check_tracks(sc,i,r)['match'],
            after_match=check_tracks(sc,i,dict(r,uniad=ret))['match'],before_hit=old['hit'],after_hit=hit,
            total=total,queries=cap.get('queries',0),before_ctrl=before,after_ctrl=after,
            before_plan=r['plan'],after_plan=ret['plan'],delta_m=delta.tolist())
        steps.append(rec)
        print('FIXED',i,rec['before_match'],rec['after_match'],old['hit'],hit,delta.tolist(),before['accel'],after['accel'],flush=True)
    assert pre==list(range(0,60,5)) and [s['raw'] for s in steps]==list(range(60,100,5))
    result=dict(offline=True,committed_actions=0,branch=case,version=version,source=cfg['source'],weight=init['weight'],
        measurement=serve.sha(corr/'metrics.json'),code=serve.sha(Path(__file__)),peak_MiB=ret['reserved_MiB'],
        identical_history=pre,steps=steps,near_max_m=max(max(s['delta_m'][:3]) for s in steps),
        max_m=max(max(s['delta_m']) for s in steps),
        max_accel_change=max(abs(s['after_ctrl']['accel']-s['before_ctrl']['accel']) for s in steps),
        matched_before=[s['raw'] for s in steps if s['before_match']],matched_after=[s['raw'] for s in steps if s['after_match']])
    world.write(O/'fixed_inputs2.json',result)
if __name__=='__main__':main()
