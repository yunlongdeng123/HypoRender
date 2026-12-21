"""Matched spatial controls for the scene-065 image study. No model loads on prepare.

Remote path $J/tmp/diag_roi_control.py, with $D=$J/trackerlab/diag.
Run: $J/uniad/venv/bin/python -B $J/tmp/diag_roi_control.py prepare
Then, explicitly per policy after its frozen image stage has passed:
bash "$D/run.sh" cuda vad ../../tmp/diag_roi_control <image_run_id> <new_run_id>
Use sd, vad, uniad. A separate, immutable directory stores each new attempt.
"""
from pathlib import Path
import sys, os, time, hashlib, json
import cv2
import numpy as np

SELF=Path(__file__).resolve()
ROOT=SELF.parent/'roi_control'
sys.path.insert(0,str(SELF.parents[1]/'trackerlab/diag'))
from sweep import D,T,J,TIMES,NAMES,INDEX,chain_step,agree,measure,world,benchmark,read,sha,write
from inputs import image,triplet,CV_ORDER
assert __debug__ and SELF.parent==J/'tmp' and tuple(TIMES)==(60,70,75,85)
assert not ROOT.is_symlink()
cv2.setNumThreads(1)
NAMES_RGB=('actual','detail','sham','local0','local1','local2')
AUDIT=J/'trackwhy/audit.json'
RECEIPT=ROOT/'controls.json'

def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))

def surrogate(base,clean,detail,seed):
    a=base.astype('f')
    delta=clean.astype('f')-a
    hi=delta-cv2.GaussianBlur(delta,(0,0),1.25)
    phase=np.angle(np.fft.rfft2(np.random.default_rng(seed).standard_normal(base.shape[:2])))
    phase[0,0]=0.
    noise=np.fft.irfft2(np.fft.rfft2(hi,axes=(0,1))*np.exp(1j*phase[...,None]),
                         s=base.shape[:2],axes=(0,1)).astype('f')
    assert np.allclose(np.mean(noise**2),np.mean(hi**2),rtol=1.e-5)
    # Match global noise to the observed detail field *without* consulting a box.
    # Local energy constrains where the perturbation is concentrated. A second
    # moment after averaging 2x2 pixels limits dose drift after linear resizing.
    def energy(x):
        return cv2.GaussianBlur((x*x).mean(axis=-1),(0,0),6.0)
    goal=energy(detail.astype('f')-a)
    def ratio(current):
        return np.sqrt((goal+.01)/(energy(current)+.01))[...,None]
    x=noise*ratio(noise)
    def smooth(x):return cv2.blur(x,(2,2))
    smooth_goal=energy(smooth(detail.astype('f')-a))/(goal+.01)
    for _ in range(10):
        residual=np.clip(np.rint(a+x),0,255)-a
        s=smooth_goal-energy(smooth(residual))/(energy(residual)+.01)
        x+=np.clip(s*3,-.5,.5)[...,None]*cv2.GaussianBlur(x,(3,3),.7)
        x*=np.clip(ratio(np.clip(np.rint(a+x),0,255)-a),.65,1.4)
    x*=rms(detail.astype('f')-a)/rms(np.clip(np.rint(a+x),0,255)-a)
    return np.clip(np.rint(a+x),0,255).astype('uint8')

def dose(a,b,roi):
    x,y,X,Y=roi
    z=b.astype('f')-a
    mask=np.zeros(z.shape[:2],bool)
    mask[y:Y,x:X]=True
    return dict(full=rms(z),inside=rms(z[mask]),outside=rms(z[~mask]))

def quality(a,b,roi):
    assert a.shape==b.shape==(320,480,3)
    scale=np.array([1600/480,900/320]*2)
    p=np.rint(np.asarray(roi)*scale).astype(int)
    return dict(source=dose(a,b,roi),resized=dose(cv2.resize(a,(1600,900)),cv2.resize(b,(1600,900)),p))

def pins():
    seal=read(D/'precheck.json')
    assert sha(T/'inputs.json')==seal['index']==INDEX
    assert sha(AUDIT)=='c39cbec27e12b450ba657dc572ee351a9e88ffce5cbb3a7b7d86f8d79f97b451'
    assert {p.name:sha(p) for p in D.glob('*.py')}==seal['code']
    assert all(sha(J/k)==v for k,v in seal['assets'].items())
    assert all(sha(D/k)==v for k,v in seal['receipts'].items())
    assert sha(D/'run.sh')==seal['launcher']
    return dict(script=sha(SELF),seal=sha(D/'precheck.json'),audit=sha(AUDIT),pixels=sha(D/'pixels.json'))

def generate():
    refs=read(D/'pixels.json')['rows']
    out=[]
    for i in TIMES:
        rows={r['name']:r['variant'] for r in refs if r['raw']==i}
        def take(k):
            item=rows[k]['views']['front']
            return image(J/item['path'],item['sha256'])
        base,clean,detail=map(take,('actual','clean','detail'))
        target=detail.astype('f')-base
        seeds={}
        for idx in range(3):
            # local0 starts with precisely the same phase as the original sham.
            k='local'+str(idx)
            seeds[k]=65000+i+1000*idx
            rgb=surrogate(base,clean,detail,seeds[k])
            path=ROOT/'inputs'/('raw%03d'%i)/(k+'.png')
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                assert cv2.imwrite(str(path),rgb,[cv2.IMWRITE_PNG_COMPRESSION,1])
            assert np.array_equal(cv2.imread(str(path)),rgb)
            paths={n:(J/e['path'],e['sha256']) for n,e in rows['actual']['views'].items()}
            paths['front']=(path,sha(path))
            rows[k]=triplet(paths)
        assert len({rows[n]['bgr'] for n in NAMES_RGB})==len(NAMES_RGB)
        # Evaluation only. Nothing from this point is used to modify pixels.
        roi=read(AUDIT)['cases']['diff115/L1']['steps'][i//5]['roi']
        control=quality(base,detail,roi)
        for k in NAMES_RGB:
            assert all(rows[k]['views'][c]==rows['actual']['views'][c] for c in CV_ORDER[1:])
            rgb=take(k)
            q=quality(base,rgb,roi)
            checks={}
            if k in seeds:
                delta=rgb.astype('f')-base
                corr=float((target*delta).mean()/(rms(target)*rms(delta)))
                errors={s:{z:q[s][z]/control[s][z]-1 for z in q[s]} for s in q}
                assert abs(corr)<.1 and max(abs(v) for d in errors.values() for v in d.values())<.03
                checks=dict(relative_rms_error=errors,cosine=corr,seed=seeds[k])
            out.append(dict(raw=i,name=k,variant=rows[k],roi_half_open=roi,rms=q,**checks))
    return out

def compare(x,y):
    test=agree(x,y)
    if 'query' in x['a17']:
        a,b=[u['a17']['query'] for u in (x,y)]
        assert (a['candidate_id'],a['within'])==(b['candidate_id'],b['within'])
        if a['within']:assert abs(a['error_m']-b['error_m'])<=.05
    return test

def cross_compare(x,y,model,branch):
    """Paired results against *another process*, not a within-process intervention."""
    assert x['raw']==y['raw'] and x['bgr']==y['bgr']
    a,b=x['a17'],y['a17']
    assert a['xy_m']==b['xy_m']
    u,v=a.get('query',a),b.get('query',b)
    both=u['within'] and v['within']
    result=dict(raw=x['raw'],branch=branch,local_abs=abs(a['local']-b['local']),
                local_delta=a['local']-b['local'],candidate_id=[v['candidate_id'],u['candidate_id']],
                output_id=[b['id'],a['id']],hit=[b['hit'],a['hit']],within=[v['within'],u['within']],
                closest_center_xy=[v['nearest_xy'],u['nearest_xy']],
                candidate_error_m=[v['error_m'],u['error_m']],
                paired_abs_error_m=abs(u['error_m']-v['error_m']) if both else None,
                max_plan_m=float(np.max(np.abs(np.subtract(x['plan'],y['plan'])))),
                forward_05s_delta=a['forward_05s']-b['forward_05s'])
    result['assignment_changed']=any(result[k][0]!=result[k][1] for k in ('candidate_id','output_id','hit','within'))
    result['within_snapshot_tolerance']=(not result['assignment_changed'] and result['local_abs']<=.005
        and result['max_plan_m']<=.05 and (not both or result['paired_abs_error_m']<=.05))
    # Preserve the original checks for deterministic heads. SparseDrive's two
    # independent pilot/image loads already diverge in the 3s plan at raw030.
    if model!='sd':compare(x,y)
    return result

def reload_stats(pairs):
    if not pairs:return None
    assert len(pairs)==30
    return dict(n=len(pairs),assignment_changed=sum(int(x['assignment_changed']) for x in pairs),
        failed_snapshot_tolerance=sum(int(not x['within_snapshot_tolerance']) for x in pairs),
        max_plan_m=max(x['max_plan_m'] for x in pairs),max_local_abs=max(x['local_abs'] for x in pairs),
        paired_centers=sum(x['paired_abs_error_m'] is not None for x in pairs),
        max_paired_abs_error_m=max((x['paired_abs_error_m'] for x in pairs if x['paired_abs_error_m'] is not None),default=None))

def replay(policy,rows,original=None,dest=None):
    idx=read(T/'inputs.json')
    seq=idx['frames']
    assert sha(J/idx['case']/'rollout.json')==idx['rollout']
    states=read(J/idx['case']/'rollout.json')['states']
    scene=world.Scene()
    baseline={} if original is None else {(r['raw'],r['name']):r for r in original['observations'] if r['mode']=='warm'}
    audits=None
    if original and policy.name!='sd':
        from encoder import EncoderAudit
        from shift import ShiftAudit
        audits=EncoderAudit(policy.model,policy.name),ShiftAudit(policy.model,policy.name)
    policy.reset()
    hist=[]; obs=[]; tests=[]; pairs=[]
    for f in seq:
        i=f['raw']
        if i>max(TIMES):break
        a=f['variants']['actual']
        if i in TIMES:
            snap=policy.snapshot()
            branches=[r for r in rows if r['raw']==i]
            assert tuple(r['name'] for r in branches)==NAMES_RGB and branches[0]['variant']==a
            batch=[]
            for j,v in enumerate([*branches,branches[0]]):
                policy.restore(snap)
                mode='restore' if j==len(branches) else 'warm'
                r=chain_step(policy,f,v['variant'],seq[0],scene,states[i],mode,v,audits)
                assert r['bgr']==v['variant']['bgr']
                if audits:assert r['temporal']['history'] and not r['temporal']['split']
                r['prefix_steps']=len(hist)
                if original and j<3:pairs.append(cross_compare(r,baseline[i,r['name']],policy.name,r['name']))
                batch.append(r)
            tests.append(compare(batch[0],batch[-1]))
            obs.extend(batch)
            policy.restore(snap)
        p=policy.run(f,a,seq[0])
        assert p['bgr']==a['bgr']
        row=dict(raw=i,bgr=p['bgr'],a17=measure(p,benchmark.actors(scene,states[i]),'a17',policy.pre),plan=p['plan'])
        if original:pairs.append(cross_compare(row,original['history'][len(hist)],policy.name,'history'))
        if i in TIMES:tests.append(compare(batch[0],row))
        hist.append(row)
        if dest and i in TIMES:write(dest/('tick%03d.json'%i),dict(history=hist,observations=obs,controls=tests,paired=pairs))
    if audits:
        for a in audits:a.close()
    assert len(hist)==18 and len(obs)==28 and len(tests)==8 and len(pairs)==(30 if original else 0)
    return dict(history=hist,observations=obs,controls=tests,paired=pairs,forwards=len(hist)+len(obs),
                baseline='same_process_warm_actual',cross_process=reload_stats(pairs))

def prepare():
    from precheck import Dry,cut
    pinned=pins()
    rows=generate()
    for n in NAMES:
        dry=Dry(n)
        proof=replay(dry,rows)
        assert dry.calls==proof['forwards']==46
        assert [e[0] for e in dry.history]==list(range(0,86,5))
    err=max(abs(v) for r in rows if 'seed' in r for d in r['relative_rms_error'].values() for v in d.values())
    ref=cut(Dry('sd'),'image',None,stub=True)
    dry=replay(Dry('sd'),rows,ref)
    assert dry['cross_process']['n']==30 and dry['cross_process']['failed_snapshot_tolerance']==0
    a=dry['history'][0]
    changed=dict(a,plan=[[x,y+.2] for x,y in a['plan']])
    assert not cross_compare(changed,a,'sd','test')['within_snapshot_tolerance']
    for test in (lambda:compare(changed,a),lambda:cross_compare(dict(a,bgr='corrupt'),a,'sd','test')):
        try:test()
        except AssertionError:continue
        raise RuntimeError('negative control accepted')
    info=dict(pins=pinned,rows=rows,max_relative_rms_error=err,models=list(NAMES),planned_forwards_each=46,
              synthetic_routes=138,extra_synthetic_reload_test_routes=106,network_forwards=0,
              reload_pairs=30,negative_tests=2,roi_usage='evaluation_only')
    write(RECEIPT,info)
    print(RECEIPT,sha(RECEIPT),err,'CPU contracts passed',flush=True)

def run(model,source,attempt):
    from launch_study import validated
    from runtime import Policy,torch
    for arg in (source,attempt):assert arg.replace('-','').replace('_','').isalnum()
    assert model in NAMES and torch.cuda.is_available() and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    t=time.monotonic()
    prep=read(RECEIPT)
    assert pins()==prep['pins']
    original=D/'gpu'/source/'image'/model
    ref=validated('image',model,original,read(D/'precheck.json'))
    assert ref['boot']==boot
    out=ROOT/'gpu'/attempt/model
    assert out.resolve().parents[2]==ROOT
    out.mkdir(parents=True,exist_ok=False)
    p=Policy(model,'cuda')
    assert p.weight==ref['weight']
    result=replay(p,prep['rows'],ref,out)
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_reserved()/2**20
    assert 0<peak<=7041
    result.update(model=model,phase='roi',boot=boot,source=source,weight=p.weight,seconds=time.monotonic()-t,
                  receipt=sha(RECEIPT),image=sha(original/'complete.json'),peak_mib=peak,closed_loop=False)
    write(out/'complete.json',result)
    print(model,result['forwards'],peak,result['seconds'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['prepare']:prepare()
    else:
        assert len(sys.argv)==5 and sys.argv[1]=='cuda'
        run(*sys.argv[2:])
