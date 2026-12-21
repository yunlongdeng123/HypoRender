"""Run the same policy history until each observation fork. Never step physics with a probe."""
import sys, json, time, os
from pathlib import Path
import numpy as np
from pixels import D,T,J,INDEX,TIMES,sha,read,write
import benchmark, world, real
from range_probe import GAPS

NAMES=('sd','vad','uniad')
PHASES=('pilot','image','range','log')

def measure(s,xy,actor,pre=None):
    assert np.asarray(s['plan']).shape==(6,2) and np.isfinite(s['plan']).all()
    q=dict(xy)
    q['a17'],q[actor]=q[actor],q['a17']
    u=benchmark.classify(s,q)
    u['xy_m']=np.round(q['a17'],5).tolist()
    if pre is not None:
        p=benchmark.classify(dict(s,tracks=pre),q)
        u['query']=p
    # A missing near car has zero local confidence, never substitute a far box.
    v=u.get('query',u)
    u['local']=v['score'] if v['within'] else 0.
    return u

def samples(phase,model,raw,rows):
    pix=[r for r in rows if r['raw']==raw]
    if phase=='range':
        assert [r['name'] for r in pix]==['origin']+['gap%02d'%g for g in GAPS]
        for temp in ['cold','warm']:
            for r in pix:yield temp,r
    else:
        ctrl=pix[0]
        assert ctrl['name']=='actual'
        for r in pix:
            if phase!='pilot' or r['name'] in ('actual','copy','detail'):
                yield 'warm',r
        if phase=='image':
            for r in pix:
                if r['name'] in ('actual','detail','sham','nine'):yield 'cold',r
        if model!='sd':
            for key in ['without_bev','split','without_bev_split']:
                yield key,ctrl
        # Duplicate reference after all mutations, including clearing history.
        yield 'restore',ctrl

def chain_step(policy,f,v,first,sc,state,temp,row,audits):
    i=f['raw']
    if temp=='cold':policy.reset()
    if audits:
        enc,shift=audits
        enc.begin(i,actor=state['actors']['a17'])
        shift.begin(temp in ('split','without_bev_split'))
    pred=policy.run(f,v,first,skip=temp.startswith('without_bev'))
    result=dict(raw=i,mode=temp,name=row['name'],bgr=pred['bgr'],prev_bev=pred['prev_bev'])
    if audits:
        result.update(encoder=enc.end(),temporal=shift.end())
        assert pred['prev_bev']==(temp!='cold')
    if 'gap_m' in row:result['gap_m']=row['gap_m']
    result['a17']=measure(pred,benchmark.actors(sc,state),'a17',policy.pre)
    result['plan']=pred['plan']
    return result

def agree(a,b):
    assert a['bgr']==b['bgr']
    diff=float(np.max(np.abs(np.subtract(a['plan'],b['plan']))))
    x,y=a['a17'],b['a17']
    # Allow small native numerical variation, but do not accept a different assignment.
    assert x['id']==y['id'] and x['within']==y['within'] and x['hit']==y['hit']
    assert abs(x['local']-y['local'])<=.005 and diff<=.05,(a['raw'],diff)
    if x['within']:assert abs(x['error_m']-y['error_m'])<=.05
    return dict(raw=a['raw'],max_plan_m=diff,local_abs=abs(x['local']-y['local']))

def cut(policy,phase,output,stub=False):
    idx=read(T/'inputs.json')
    seq=idx['frames']
    assert sha(T/'inputs.json')==INDEX and sha(J/idx['case']/'rollout.json')==idx['rollout']
    states=read(J/idx['case']/'rollout.json')['states']
    sc=world.Scene()
    assert np.allclose([(f['timestamp_us']-seq[0]['timestamp_us'])*1e-6 for f in seq],sc.t[:96:5],rtol=0,atol=1e-10)
    if phase=='range':
        probe=read(D/('range_probe.json' if stub else 'range_ready.json'))
        rows=probe['rows']
        if not stub:
            assert probe['rendered'] and probe['origin_bgr_verified']==4
            for r,b in zip(rows,read(D/'range_probe.json')['rows']):
                assert all(r[k]==v for k,v in b.items())
        else:
            for r in rows:r['variant']=seq[r['raw']//5]['variants']['native']
    else:rows=read(D/'pixels.json')['rows']
    audits=None
    if not stub and policy.name!='sd':
        from encoder import EncoderAudit
        from shift import ShiftAudit
        audits=EncoderAudit(policy.model,policy.name),ShiftAudit(policy.model,policy.name)
    policy.reset()
    hist=[]; records=[]; tests=[]
    anchor=[75] if phase=='pilot' else TIMES
    for f in seq:
        raw=f['raw']
        if raw>max(anchor):break
        v=f['variants']['actual']
        if raw in anchor:
            snap=policy.snapshot()
            start=len(records)
            for temp,item in samples(phase,policy.name,raw,rows):
                policy.restore(snap)
                state=item if phase=='range' else states[raw]
                rec=chain_step(policy,f,item['variant'],seq[0],sc,state,temp,item,audits)
                rec['prefix_steps']=len(hist) if temp!='cold' else 0
                records.append(rec)
            if phase!='range':
                for k in (start+1,len(records)-1):tests.append(agree(records[start],records[k]))
            else:
                # Re-run original pose after moving the target. Use the actual zero-offset render.
                policy.restore(snap)
                item=next(q for q in rows if q['raw']==raw and q['name']=='origin')
                rep=chain_step(policy,f,item['variant'],seq[0],sc,item,'restore',item,audits)
                rep['prefix_steps']=len(hist)
                tests.append(agree(records[start+len(GAPS)+1],rep))
                records.append(rep)
            policy.restore(snap)
        # This is the only call allowed to advance the retained model state.
        p=policy.run(f,v,seq[0])
        assert p['bgr']==v['bgr']
        m=measure(p,benchmark.actors(sc,states[raw]),'a17',policy.pre)
        hist.append(dict(raw=raw,bgr=p['bgr'],a17=m,plan=p['plan']))
        if raw in anchor and phase!='range':tests.append(agree(records[start],hist[-1]))
        if output:write(output/('tick%03d.json'%raw),dict(history=hist,observations=records,controls=tests))
    if audits:
        for a in audits:a.close()
    if not stub:
        reference=read(T/'scores_gpu.json')
        ref=(reference['uniad_archived'] if policy.name=='uniad' else reference['new']['sparsedrive' if policy.name=='sd' else 'vad'])['actual']['frames']
        for r in hist:
            expected=ref[r['raw']//5]
            assert r['a17']['hit']==expected['hit'],(r['raw'],r['a17'],expected)
        # Verify the archived decision point independently from fork agreement.
        check=hist[15]['a17']
        expect=ref[15]['query_score' if policy.name=='uniad' else 'score']
        assert abs(check['local']-expect)<.02
    return dict(history=hist,observations=records,controls=tests,forwards=len(hist)+len(records))

def logged(policy,output):
    checks={x['raw']:x for x in read(D/'real.json')['steps']}
    records=[]
    for phase in (0,4):
        seq=real.frames(phase)
        for arm in ('real','native'):
            policy.reset()
            for f in seq:
                i=f['raw']
                # Same real history, only the current three views switch to 35K.
                swap=arm=='real' and i-phase in (40,45,50,55,60,65,75,85,95,115,130)
                if swap:snap=policy.snapshot()
                for mode in (['switch','real'] if swap else [arm]):
                    if mode=='real' and swap:policy.restore(snap)
                    v=f['variants']['native' if mode=='switch' else mode]
                    p=policy.run(f,v,seq[0])
                    xy=real.truth(i)
                    rec=dict(phase=phase,mode=mode,raw=i,bgr=p['bgr'])
                    for a in ('a17','a3','a9'):
                        info=checks[i][a]
                        # Exclude missing or unprojectable targets. Preserve camera-specific evidence.
                        px={k:x['px'] for k,x in info['mask'].items()}
                        valid=any(info['box_rays'][k]>0 and px[k]>=100 for k in px)
                        rec[a]=dict(px=px,visible=valid,match=measure(p,xy,a,policy.pre) if valid else None)
                    records.append(rec)
            if output:write(output/('log%d_%s.json'%(phase,arm)),records)
    assert len(records)==130
    return dict(observations=records,forwards=len(records))

def main(device,name,phase,folder):
    assert __debug__ and device=='cuda' and name in NAMES and phase in PHASES
    from runtime import Policy, torch
    out=Path(folder)
    assert D in out.resolve().parents and not out.exists()
    out.mkdir(parents=True)
    tic=time.monotonic()
    policy=Policy(name,device)
    result=logged(policy,out) if phase=='log' else cut(policy,phase,out)
    torch.cuda.synchronize()
    result.update(policy=name,weight=policy.weight,phase=phase,seconds=time.monotonic()-tic,
                  peak_mib=torch.cuda.max_memory_reserved()/2**20,torch=torch.__version__,
                  boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  code={f.name:sha(f) for f in D.glob('*.py')},closed_loop=False)
    write(out/'complete.json',result)
    print(name,phase,result['forwards'],result['seconds'],flush=True)

if __name__=='__main__':main(*sys.argv[1:])
