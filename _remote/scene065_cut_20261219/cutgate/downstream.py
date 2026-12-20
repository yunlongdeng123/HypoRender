"""Paired UniAD replays. Never issue controls. Only a fully admitted causal stream can substitute RGB."""
from plan import D,J,STAGES,BASE,read,sha,need,save,stem
from pathlib import Path
import numpy as np,sys,hashlib,cv2,json
A=J/'trackwhy'
U=J/'uniad'
G=J/'recamguard/runs/v1/episode'
def bgr(i,front):
    h=hashlib.sha256()
    s=read(BASE/stem(i)/'sensor.json')
    for k in ('front','front_right','front_left'):
        v=s['views'][k]
        need(sha(v['path'])==v['sha256'],'input changed')
        a=cv2.imread(str(front if k=='front' else v['path']))
        need(a.shape==(320,480,3),'camera')
        h.update(cv2.resize(a,(1600,900)).tobytes())
    return h.hexdigest()

def select(arm,i):
    if arm=='episode':return i>=10
    if arm=='current':return i==75
    if arm=='matched':return i>=60
    return False

def plan(check_only):
    sys.path.insert(0,str(J/'recamguard'))
    import runner as g
    need(g.CASES==STAGES and g.decision_ticks()==list(range(10,96,5)),'decision times')
    ticks=g.decision_ticks()
    windows={ids[-1]:ids for ids in g.windows('episode')}
    need(windows[75]==list(range(59,76)) and 98 not in ticks,'temporal support')
    controls=read(A/'preflight.json')['inputs']['recam']
    originals={}
    for t in controls:
        i=t['raw']
        p=BASE/stem(i)/('recam.png' if t['recam'] else 'front.png')
        need(bgr(i,p)==t['bgr'],'BGR drift')
        originals[i]=dict(raw=i,path=str(p),sha256=sha(p),bgr=t['bgr'],replacement=False)
    arms=['current','matched','episode']
    masks={k:[i for i in originals if select(k,i)] for k in arms}
    need(masks['current']==[75] and len(masks['matched'])==8 and masks['episode']==ticks,'arm selection')
    if check_only:
        save(D/'downstream_check.json',dict(original_inputs=len(originals),new_inference=0,
             raw075_history=windows[75],interventions=masks,control_trajectory=sha(BASE/'rollout.json'),closed_loop=False),True)
        return
    summary=read(G/'summary.json')
    pre=g.readiness('episode')
    need(not pre['rejected'] and summary['ready'] and summary['codes']==g.code() and
         summary['input_digest']==g.h(json.dumps(pre,allow_nan=False,sort_keys=True).encode()) and
         summary['offline_replay_ticks']==ticks,'ReCam admission')
    approved={}
    for i in ticks:
        path=G/('end%03d'%i)/'qwen_clean'
        r,=[e for e in summary['records'] if e['raw']==i and e['arm']=='qwen_clean']
        req=g.request([g.binding('episode',n) for n in windows[i]],'episode','qwen_clean',path)
        o,=g.result(req)['outputs']
        need(sha(path/'receipt.json')==r['receipt'] and o['sha256']==r['sha256'] and not r['reject']
             and r['decision_time'] and not o['uses_future'] and o['latest_input']==i,'ineligible observation')
        p=path/(stem(i)+'.png')
        approved[i]=dict(raw=i,path=str(p),sha256=sha(p),bgr=bgr(i,p),replacement=True)
    save(D/'policy_input.json',dict(source=sha(BASE/'rollout.json'),gate=sha(G/'summary.json'),
         inputs={k:[approved[i] if i in masks[k] else x for i,x in originals.items()] for k in arms}))

def infer():
    sys.path[:0]=[str(A),str(U),str(J)]
    import probe as t
    cfg=read(D/'policy_input.json')
    need(cfg['source']==sha(BASE/'rollout.json') and cfg['gate']==sha(G/'summary.json'),'stale observations')
    pre=read(A/'preflight.json')
    need(t.scan()==pre['files'] and read(A/'gpu_recam.json')['verified_steps']==20,'control first')
    import pose101,serve,torch
    from audit_pose import rows
    sc=t.world.Scene()
    torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
    pose101.activate()
    agent=serve.Agent()
    state=t.install(agent.model.module)
    for arm,jobs in cfg['inputs'].items():
        init=read(BASE/'driver.json')
        reset=agent.reset(init['token'])
        need(reset['weight']==t.WEIGHT and all(init[k]==v for k,v in reset.items()),'reset')
        records=[]
        changed=False
        for r,q in rows(sc,BASE):
            i=q['raw']; task=jobs[i//5]
            need(i==task['raw'] and task['replacement']==select(arm,i) and sha(task['path'])==task['sha256'],'camera changed')
            q['views']['front']['path']=task['path']
            state.clear();state.update(keep=.35,active=.35)
            out=agent.run(q)
            need(out['bgr_sha256']==task['bgr'],'wrong BGR')
            changed |= task['replacement']
            if not changed:need(out['tracks']==r['uniad']['tracks'] and out['plan']==r['plan'],'history mismatch')
            records.append(t.analyze(sc,r,out,state))
        need(len(records)==len(jobs)==20,'incomplete')
        save(D/('policy_'+arm+'.json'),dict(arm=arm,source=sha(D/'policy_input.json'),fixed_states=True,closed_loop=False,
                                       applied_actions=0,steps=records))

if __name__=='__main__':
    if sys.argv[1:]==['--gpu']:infer()
    elif sys.argv[1:]==['--bind']:plan(False)
    elif not sys.argv[1:]:plan(True)
    else:raise ValueError('mode')
