"""Offline paired assay. Launch in drivingeditor. Never supply a cached frame to a diverged rollout."""
import argparse,re,subprocess
from guard import *
from gates import paired
from worker import verify as worker_preflight

VENVPY=J.parent/'NovelView_video_priors_20261209/env/bin/python'
ARMS={'clean_native':('clean','native'),'clean_clean':('clean','clean'),
      'qwen_native':('source','native'),'qwen_clean':('source','clean')}


def code():
    names=[D/n for n in ['runner.py','worker.py','guard.py','gates.py']]+[R/'serve.py',R/'guided.py']
    require(sha(R/'guided.py')==GUIDED and sha(R/'serve.py')==SERVICE,'ReCam runner changed')
    return {str(n.relative_to(J)):sha(n) for n in names}


def windows(case):
    ticks=CASES[case]
    if case=='probe':return [[i] for i in ticks]
    if case=='short':return [ticks]
    return [ticks[max(0,j-16):j+1] for j in range(len(ticks))]


def request(bars,case,arm,out):
    ids=consecutive(bars)
    require(ids in windows(case),'unexpected frame sequence')
    source,cond=ARMS[arm]
    items=[]
    for b in bars:
        require(sha(b['source'])==b['card']['source'] and sha(b['native'])==b['card']['native'] and
                sha(b['clean'])==b['card']['clean'],'upstream frame changed')
        items.append(dict(raw=b['raw'],binding=b['card'],source=str(b[source]),condition=str(b[cond]),
                          source_sha256=b['card'][source],condition_sha256=b['card'][cond]))
    return dict(stage=case,arm=arm,inputs=items,out=str(out),review_clip=case=='short',code=code())


def result(req):
    out=Path(req['out'])
    r=read(out/'receipt.json')
    require(r['request']==req and r['weights']==MODELS and
            (r['grid'],r['steps'],r['seed'])==(121,12,0),'execution receipt')
    ids=[t['raw'] for t in req['inputs']]
    expect=ids if req['review_clip'] else ids[-1:]
    require([o['raw'] for o in r['outputs']]==expect,'output index')
    for item in r['outputs']:
        i=item['raw']
        require(item['latest_input']==ids[-1] and item['uses_future']==(i<ids[-1]) and
                item['position']==(121-len(ids))//2+ids.index(i),'future or temporal drift')
        require(item['sha256']==sha(out/f'raw{i:03}.png'),'output changed')
    return r


class GPU:
    def __init__(self):
        self.proc=None
    def forward(self,req):
        out=Path(req['out'])
        if not out.exists():
            worker_preflight(req)
            if self.proc is None:
                env=dict(os.environ,HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',RECAM_CONTROLLED_RUN='1',
                         PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='2',
                         MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
                self.proc=subprocess.Popen([str(VENVPY),'-Bu',str(D/'worker.py')],cwd=D,env=env,
                                           text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            self.proc.stdin.write(json.dumps(req)+'\n')
            self.proc.stdin.flush()
            answer=json.loads(self.proc.stdout.readline())
            require(answer==dict(out=str(out),digest=sha(out/'receipt.json')),'worker result')
        return result(req)
    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
            require(self.proc.returncode==0,'GPU process failed')
            self.proc=None


def assess(req,r,bars,previous):
    arm=req['arm']
    source,cond=ARMS[arm]
    byraw={b['raw']:b for b in bars}
    rows=[]
    for item in r['outputs']:
        i=item['raw']
        b=byraw[i]
        a,n,s,m=rgb(b['clean']),rgb(b['native']),rgb(b[source]),b['mask']
        im=rgb(Path(req['out'])/f'raw{i:03}.png')
        report=frame(n,a,s,im,m)
        now=normalize(im,s,m)
        time=temporal(previous,now)
        previous=now
        rows.append(dict(**item,check=report,time=time,reject=report['reject']+time['reject']))
    return rows,previous


def stage(base,case,gpu):
    # External readiness document is regenerated against the actual saved inputs at every resume.
    pre=readiness(case)
    require(not pre['rejected'],f"Qwen gate blocked {pre['rejected']}")
    home=base/case
    codes=code()
    prekey=h(json.dumps(pre,allow_nan=False,sort_keys=True).encode())
    parent=None
    if case!='probe':
        prev='short' if case=='episode' else 'probe'
        file=base/prev/'summary.json'
        prior=read(file)
        require(prior['stage']==prev and prior['ready'] and prior['codes']==codes,'missing prerequisite')
        require(prior['input_digest']==h(json.dumps(readiness(prev),allow_nan=False,sort_keys=True).encode()),
                'prior admitted source changed')
        parent=sha(file)
        if case=='episode':
            cert=read(base/'smoke.json')
            require(cert['seconds']>=600 and cert['prior']==parent and cert['cold_exact'],'real smoke required')
    arms=list(ARMS) if case=='probe' else (['clean_clean','qwen_clean'] if case=='short' else ['qwen_clean'])
    ticks=decision_ticks()
    trail={arm:None for arm in arms}
    total=0.; records=[]; comparisons=[]
    for ws in windows(case):
        bars=[binding(case,i) for i in ws]
        for b in bars:
            require(b['card']==pre['inputs'][CASES[case].index(b['raw'])]['binding'],'binding changed')
        end=ws[-1]
        root=home/f'end{end:03}'
        for arm in arms:
            req=request(bars,case,arm,root/arm)
            r=gpu.forward(req)
            total+=r['seconds']
            frames,trail[arm]=assess(req,r,bars,trail[arm] if case!='probe' else None)
            for item in frames:
                item.update(arm=arm,decision_time=item['raw'] in ticks,display_only=item['raw']==98,
                            receipt=sha(root/arm/'receipt.json'))
                records.append(item)
            print(case,arm,end,frames[-1]['reject'],flush=True)
        if case!='episode':
            for b in bars:
                i=b['raw']
                imgs={a:rgb(root/a/f'raw{i:03}.png') for a in arms}
                a,q,m=rgb(b['clean']),rgb(b['source']),b['mask']
                entry=dict(raw=i,clean_condition_effect_of_source=paired(a,q,imgs['clean_clean'],imgs['qwen_clean'],m))
                if case=='probe':
                    entry.update(native_condition_effect_of_source=paired(a,q,imgs['clean_native'],imgs['qwen_native'],m))
                    for key in ('clean','qwen'):
                        delta=imgs[key+'_clean'].astype('f')-imgs[key+'_native']
                        entry[key+'_condition_delta_a17']=round(float(abs(delta[m]).mean()),3)
                comparisons.append(entry)
        elif records[-1]['reject']:
            break
    selected=[x for x in records if x['arm']=='qwen_clean']
    rejected=[x['raw'] for x in selected if x['reject']]
    complete=[x['raw'] for x in selected]==CASES[case]
    ready=complete and not rejected
    # Review-only single frames or bidirectional clips are never policy candidates.
    eligible=[x['raw'] for x in selected if x['decision_time'] and not x['uses_future']] if case=='episode' and ready else []
    if case=='episode' and ready:require(eligible==ticks,'decision coverage')
    summary=dict(stage=case,codes=codes,prior=parent,input_digest=prekey,records=records,
                 selected='qwen_clean',seconds=total,rejected=rejected,coverage=len(selected),
                 ready=ready,paired=comparisons,offline_replay_ticks=eligible,live_actions=0)
    write(home/'summary.json',summary)
    print(case,'admissible for next diagnostic',ready,'rejected',rejected)
    return ready


def smoke(base,gpu):
    # Independent model reload, identical 17-input decode, repeat only to cover the required GPU duration.
    prior=base/'short/summary.json'
    ref=read(prior)
    probes=read(base/'probe/summary.json')
    require(ref['ready'] and ref['codes']==code() and probes['ready'] and
            ref['prior']==sha(base/'probe/summary.json'),'smoke prerequisites')
    frames=[binding('short',i) for i in CASES['short']]
    old=result(request(frames,'short','qwen_clean',base/'short/end083/qwen_clean'))
    seconds=probes['seconds']+ref['seconds']
    checks=[]
    for k in range(32):
        req=request(frames,'short','qwen_clean',base/f'smoke/cold{k:02}')
        r=gpu.forward(req)
        require(r['outputs']==old['outputs'],'replay mismatch')
        checks.append(sha(Path(req['out'])/'receipt.json'))
        seconds+=r['seconds']
        if seconds>=600:break
    require(seconds>=600,'insufficient GPU smoke')
    write(base/'smoke.json',dict(seconds=seconds,cold_exact=True,prior=sha(prior),checks=checks))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('case',choices=list(CASES)+['smoke'])
    ap.add_argument('--name',default='v1')
    ap.add_argument('--gpu',action='store_true')
    args=ap.parse_args()
    require(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,48}',args.name),'run name')
    base=D/'runs'/args.name
    require(base==base.resolve(),'unexpected alias')
    if not args.gpu:
        status=readiness('short' if args.case=='smoke' else args.case)
        print(json.dumps({k:v for k,v in status.items() if k!='inputs'},allow_nan=False))
        if status['rejected']:raise SystemExit(2)
        return
    gpu=GPU()
    try:
        if args.case=='smoke':smoke(base,gpu)
        elif not stage(base,args.case,gpu):raise SystemExit(3)
    finally:
        gpu.close()

if __name__=='__main__':main()
