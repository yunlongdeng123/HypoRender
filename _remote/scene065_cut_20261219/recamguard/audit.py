"""Recover the true ReCam source, condition and temporal context from archived outputs."""
import json
from guard import *
from gates import LIMITS,mae,paired


def service_run(root,r,expected,dest,codesha):
    require(r['ok'] and r['weights']==MODELS and r['code']==codesha,'ReCam identity')
    require((r['steps'],r['seed'],r['offset'])==(12,0,0) and r['source_condition']=='same','service setting')
    require(r['inputs']==expected and r['raw']==expected[-1],'input order')
    require(r['input_sha256']==[sha(root/f'raw{i:03}/front.png') for i in expected],'context hash')
    require(r['output']==str(dest) and sha(dest)==r['sha256'],'endpoint')
    require(r['readout']==(r['length']-len(expected))//2+len(expected)-1,'readout')
    return dict(raw=expected[-1],history=[expected[0],expected[-1]],readout=r['readout'],
                png_sha256=r['sha256'],inputs_digest=h(json.dumps(r['input_sha256']).encode()))


def guided_pair(b,variant,grid):
    ts=b['raw']; stem=b['stem']
    place=R/(variant+'121' if grid==121 else 'pe_pair')/f'end{ts:03}'
    repo=J/'fullq'/variant
    item=next(k for k in read(repo/'summary.json')['outputs'] if k['raw']==ts)
    q=repo/'completed'/stem/'front.png'
    require(item['sha256']==sha(q) and item['source_sha256']==sha(b['clean']),'Qwen provenance')
    require(item['applied'] and item['steps']==8 and item['reference_raw']==10,'Qwen recipe')
    require(next(z for z in read(repo/'geometry.json')['frames'] if z['raw']==ts)['passes_both'],'old landmarks')
    n,a,m=rgb(b['native']),rgb(b['clean']),b['mask']
    ai=rgb(q)
    require(not (ai[~m]!=a[~m]).any(),'Qwen support')
    out=dict(raw=ts,inputs=b['card'],source_qwen=sha(q),grid=grid,
             changed_condition_vs_clean=int((n!=a).any(axis=2).sum()),
             qwen_only=frame(n,a,a,ai,m))
    outputs={}
    for k,ref in [('control',b['clean']),('source',q)]:
        f=place/k
        doc=f/'receipt.json'
        r=read(doc)
        require(r['model']==MODEL and r['code']==GUIDED and r['weights']==MODELS,'ReCam identity')
        require((r['source'],r['variant'],r['grid'],r['seed'],r['steps'])==(k,variant,grid,0,12),'paired settings')
        require(r['qwen_receipt']==sha(repo/'summary.json'),'Qwen metadata')
        require(r['inputs']==[dict(raw=ts,sensor=b['sensor'],source=sha(ref),condition=sha(b['native']))],
                'incorrect pair')
        y,=r['outputs']
        require(y['raw']==ts==y['latest_input'] and not y['uses_future'],'context')
        p=f/(stem+'.png')
        require(y['sha256']==sha(p),'wrong image')
        outputs[k]=rgb(p)
        out[k]=dict(receipt=sha(doc),sha256=y['sha256'],**frame(n,a,rgb(ref),outputs[k],m))
    out['source_intervention']=paired(a,ai,outputs['control'],outputs['source'],m)
    if grid==121 and ts in [45,60]:
        # A separately executed, numerically similar service call. No exact causal claim.
        single=next(x for x in map(json.loads,(R/'pilot.jsonl').read_text().splitlines())
                    if x['grid']=='hold121' and x['raw']==ts)
        p=R/'four'/(stem+'.png')
        log=service_run(J/'work/clean115/L1',single,[ts],p,sha(R/'pilot_serve.py'))
        require(single['input_sha256']==[sha(b['clean'])],'source does not match')
        out['condition_check']=dict(single_service=log,delta_a17_mae=mae((rgb(p).astype('f')-outputs['control'])[m]),
                                    delta_global_mae=mae(rgb(p).astype('f')-outputs['control']),
                                    clean_condition=frame(n,a,a,rgb(p),m))
    return out


def verify_decisions():
    rows=[]
    for i in range(60,96,5):
        path=L/f'raw{i:03}'
        doc=path/'diffusion.json'
        r=read(doc)
        require(r['length']==121,'grid')
        o=service_run(L,r,list(range(i-16,i+1)),path/'recam.png',SERVICE)
        o.update(receipt=sha(doc))
        if i in [60,75,95]:
            b=state(i); a=rgb(b['clean'])
            o.update(visible_check=frame(rgb(b['native']),a,a,rgb(path/'recam.png'),b['mask']))
        rows.append(o)
    return rows


def verify_clip():
    # Existing no-Qwen sequence supplies renderer boxes only. Run temporal alarms on that support.
    report={}
    for z in [61,121]:
        root=J/'work/clean115/L1'
        folder=R/f'clip{z}'
        row=next(x for x in map(json.loads,(R/'temporal.jsonl').read_text().splitlines())
                 if x['length']==z and len(x['inputs'])==17)
        trace=service_run(root,row,list(range(44,61)),folder/'raw060.png',SERVICE)
        previous=None
        output=[]
        require(len(row['review_only'])==17,'short sequence')
        for i,it in zip(range(44,61),row['review_only']):
            b=state(i,False,root)
            file=folder/'review'/f'review{i:03}.png'
            require(it==dict(raw=i,sha256=sha(file),last_context=60,review_only=True),'clip digest')
            if i==60:require(sha(file)==row['sha256'],'endpoint')
            x,y,r,v=b['receipt']['views']['front']['owner_boxes']['a17']
            m=np.zeros((320,480),bool)
            m[y:v,x:r]=True
            now=normalize(rgb(file),rgb(b['clean']),m)
            output.append(dict(raw=i,**temporal(previous,now)))
            previous=now
        report[str(z)]=dict(trace=trace,review_only_count=16,deltas=output)
    return report


def main():
    require(sha(R/'guided.py')==GUIDED and sha(R/'serve.py')==SERVICE,'scripts changed')
    tests=[guided_pair(state(i),'pe' if i!=95 else 'glass',121) for i in CASES['probe']]
    fail=[guided_pair(state(i),'pe',17) for i in CASES['probe'][:-1]]
    require(all('scene_mismatch' in row[k]['reject'] for row in fail for k in ('source','control')),'grid failure')
    episode=[]
    for i in CASES['episode']:
        b=state(i,False)
        episode.append(b['card'])
    all_inputs=dict(count=len(episode),raw=[10,98],digest=h(json.dumps(episode,sort_keys=True).encode()),
                    decisions=decision_ticks(),terminal_display_only=98)
    out=dict(schema=1,stage='archived_CPU_recheck_only',thresholds=LIMITS,
             model_weights=MODELS,source_code={str(k.relative_to(J)):sha(k) for k in [
             D/'guard.py',D/'gates.py',Path(__file__),R/'guided.py',R/'serve.py',R/'pilot_serve.py']},
             actions=0,gpu_new=0,episode_inputs=all_inputs,paired=tests,temporal_control=verify_clip(),
             actual_l1=verify_decisions(),short_grid_rejected=[dict(raw=z['raw'],**{k:z[k]['rgb_ncc']
                    for k in ('source','control')}) for z in fail])
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':main()
