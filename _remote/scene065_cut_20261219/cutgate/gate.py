"""CPU verification and fail-closed resampling queue. Historical replay never writes admitted/."""
from plan import (D,J,F,BASE,E,MODEL,STAGES,PROBE,need,sha,read,save,stem,maskpath,observation,validate)
from pathlib import Path
import os,sys,re,json
import numpy as np
import cv2
from PIL import Image
sys.path[:0]=[str(J),str(F)]
import bound
from recamguard import gates
q=bound.q
def target(i):
    r=observation(i)
    with np.load(maskpath(i),allow_pickle=False) as z:
        validate(i,'front',z,r['views']['front'])
        m=z['owner']==18
    a=q.load_image(BASE/stem(i)/'front.png')
    x,rect=bound.canvas(a,m)
    return a,m,x,rect

def check(i,pred,prior=None):
    from poseguide.guide import lamp_check
    a,m,x,(l,t,r,b)=target(i)
    need(x.shape==pred.shape==(384,576,3),'size')
    region=np.s_[t:b,l:r]
    crop=np.asarray(Image.fromarray(pred).resize((r-l,b-t),Image.Resampling.LANCZOS))
    fg,shape=q.foreground(crop,m[region])
    weight=np.rint(np.minimum(1,cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)/2)*255)
    alpha=(weight[region]/255*fg)[...,None]
    after=a.copy()
    after[region]=np.rint(alpha*crop+(1-alpha)*a[region]).clip(0,255).astype('uint8')
    diff=(after!=a).any(axis=-1)
    need(not diff[~m].any(),'outside owner')
    lm=lamp_check(x,pred)
    appearance=gates.frame(a,a,a,after,m)
    now=gates.normalize(after,a,m)
    temporal=gates.temporal(prior,now)
    faults=appearance['reject']+temporal['reject']
    if not shape['accepted'] or shape['iou']<.85 or shape['coverage']<.90: faults.append('silhouette')
    if not lm['ok']: faults.append('projected_lamps')
    if np.array_equal(pred,x) or diff.sum()<.05*m.sum(): faults.append('no_effect')
    # A neutral flat color slab is not an accepted repair of the windshield.
    sd=[round(float(gates.gray(frame)[m].std()),3) for frame in (a,after)]
    if sd[1]<max(3.,.45*sd[0]): faults.append('flat_texture')
    return dict(raw=i,shape=shape,lamp_ok=bool(lm['ok']),appearance=appearance,gray_std=sd,
                temporal=temporal,changed=int(diff.sum()),outside=0,reject=sorted(set(faults))),after,now

def replay():
    rows=[]
    for arm in ('fixed','pe','anchor','glass'):
        for i in PROBE if arm!='glass' else [95]:
            p=F/arm/'groups/C/a17'/(stem(i)+'.png')
            log=read(p.with_suffix('.json'))
            need(log['status']=='prediction_complete' and log['job']['raw']==i and log['num_steps']==8,'call')
            need(sha(p)==next(x for x in read(F/arm/'summary.json')['outputs'] if x['raw']==i)['prediction_sha256'],'wrong prediction')
            row,_,_=check(i,q.load_image(p))
            rows.append(dict(row,arm=arm,prediction_sha256=sha(p)))
            print(arm,i,row['reject'])
    tests={}
    for i in PROBE:
        _,_,x,_=target(i)
        for name,img in [('constant',np.full_like(x,127)),('offset',np.roll(x,85,axis=1)),('copy',x)]:
            tests[f'{i}_{name}']=check(i,img)[0]['reject']
    need(all(tests.values()),str(tests))
    need('lost_bright_plate_cue' in next(r for r in rows if r['arm']=='pe' and r['raw']==60)['reject'],'plate regression')
    need(next(r for r in rows if r['arm']=='pe' and r['raw']==95)['reject'],'lamp regression')
    save(D/'regression.json',dict(kind='archived_predictions_only',limits=gates.LIMITS,tests=tests,results=rows,
        admitted=0,gpu_calls=0),True)

def prepare(stage):
    dst=D/stage/'input'
    inputs=[]
    for i in STAGES[stage]:
        a,m,x,rect=target(i)
        folder=dst/stem(i)
        folder.mkdir(parents=True,exist_ok=True)
        p=folder/'target.png'; q.png(p,x)
        ref=J/'poseguide/refs'/(stem(i)+'.png')
        proof=ref.with_suffix('.json')
        v=read(proof)
        need(v['accepted'] and v['raw']==i and v['camera']=='front' and v['crop']==rect,'unverified reference '+stem(i))
        need(v['source_raw']==10 and v['source_sha256']==sha(F/'fixed/a17_fixed.png') and
             v['sensor_sha256']==sha(BASE/stem(i)/'sensor.json') and v['guide_script_sha256']==sha(J/'poseguide/guide.py'),'reference lineage')
        need(v['input_sha256']==sha(p) and v['reference_sha256']==sha(ref),'guide mismatch')
        need(Image.open(ref).size==q.DIMS and bool(m[-1].any())==v['clipped'],'guide support')
        light=int(v['visible_lamps'])
        need(light in (0,1,2),'lamps')
        geom=('Keep the visible pair of rear lights at the exact source locations. Preserve any bright plate patch without characters.'
              if light==2 else 'Retain only the one visible rear light fragment at its existing position.' if light==1 else
              'Use cool glass and roof colors only. All lower panels are out of frame. Add no red details.')
        view=('Do not extend the bottom crop.' if v['clipped'] else 'Keep the whole existing boundary.')
        text=('Restore only the visible dark blue-gray sedan surface on the plain gray background of <image1>. '
              'Use <image2> as aligned material evidence for this same vehicle only. '
              'Leave the viewing angle, orientation, background, dimensions, visible panels and all positions exactly as in <image1>. '
              +view+' '+geom+' Describe only visible color, paint and window texture. Avoid specifying any camera angle or adding objects.')
        doc=dict(raw=i,camera='front',target=str(p),reference=str(ref),inputs=[sha(p),sha(ref)],
                 proof_sha256=sha(proof),sensor_sha256=sha(BASE/stem(i)/'sensor.json'),request=text,
                 geometry=geom+' '+view,lamps=light,clipped=v['clipped'])
        save(folder/'request.json',doc)
        inputs.append(doc)
    save(dst/'jobs.json',inputs)
    print('validated inputs',len(inputs))

def prompt(job,text,attempt,failures):
    # Whitelist material descriptions from PE. Camera/pose, missing parts and count are not text priors.
    low=text.lower()
    words=re.findall(r'\b(?:metallic(?: flake)?|glossy|tinted|reflective|blue[- ]gray|blue[- ]grey|subtle reflections|dark blue|cool gray|dark glass|smooth|metallic sheen|specular highlights|navy blue|deep blue)\b',low)
    phrases=list(dict.fromkeys(words))[:6]
    need(phrases,'PE contains no supported material, redo PE')
    final=('Restore only the already visible car surface in <image1>. Transfer material cues from <image2> only where supported: '
           +', '.join(phrases)+'. Keep the dark blue-gray paint and visible glass. Lock <image1> silhouette, camera, scale and location. '
           +job['geometry']+' Preserve the neutral gray background. No lettering, scene, or additional objects.')
    if attempt>1:
        if 'lost_bright_plate_cue' in failures: final+=' Retain the bright unlettered rectangular patch at the exact original location and brightness.'
        if 'flat_texture' in failures: final+=' Retain visible glass reflection gradients and trim contrast.'
        if 'temporal_jump' in failures: final+=' Minimize changes to luminance, hue and reflection strength.'
        final+=' Copy every visible boundary and all landmark positions from <image1>. Make only a subtle surface restoration.'
    return final

def jobs(stage):
    src=D/stage/'input'
    docs=read(src/'jobs.json')
    need([j['raw'] for j in docs]==STAGES[stage],'incomplete')
    for j in docs:
        need(read(src/stem(j['raw'])/'request.json')==j and j['inputs']==[sha(j['target']),sha(j['reference'])],'changed images')
        need(sha(Path(j['reference']).with_suffix('.json'))==j['proof_sha256'] and
            sha(BASE/stem(j['raw'])/'sensor.json')==j['sensor_sha256'],'changed metadata')
    return docs

def redo(row):
    return not row['approved'] and bool(row['metrics']['reject'])

def build(stage,attempt,mode='production'):
    preview=mode=='preview'
    refonly=mode=='reference_only'
    need(mode in ('preview','reference_only','production') and (mode=='production' or stage=='probe' and attempt==1),'scope')
    home=D/stage
    path=home/(mode if mode!='production' else f'try{attempt:02d}')
    previous={} if attempt==1 else {x['raw']:x for x in read(home/f'try{attempt-1:02d}'/'decision.json')['rows']}
    m=read(F/'fixed/manifest.json')
    m.update(jobs=[],references={},seed=41+attempt)
    need(m['num_inference_steps']==8 and m['history_disabled'] and m['checkpoint_sha256']==MODEL,'recipe')
    for j in jobs(stage):
        i=j['raw']
        if previous and not redo(previous[i]): continue
        name=stem(i)
        pefile=F/'prompts'/(name+'.json') if preview or refonly else home/'prompts'/(name+'.json')
        pe=read(pefile)
        need(pe['raw']==i and pe['model']=='Qwen/Qwen-Image-2.1-PE-I2I','wrong PE')
        if preview or refonly:
            need(pe['inputs']==[j['inputs'][0],sha(F/'fixed/a17_fixed.png')],'historical PE mismatch')
        else:
            need(pe['inputs']==j['inputs'] and pe['request']==j['request'] and pe['request_sha256']==sha(home/'input'/name/'request.json'),'unbound PE')
        text=pe['answer']['rewritten_prompt']
        text=text if refonly else prompt(j,text,attempt,previous[i]['reject'] if previous else [])
        layer='a17_'+name
        m['references'][layer]=name+'_ref.png'
        for f,n in zip((j['target'],j['reference']),(name+'.png',m['references'][layer])):
            q.store(path/n,Path(f).read_bytes())
        bind=dict(camera='front',input_sha256=j['inputs'][0],fixed_reference_sha256=j['inputs'][1],
                  pe_sha256=sha(pefile),mode=mode,proof=j['proof_sha256'],attempt=attempt)
        m['jobs'].append(dict(group='C',window=layer,raw=i,layer=layer,primary=name+'.png',prompt=text,bypass=None,
                              output='groups/C/a17/'+name+'.png',new_source_binding=bind))
    save(path/'manifest.json',m)
    print(mode,attempt,len(m['jobs']),'pending')

def finalize(stage,attempt,refonly=False):
    home=D/stage
    path=home/('reference_only' if refonly else f'try{attempt:02d}')
    build(stage,attempt,'reference_only' if refonly else 'production')
    manifest=read(path/'manifest.json')
    tasks={j['raw']:j for j in manifest['jobs']}
    old={} if attempt==1 else {x['raw']:x for x in read(home/f'try{attempt-1:02d}'/'decision.json')['rows']}
    last=None
    rows=[]
    for i in STAGES[stage]:
        name=stem(i); dest=home/'admitted'/name
        if i not in tasks and old[i]['approved']:
            doc=read(dest/'receipt.json')
            need(doc['approved'] and doc['output_sha256']==sha(dest/'front.png') and doc['sensor_sha256']==sha(BASE/name/'sensor.json'),'stale pass')
            need(stage=='probe' or not rows or rows[-1]['approved'],'broken sequence')
            before,mask,_,_=target(i)
            last=gates.normalize(q.load_image(dest/'front.png'),before,mask)
            rows.append(doc)
            continue
        origin=path
        actual=attempt
        if i in tasks:
            j=tasks[i]
        else:
            actual=old[i]['attempt']
            origin=home/f'try{actual:02d}'
            j=next(t for t in read(origin/'manifest.json')['jobs'] if t['raw']==i)
            need(sha(origin/j['output'])==old[i]['prediction_sha256'],'pending prediction drift')
        binding=j['new_source_binding']
        pred=origin/j['output']
        record=read(pred.with_suffix('.json')); call=record['effective_call']
        need(record['job']==j and call['job']==j and record['status']=='prediction_complete' and
             call['prompt']==j['prompt'] and call['seed']==41+actual and record['num_steps']==8 and
             record['runtime']['sample_sigmas']==q.trial.SIGMAS and
             np.allclose(record['timesteps'],np.array(q.trial.SIGMAS)*1000,atol=.001,rtol=0),'generation mismatch')
        need([(x['role'],sha(origin/x['path'])) for x in call['ordered_images']]==[
          ('current_geometry',binding['input_sha256']),('fixed_appearance',binding['fixed_reference_sha256'])],'image order')
        metrics,image,now=check(i,q.load_image(pred),last if stage!='probe' else None)
        block=stage!='probe' and rows and not rows[-1]['approved']
        last=now if not block and not metrics['reject'] else None
        reject=metrics['reject']
        if block: reject=reject+['await_previous']
        doc=dict(raw=i,camera='front',episode=E,sensor_sha256=sha(BASE/name/'sensor.json'),input_sha256=sha(BASE/name/'front.png'),
             approved=not reject and not refonly,attempt=actual,qwen_steps=8,reference_raw=10,source_latest_raw=i,
             reject=reject,metrics=metrics,binding=binding,prediction_sha256=sha(pred),record_sha256=sha(pred.with_suffix('.json')))
        if doc['approved']:
            q.png(dest/'front.png',image)
            doc['output_sha256']=sha(dest/'front.png')
            save(dest/'receipt.json',doc)
        rows.append(doc)
    save(path/'decision.json',dict(rows=rows,ready=all(row['approved'] for row in rows),
         failed=[r['raw'] for r in rows if r['metrics']['reject']],waiting=[r['raw'] for r in rows if 'await_previous' in r['reject']]))
    print('approved',sum(r['approved'] for r in rows),'of',len(rows))
if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='replay': replay()
    elif cmd=='prepare': prepare(args[0])
    elif cmd=='build': build(args[0],int(args[1]),*args[2:])
    elif cmd=='finish': finalize(args[0],int(args[1]),'reference_only' in args)
    else: raise ValueError(cmd)
