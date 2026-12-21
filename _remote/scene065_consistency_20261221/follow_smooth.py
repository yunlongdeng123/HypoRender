"""CPU counterpart to follow_replay.py. Evaluate only published smoothed clips.

Run with /root/autodl-tmp/envs/drivingeditor/bin/python -Bu follow_smooth.py
Use --verify to replay controller and physics from the new detection receipts.
"""
import hashlib, os, sys
from pathlib import Path

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
here=Path(__file__).resolve().parent
fixed=here/'follow_replay.py'
assert __debug__ and hashlib.sha256(fixed.read_bytes()).hexdigest()=='414a9bc79a9a8a802522e6137a4cb18d963cda88625afa162dca6a760caf1af9'
import follow_replay as r
import copy, json, math
import numpy as np
from collections import Counter
from statistics import median
from follow_replay import Follow, OUT, D, keep, read, sha, weights, raws

NEW=D/'follow_smooth'
SMOOTH=D/'driving/smooth/outputs.json'
BASE=('native','qwen','real','recam')
ROUTES=BASE+('smooth',)
verified={'detections.json':'71c624519fa9d47bd24718178bf3894785649b44293f6e82a73012aac33e0239',
    'summary.json':'b24c9debb012bfbdb3f2aed3d883443bee441348ccdc1373cd6ced9ea4ca6348',
    'traces_010.json':'c4c9094156d4d7da51c11ffb65fbf9fc5fa23e877cc07c3d58ee6db1572ecd7f',
    'traces_039.json':'cf9bb7cb2fdc65a284f4bedca438820378300d48a03a30f8e04d03d74e31f603'}
for p,v in verified.items():
    assert sha(OUT/p)==v
old=read(OUT/'detections.json')
assert old['source_pins']==r.pins and old['inputs']==r.src

def write(name,data):
    NEW.mkdir(exist_ok=True)
    p=NEW/name
    text=json.dumps(data,indent=1,allow_nan=False,ensure_ascii=False)+'\n'
    if p.exists():
        assert text==p.read_text(),p
    else:
        tmp=p.with_suffix('.part')
        tmp.write_text(text)
        tmp.replace(p)

def existing():
    infer,meta=keep.network(weights)
    assert meta==old['network']
    a=Follow()
    calls=0
    def check(i,mode,agent,row):
        obs=r.observe(i,mode,agent,infer)
        assert all(row[k]==v for k,v in obs.items()),(i,mode,'replay')
    for i,item in enumerate(old['history']):
        check(i,'native',a,item)
        calls+=1
    assert vars(a)==old['prefix_state']
    for key in BASE:
        agent=copy.deepcopy(a)
        for i,item in zip(raws,old['rows'][key]):
            check(i,key,agent,item)
            calls+=1
        print('Exact repeated RGB, detections and decisions',key,flush=True)
    assert calls==91
    write('original_replay.json',dict(detector=meta,source=sha(fixed),original=verified,history=39,
                                    clip_routes=list(BASE),clip_per_route=13,exact_repeated_calls=calls))

def index():
    rows=read(SMOOTH)['rows']
    m={(x['raw'],x['camera']):x for x in rows}
    assert len(rows)==39 and set(m)==set(r.idx)
    for k,x in m.items():
        assert x['source_condition_sha256']==r.idx[k]['source_condition_sha256']==r.book[k][0]['condition']['sha256']
        assert x['frame_path']!=r.idx[k]['frame_path']
        assert x['frame_path'].endswith('.png') and sha(x['frame_path'])==x['frame_sha256']
    return m

def act(agent,ds):
    return agent.act([b for b in ds if b[1] in (3,6,8)])

def prefix():
    agent=Follow()
    for h in old['history']:
        assert act(agent,h['detections'])==h['policy']
    assert vars(agent)==old['prefix_state']
    return agent

def run():
    m=index()
    infer,meta=keep.network(weights)
    assert meta==old['network']
    agents=[prefix(),prefix()]
    records=[]
    for i in raws:
        images=[]
        for c in keep.CAMS:
            x=m[i,c]
            images.append(keep.image(x['frame_path'],x['frame_sha256'],x['frame_rgb_sha256']))
        out=[]
        for agent in agents:
            ds=infer(images)
            out.append(dict(raw=i,rgb=[keep.digest(im.tobytes()) for im in images],
                            detections=ds,policy=act(agent,ds)))
        assert out[0]==out[1]
        obs=out[0]
        masks=r.masks(i)
        obs['front_owner']=r.attribution(masks[1],obs['policy']['detected_box'])
        obs['side_owners']=[dict(camera=keep.CAMS[b[0]],box=b,owner=r.attribution(masks[b[0]],b[3:]))
                for b in obs['detections'] if b[1] in (3,6,8) and b[0] in (0,2)
                and b[5]-b[3]>=192 and b[6]>=246 and b[4]>110]
        records.append(obs)
        print('Smooth',i,obs['policy']['target_mps'],flush=True)
    write('detections.json',dict(source=str(SMOOTH),sha256=sha(SMOOTH),rows=records,detector=meta,
          repeat_exact=13,detector_batches=26,changed_pixels_by_view_count=sum(
             m[k]['frame_rgb_sha256']!=r.idx[k]['frame_rgb_sha256'] for k in m)))

def swapped(a,b):
    agent=prefix()
    mixed=[]
    for sides,front in zip(a,b):
        boxes=[d for d in sides['detections'] if d[0] in (0,2)]
        boxes.extend(d for d in front['detections'] if d[0] not in (0,2))
        boxes.sort(key=lambda x:x[0])
        p=act(agent,boxes)
        assert p['monocular_gap_m']==front['policy']['monocular_gap_m']
        assert p['nearby_side_views']==sides['policy']['nearby_side_views']
        mixed.append(dict(raw=sides['raw'],policy=p,detections=boxes))
    return mixed

def mechanisms(rows):
    # Decompose the fixed driver, with no new policy: probe each original crop
    # alone to identify each selected width, then reproduce their median.
    detail=[]
    memory={k:list(old['prefix_state']['ranges']) for k in ROUTES}
    for i in raws:
        front_mask=r.masks(i)[1]
        steps={}
        for key in ROUTES:
            item=rows[key][i-39]
            crops=[]
            for j in (1,3,4,5):
                one=act(Follow(),[d for d in item['detections'] if d[0]==j])
                if one['width_px'] is not None:
                    owner=r.attribution(front_mask,one['detected_box'])
                    crops.append(dict(crop=j,width=one['width_px'],owner=owner))
            w=median(c['width'] for c in crops)
            p=item['policy']
            assert w==p['width_px'] and p['reason']=='follow'
            raw_gap=520.4241797641531*1.90/w-2.48
            memory[key]=(memory[key]+[raw_gap])[-3:]
            gap=median(memory[key])
            side=.4 if p['nearby_side_views'] else 0.
            room=max(0.,gap-3.6-side)
            target=min(10.,.62*room,math.sqrt(2*1.35*room))
            assert gap==p['monocular_gap_m'] and target==p['target_mps']
            steps[key]=dict(width=w,selected=crops,raw_gap=raw_gap,median_gap=gap,side_allowance=side,
                            nearby=p['nearby_side_views'],target=target)
        detail.append(dict(raw=i,steps=steps))
    return detail

def distances(a,b):
    delta=np.asarray(b,dtype=float)-np.asarray(a,dtype=float)
    return dict(mae=float(np.mean(abs(delta))),signed_mean=float(delta.mean()),
                peak_abs=float(max(abs(delta))),end=float(delta[-1]),
                lower=int((delta < -1.e-9).sum()),higher=int((delta > 1.e-9).sum()))

def visual(rows,detail):
    results={}
    for k in ROUTES:
        data=rows[k]
        selected=[s for t in detail for s in t['steps'][k]['selected']]
        widths=[x['policy']['width_px'] for x in data]
        targets=[x['policy']['target_mps'] for x in data]
        out=dict(mode=dict(Counter(x['policy']['reason'] for x in data)),
                 nearby_raw=[x['raw'] for x in data if x['policy']['nearby_side_views']],
                 near_owners=dict(Counter(z['owner']['actor'] if z['owner'] else 'unknown'
                        for x in data for z in x['side_owners'])),
                 representative_owner=dict(Counter((x['front_owner'] or {}).get('actor','unknown') for x in data)),
                 selected_owners=dict(Counter((s['owner'] or {}).get('actor','unknown') for s in selected)),
                 mean_abs_width_step=float(np.mean(abs(np.diff(widths)))),
                 mean_abs_target_step=float(np.mean(abs(np.diff(targets)))))
        for ref in ('native','qwen','real'):
            if ref==k:
                continue
            dif={}
            for m in ('width','raw_gap','median_gap','target'):
                dif[m]=distances([x['steps'][ref][m] for x in detail],[x['steps'][k][m] for x in detail])
            cams={}
            for j,name in enumerate(keep.CAMS):
                def select(x):
                    return dict(x,detections=[b for b in x['detections'] if b[0]==j])
                pairs=[keep.compare(select(l),select(t)) for l,t in zip(rows[ref],data)]
                cams[name]={m:sum(x[m] for x in pairs) for m in
                              ('reference','candidate','matched','missing','added','person_reference','person_unmatched')}
            total={m:sum(v[m] for v in cams.values()) for m in cams[keep.CAMS[0]]}
            out['vs_'+ref]=dict(**dif,by_camera=cams,all_views=total)
        results[k]=out
    return results

def direction(trace):
    x=[t for t in trace['trace'] if 'accel' in t]
    return dict(braking=[t['raw'] for t in x if t['accel']<0],
                accelerating=[t['raw'] for t in x if t['accel']>0],
                mean_abs_accel=float(np.mean([abs(t['accel']) for t in x])),
                mean_abs_jerk=float(np.mean([abs(t['jerk']) for t in x])))

def finish():
    index()
    archive=read(NEW/'original_replay.json')
    assert archive['original']==verified and archive['exact_repeated_calls']==91
    d=read(NEW/'detections.json')
    recipe=read(SMOOTH)
    assert d['sha256']==sha(SMOOTH) and d['repeat_exact']==13
    assert recipe['raw_qwen']==sha(r.Q/'outputs.json')
    assert all(x['qwen_sha256']==r.idx[x['raw'],x['camera']]['frame_sha256'] for x in recipe['rows'])
    rows={k:old['rows'][k] for k in BASE}
    rows['smooth']=d['rows']
    assert rows['smooth'][0]==rows['qwen'][0]
    for k in ('qwen','smooth'):
        rows[k+'_front']=swapped(rows['native'],rows[k])
        rows[k+'_sides']=swapped(rows[k],rows['native'])
    rows['smooth_front_qwen_sides']=swapped(rows['qwen'],rows['smooth'])
    rows['qwen_front_smooth_sides']=swapped(rows['smooth'],rows['qwen'])
    detail=mechanisms(rows)
    write('widths.json',detail)
    summary=dict(original=verified,script=sha(__file__),reference_script=sha(fixed),
                 raw_qwen=recipe['raw_qwen'],smooth_recipe=recipe['recipe'],smooth_index=d['sha256'],
                 new_detections=sha(NEW/'detections.json'),original_replay=sha(NEW/'original_replay.json'),
                 detectors=dict(original_calls=91,smoothed_calls=26,repeat_verified=13,**d['detector']),
                 changed_views=d['changed_pixels_by_view_count'],widths_sha256=sha(NEW/'widths.json'),
                 raw_range=[39,51],last_state=52,prefix='35K raw000-038',gpu_calls=0,
                 controls='13 commands, 14 states. Positive acceleration speeds up. Changes are candidate minus reference.',
                 width='Median of eligible front detections across full image and 3 crops, native 480x320 coordinates.',
                 identity='Post hoc dominant 35K owner within selected boxes, not a detector label.',
                 scope='Fixed camera replay. No new render, NPC response, static collision test or learned planner.',
                 detection=visual(rows,detail),takeovers={})
    for n in (39,10):
        file=f'traces_{n:03d}.json'
        frozen=read(OUT/file)
        traces={k:r.replay(obs,old['history'],n-10) for k,obs in rows.items()}
        assert all(traces[k]==frozen[k] for k in frozen)
        write(file,traces)
        direct={k:dict(**direction(x),last=x['last'],accel_clipped=x['accel_limit_count'],
                       jerk_clipped=x['jerk_limit_count'],contacts=x['bounds']) for k,x in traces.items()}
        delta={}
        def add(key,ref):
            t,u=traces[key],traces[ref]
            diff=r.differences(u,t)
            diff['different_accel_sign']=[x['raw'] for x,y in zip(t['trace'][:-1],u['trace'][:-1])
                                           if np.sign(x['accel'])!=np.sign(y['accel'])]
            delta[key+'_minus_'+ref]=diff
        for ref in ('real','native'):
            for k in ROUTES:
                if k!=ref:
                    add(k,ref)
        for key in ('qwen','smooth'):
            add(key+'_front','native')
            add(key+'_sides','native')
        for key in ('smooth','smooth_front_qwen_sides','qwen_front_smooth_sides'):
            add(key,'qwen')
        summary['takeovers'][str(n)]=dict(trace_sha256=sha(NEW/file),old_traces_exact=len(frozen),
                                          actions=direct,delta=delta)
    write('summary.json',summary)
    print('PASS',NEW/'summary.json',sha(NEW/'summary.json'),flush=True)
    for key in ('native','qwen','smooth','real'):
        s=summary['detection'][key]
        a=summary['takeovers']['39']['actions'][key]
        print(key,s['selected_owners'],s['nearby_raw'],a['braking'],a['mean_abs_jerk'],
              s.get('vs_real',{}).get('all_views'))
    for n in ('39','10'):
        for key,diff in summary['takeovers'][n]['delta'].items():
            if 'smooth' in key or key in ('qwen_minus_real','native_minus_real'):
                print(n,key,'target accel speed shift jerk MAE',
                      [round(diff[m]['mae'],6) for m in ('target','accel','speed','shift','jerk')],
                      'end',diff['shift']['end'],'sign changes',diff['different_accel_sign'])

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:
        finish()
    elif not sys.argv[1:]:
        # Keep PyTorch inter-op setup in separate processes.
        import subprocess
        for f in ('existing','run'):
            subprocess.run([sys.executable,'-Bu','-c','import follow_smooth as s; s.'+f+'()'],
                           check=True,cwd=here)
        finish()
    else:
        raise SystemExit('use no arguments or --verify')

