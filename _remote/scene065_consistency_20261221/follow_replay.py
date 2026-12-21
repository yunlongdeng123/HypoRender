"""Frozen SSDLite/Follow and R11 actuator. Same logged camera stream, CPU only.
Use /root/autodl-tmp/envs/drivingeditor/bin/python -Bu follow_replay.py.
"""
import ast, copy, gzip, hashlib, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1',
                  NUMEXPR_NUM_THREADS='1', MKL_DYNAMIC='FALSE')
sys.dont_write_bytecode = True
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-4:])
os.nice(12)
import numpy as np
from PIL import Image

A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
D=W/A.name
OUT=D/'follow'
F=A.parent/'scene065_edit_20261213/progressive'
P=A.parent/'scene065_nvs_20261218/driving'
DATA=W/'hugsim_alignment_20261206/data'
M=W/'scene065_edit_20261213/metric/progressive/full_right10_01'
Q=D/'generation/qwen_full/clip'
weights=Path('/root/.cache/torch/hub/checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth')
routes=('native','qwen','real','recam','native_repeat','qwen_repeat')
raws=range(39,52)
pins={}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pin(p,d):
    if sha(p)!=d:
        raise ValueError(str(p))
    pins[str(p)]=d
    return p

def read(p):
    return json.loads(p.read_bytes())

def save(name,data):
    p=OUT/name
    out=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    if p.exists():
        assert out==p.read_text(),p
    else:
        t=p.with_suffix('.part')
        t.write_text(out)
        t.replace(p)

def selected(p,d,names):
    # The original renderer imports an obsolete runtime. Compile the exact,
    # pinned controller and geometry definitions without those imports.
    src=ast.parse(pin(p,d).read_text())
    nodes=[x for x in src.body if getattr(x,'name',None) in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())

if not __debug__:
    raise RuntimeError('Validation requires assertions')
TAKEOVER=10
selected(F/'full_vision_loop.py','e630ef22ee591edb410fe021efe7194652b39ac436f713cb9fec2c90e0dec31b',{'Drive'})
selected(F/'full_vision_assess.py','1be72101a73532b257c7a5e1b38578beefa008195e31c874c0aaca6f3539d081',
         {'first','offsets','contact'})
selected(F/'full_state_cases.py','64b1d62f7d51866293f3bd6e2698bda20b7327289b0420a1c17cdc9b89e23d5b',{'footprints'})
pin(P/'keep_probe.py','442ab158b0ff59d3a281b74f4bdf3ebe65db0a31dee0462f04900430a8ad837e')
sys.path.insert(0,str(P))
import keep_probe as keep
Follow=keep.policy(pin(F/'full_vision_rgb.py',keep.POLICY))
pin(weights,keep.WEIGHTS)
old=read(pin(P/'four.json','9e7e7c20dbe7a69ec70b8f4cc004d68dde51971cff92b8e88531e1167522e4a1'))
src,book=keep.book(keep.ROOT)
assert src==old['pins']
clip=read(pin(Q/'outputs.json','a00b41e7e38e695ba88c9e50c5faf80eb18998a524e265c0384efdd17e2a572e'))
inputs=read(pin(Q/'inputs.json',clip['input_sha256']))
idx={(r['raw'],r['camera']):r for r in clip['rows']}
assert set(idx)=={(i,c) for i in raws for c in keep.CAMS} and len(clip['rows'])==len(inputs['rows'])==39
for k in inputs['rows']:
    key=k['raw'],k['camera']
    r=idx[key]
    v=book[key][0]
    assert r['source_condition_sha256']==k['source_condition_sha256']==v['condition']['sha256']
    assert r['steps']==8 and k['timestamp_s']==v['timestamp_s'] and r['frame_rgb_sha256']!=v['condition']['rgb_sha256']
track=pin(DATA/'physics/map_tracks.json.gz','e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a')
frames=json.loads(gzip.decompress(track.read_bytes()))['frames']
mapping=read(pin(DATA/'actor_mapping.json','5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1'))
aliases=read(pin(F.parent/'candidates.json','e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80'))['aliases']
names={v:k for k,v in aliases.items()}
ids={v:names[k] for k,v in mapping['track_to_owner'].items()}
rig=read(pin(M/'complete.json','070aa51a12e097f0b5ba4bfd993636ba5a2c1c800922cea363f61553eff453b4'))
sources={}
for camera,reg in rig['receipts'].items():
    folder=M/'native/right10'/camera
    sources['CAM_'+camera.upper()]=(folder,read(pin(folder/'complete.json',reg))['rows'])
scene=SimpleNamespace(stamps=[],base=[])
for f in frames:
    T=np.array(f['ego'])
    T[:3,3]+=f['map_offset']
    scene.base.append({'ego':T})
    scene.stamps.append(f['timestamp_us'])

def masks(i):
    images=[]
    for cam in keep.CAMS:
        folder,rows=sources[cam]
        row=rows[i]
        path=folder/f'raw{i:03d}'/'base_owner.png'
        assert row['raw']==i and row['base']==book[i,cam][0]['native_condition_rgb_sha256']
        assert sha(path)==row['files']['base_owner.png']
        with Image.open(path) as img:
            a=np.array(img)
        assert a.shape==(320,480)
        a[:22]=0
        a[299:]=0
        images.append(a)
    return images

def attribution(mask,b):
    if b is None:
        return None
    x,y,u,v=b
    a=mask[max(0,int(y)):math.ceil(v),max(0,int(x)):math.ceil(u)]
    counts=Counter(int(i) for i in a.ravel() if int(i) in ids)
    if not counts:
        return None
    tag,n=counts.most_common(1)[0]
    return {'actor':ids[tag],'pixels':n,'fraction_of_box':n/a.size}

def packet(i,mode):
    rgb=[]
    key=mode.replace('_repeat','')
    for c in keep.CAMS:
        native,reference,cal=book[i,c]
        assert native['raw']==i and native['camera']==c
        doc={'native':native['condition'],'real':native['source'],'recam':reference,'qwen':idx.get((i,c))}[key]
        pre='frame_' if key in ('recam','qwen') else ''
        im=keep.image(doc[pre+'path'],doc[pre+'sha256'],doc[pre+'rgb_sha256'])
        rgb.append(im)
    return rgb

def observe(i,mode,agent,infer):
    rgb=packet(i,mode)
    boxes=infer(rgb)
    act=agent.act([b for b in boxes if b[1] in (3,6,8)])
    hashes=[keep.digest(im.tobytes()) for im in rgb]
    return dict(raw=i,rgb=hashes,detections=boxes,policy=act)

def occ(i,x):
    f=frames[i]
    T=scene.base[i]['ego'].copy()
    T[:2,3]+=x*T[:2,0]/np.linalg.norm(T[:2,0])
    roster={'ego':dict(pose=T,dims=[5.224,2.05,1.8])}
    for b in f['boxes']:
        yaw=b['yaw']
        R=np.eye(4)
        R[:2,:2]=[[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]]
        R[:3,3]=np.array(b['xyz'])+f['map_offset']
        key=names.get(b['track_id'],b['track_id'])
        roster[key]=dict(pose=R,dims=b['dimensions'])
    return footprints({'actors':roster})

def detect():
    OUT.mkdir(exist_ok=True)
    infer,meta=keep.network(weights)
    print('SSDLite',meta,flush=True)
    agent=Follow()
    past=[]
    for i in range(39):
        past.append(observe(i,'native',agent,infer))
        if i%10==0:
            print('Shared prefix',i,flush=True)
    rows={k:[] for k in routes}
    agents={k:copy.deepcopy(agent) for k in routes}
    for i in raws:
        owners=masks(i)
        for mode in routes:
            obs=observe(i,mode,agents[mode],infer)
            p=obs['policy']
            obs['front_owner']=attribution(owners[1],p['detected_box'])
            obs['side_owners']=[dict(camera=keep.CAMS[b[0]],box=b,owner=attribution(owners[b[0]],b[3:]))
                for b in obs['detections'] if b[1] in (3,6,8) and b[0] in (0,2)
                and b[5]-b[3]>=192 and b[6]>=246 and b[4]>110]
            assert set(p['nearby_side_views'])=={z['box'][0] for z in obs['side_owners']}
            rows[mode].append(obs)
        for key in ('native','qwen'):
            assert rows[key][-1]==rows[key+'_repeat'][-1], (i,key,'non-deterministic')
        print(i,[(key,round(rows[key][-1]['policy']['target_mps'],3),
                  rows[key][-1]['policy']['nearby_side_views']) for key in routes[:4]],flush=True)
    data=dict(inputs=src,source_pins=pins,network=meta,history=past,rows=rows,
              prefix_state=vars(agent),preprocessing='832x480 to native 480x320 inverse affine and black bands',
              detector_passes=39+13*len(routes),threads=1,repeat_exact=True,device='cpu')
    save('detections.json',data)
    print('Detections verified',sha(OUT/'detections.json'),flush=True)
    return data

def replay(sequence,history,start):
    # Both windows use the same original actuator. Start=29 means raw039 is
    # local index 10. No sensor look-ahead: the last command lands at raw052.
    clock=SimpleNamespace(stamps=scene.stamps[start:],base=scene.base[start:])
    d=Drive(clock)
    agent=Follow()
    trace=[]
    boxes=[]
    for raw,r in enumerate(history+sequence):
        assert raw==r['raw']
        act=agent.act([b for b in r['detections'] if b[1] in (3,6,8)])
        assert act==r['policy']
        if raw<start:
            continue
        i=raw-start
        d.arrive(i)
        previous=d.a
        a=d.setpoint(i,act['target_mps'])
        if raw<39:
            continue
        dt=(clock.stamps[i]-clock.stamps[i-1])*1.e-6
        ideal=1.8*(act['target_mps']-d.v)
        clipped=min(2.5,max(-4.5,ideal))
        assert math.isclose(a,previous+float(np.clip(clipped-previous,-3*dt,3*dt)),abs_tol=1.e-10)
        boxes.append(occ(raw,d.x))
        trace.append(dict(raw=raw,dt_s=dt,speed=d.v,shift=d.x,accel=a,target=act['target_mps'],
                    requested_accel=ideal,accel_limited=ideal!=clipped,jerk_limited=abs(clipped-previous)>3*dt,
                    jerk=(a-previous)/dt))
    d.arrive(52-start)
    boxes.append(occ(52,d.x))
    trace.append(dict(raw=52,speed=d.v,shift=d.x))
    hit=contact(boxes,'ego')
    assert len(trace)==14
    for before,after in zip(trace,trace[1:]):
        dt=(scene.stamps[after['raw']]-scene.stamps[before['raw']])*1.e-6
        ego=scene.base[before['raw']]['ego']
        future=scene.base[after['raw']]['ego']
        u=ego[:2,0]/np.linalg.norm(ego[:2,0])
        dx=(future[:2,3]-ego[:2,3])@u
        v=before['speed']+before['accel']*dt
        assert v>0 and abs(v-after['speed'])<1.e-10
        assert abs(after['shift']-before['shift']+dx-(before['speed']+v)*dt/2)<1.e-10
    front=offsets(np.array([r['ego'] for r in boxes]),np.array([r['a9'] for r in boxes]))[0]
    return dict(trace=trace,first=trace[0],last=trace[-1],bounds=hit,front_gap_a9_min_m=float(front.min()),
                accel_limit_count=sum(r['accel_limited'] for r in trace[:-1]),
                jerk_limit_count=sum(r['jerk_limited'] for r in trace[:-1]),
                peak_abs_jerk=float(max(abs(r['jerk']) for r in trace[:-1])))

def differences(a,b):
    out={}
    for k in ('target','accel','speed','shift','jerk'):
        pairs=[(x['raw'],y[k]-x[k]) for x,y in zip(a['trace'],b['trace']) if k in x]
        i=max(pairs,key=lambda t:abs(t[1]))
        t=np.array([delta for _,delta in pairs])
        changed=[i for i,d in pairs if abs(d)>1.e-9]
        out[k]=dict(first_changed=changed[0] if changed else None,n_changed=len(changed),
                    mae=float(np.mean(abs(t))),peak_abs=abs(i[1]),peak_raw=i[0],signed_peak=i[1],end=pairs[-1][1])
    return out

def detection_summary(rows):
    out={}
    for key in routes[:4]:
        a=rows[key]
        info=dict(target_valid=sum(r['policy']['width_px'] is not None for r in a),
                  states=dict(Counter(r['policy']['reason'] for r in a)),
                  nearby_raws=[r['raw'] for r in a if r['policy']['nearby_side_views']],
                  front_owner_counts=dict(Counter((r['front_owner'] or {}).get('actor','none') for r in a)),
                  side_owner_raws={k:[r['raw'] for r in a if any((z['owner'] or {}).get('actor')==k
                                   for z in r['side_owners'])] for k in ('a11','a17')},
                  target_mean=float(np.mean([r['policy']['target_mps'] for r in a])),
                  target_mean_abs_step=float(np.mean(abs(np.diff([r['policy']['target_mps'] for r in a])))))
        for ref in ('real','native'):
            pairs=[keep.compare(x,y) for x,y in zip(rows[ref],a)]
            info['vs_'+ref]=dict(**{k:sum(p[k] for p in pairs) for k in
                ('reference','candidate','matched','missing','added','person_reference','person_unmatched','reason_changed')},
                target_mae=float(np.mean([p['speed_abs_mps'] for p in pairs])),
                nearby_changes=[r['raw'] for l,r in zip(rows[ref],a) if
                    l['policy']['nearby_side_views']!=r['policy']['nearby_side_views']])
        out[key]=info
    return out

def finish(d):
    assert d['source_pins']==pins and d['inputs']==src and d['repeat_exact']
    assert len(d['history'])==39
    rows=d['rows']
    for key in ('native','qwen'):
        assert len(rows[key])==13 and rows[key]==rows[key+'_repeat']
    # Exchange complete camera outputs, never actors or pixels. The detector
    # runs per crop and the policy is unchanged. This isolates the side flag.
    for key,side,front in [('qwen_front','native','qwen'),('qwen_sides','qwen','native')]:
        agent=Follow()
        for r in d['history']:
            assert agent.act([b for b in r['detections'] if b[1] in (3,6,8)])==r['policy']
        rows[key]=[]
        for l,r in zip(rows[side],rows[front]):
            ds=[b for b in l['detections'] if b[0] in (0,2)]+[b for b in r['detections'] if b[0] not in (0,2)]
            ds.sort(key=lambda b:b[0])
            act=agent.act([b for b in ds if b[1] in (3,6,8)])
            assert act['monocular_gap_m']==r['policy']['monocular_gap_m']
            assert act['nearby_side_views']==l['policy']['nearby_side_views']
            rows[key].append(dict(raw=r['raw'],detections=ds,policy=act))
    historical=[]
    for i in (39,51):
        archived=next(r for r in old['rows'] if r['raw']==i)
        for k in ('native','real','recam'):
            r=rows[k][i-39]
            assert [v['rgb_after_restore'][k] for v in archived['views']]==r['rgb']
            single=Follow().act([b for b in r['detections'] if b[1] in (3,6,8)])
            before=archived['observations'][k]['policy']
            historical.append(dict(raw=i,route=k,old=before['target_mps'],current=single['target_mps'],
                                   reason_equal=before['reason']==single['reason']))
    result=dict(scene='waymo-val-065',scope='Fixed original images, temporal Follow with R11 longitudinal response',
                script=sha(__file__),source_pins=pins,detector=d['network'],detector_batches=d['detector_passes'],
                historical_runtime=old['network'],archived_single_frame_comparison=historical,
                raw=[39,51],shared_history_35k=[0,38],last_state_raw=52,cameras=keep.CAMS,
                clip_source='original Qwen RGB without smoothing or alpha blending',
                checks=dict(native_and_qwen_repeated_exact=26,unmodified_drive_replayed=True,
                            no_gpu=True,training=0,active_simulator_edits=0),
                detection=detection_summary(rows),input_sha256=sha(OUT/'detections.json'),
                definitions=dict(target='m/s',speed='m/s',shift='longitudinal displacement relative to log, m',
                    accel='m/s^2',jerk='m/s^3',matches='same class and camera, IoU >= 0.5, no central crops',
                    owner='dominant nonzero native 35K identity in reported box, measured after decision',
                    contacts='ego against logged annotated actors, planar SAT with original 10 substep bound',
                    qwen_front='native side detections, Qwen front including crops',
                    qwen_sides='Qwen side detections, native front including crops'),
                boundaries=['No pose feedback into images, no NPC response, no static obstacle test',
                            'No association enters the policy, no UniAD, VAD or SparseDrive',
                            '39 to 51 original image inputs, 13 commands, 14 physical states through raw052',
                            'raw039 takeover uses logged speed and zero initial acceleration; raw010 retains shared actuator history'],
                takeovers={})
    for start in (29,0):
        traces={key:replay(seq,d['history'],start) for key,seq in rows.items()}
        for key in ('native','qwen'):
            assert traces.pop(key+'_repeat')==traces[key]
        diff={k+'_minus_'+ref:differences(traces[ref],traces[k]) for ref in ('native','real')
              for k in traces if k!=ref}
        diff['qwen_minus_qwen_front']=differences(traces['qwen_front'],traces['qwen'])
        save('traces_%03d.json'%(start+10),traces)
        compact={k:{f:v for f,v in x.items() if f!='trace'} for k,x in traces.items()}
        result['takeovers'][str(start+10)]=dict(executed=compact,delta=diff,
                              traces_sha256=sha(OUT/('traces_%03d.json'%(start+10))))
    save('summary.json',result)
    print('PASS',OUT/'summary.json',sha(OUT/'summary.json'),flush=True)
    print(result['takeovers']['39']['delta']['qwen_minus_native'])
    print(result['detection'])

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:
        finish(read(OUT/'detections.json'))
    elif not sys.argv[1:]:
        finish(detect())
    else:
        raise SystemExit('use no arguments or --verify')

