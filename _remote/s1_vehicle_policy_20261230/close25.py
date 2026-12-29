"""CPU-only S1 25K closure. Run with python -IB close25.py U or V [--write].
--self-test checks closed historical evidence without training, weight I/O or writes.
Run the stage verifier, archive and benchmark for each milestone before closure.
"""
import argparse, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.nice(19 - os.nice(0))
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
if not __debug__:
    raise RuntimeError('Assertions required')
D = Path(__file__).resolve().parent
R = D.parent
W = Path('/root/autodl-tmp/_wsjob')
CLOUD = Path('/cloud/cloud-s3fs')
VAULT = CLOUD/'HypoRender-065-20261219/_wsjob'
Z = W/'s1_h35_20261227'
PLAN = 'b14742aab8ab7df3a0632ca0f8740c8c5185639d8e3a0f9bf1a37bdc01077b6d'
ARMS = {
    'U': ('s1_vehicle_b6_20261229','B6',
          'e6ebe36e78cd0ecc68e651aabf6f3a1de2fcc1e8ee9cf461fbb488151ecab706',
          'c84089b51bc585a6d53512cac5ff8fac14d0d78c92b77d50e74f2ddfbfd15d96',
          '3aefbc88d9f370b4110739222ab4ff3a60175e2f16ef3e2ca34cae4d19256e22'),
    'V': ('s1_vehicle_guarded_20261230','B6-guarded',
          '470db641a644354bc989604e14e999697328e9727e6540bdeb6d237a791fd5fe',
          'c4d279e0d5e93baee903cdc8cbc9ca0f63887a3c16ed3742c50ddacd9f18bf69',
          '472281ebd2adf5c47385d77d749bc8dc0fd69d6ba244aa2ed696025bbeb81b19')}
CAM = ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
# Canonical six-field draws from coord/trials/z1/job then scale_z through Z25.
KEYS = ('step','camera_name','raw','observation_id','pose_timestamp','time_shift')
REFERENCE = '6a8d9916d68ac1858393dd5bb72850b98f8218c4ca65f3974845aaa23ecb85c3'
CAMERAS = '98ef8ef5f6fd2faea3dae3ccfde1e8e85c608a73c84214a2facc8f85cadc98bd'
STEPS = (10000,15000,20000,25000)

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def ensure_space(job):
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE',str(CLOUD)]).strip() == b'fuse.s3fs'
    for p in (Path('/'), D, job):
        assert shutil.disk_usage(p).free >= 10_000_000_000, p

def exact(eq, parent):
    assert eq['parent']==parent and eq['exact'] and not eq['exclusions']
    assert min(eq['tensors'],eq['arrays'])>0

class History:
    def __init__(self):
        self.last = 0
        self.draws = hashlib.sha256()
        self.cams = hashlib.sha256()
        self.topology = None

    def add(self, v, sample):
        i = v['step']
        assert i == self.last+1, ('formal gap',self.last,i)
        self.last = i
        self.draws.update(json.dumps(sample,allow_nan=False).encode()+b'\n')
        self.cams.update(f"{i},{v['raw']},{v['camera_name']}\n".encode('ascii'))
        if i >= 15000:
            sizes = [v['static_points'],v['dynamic_points']]
            if i == 15000:
                self.topology = sizes
            assert self.topology == sizes, i

    def verify(self):
        assert self.last==25000 and self.draws.hexdigest()==REFERENCE and self.cams.hexdigest()==CAMERAS

def logcheck(folder, first, last, history=None, window=0, grid=True):
    log, trace = hashlib.sha256(), hashlib.sha256()
    n, seconds, replay = 0, 0., []
    with (folder/'steps.jsonl').open('rb') as f:
        for line in f:
            log.update(line)
            row = json.loads(line)
            i = row['step']
            assert i == first+n <= last and math.isfinite(row['loss']), (folder,i)
            assert row['camera_name'] in CAM and 0<=row['raw']<=198 and row['raw']%5!=4
            assert row['iteration_cuda_event_seconds']>0 and row['memory_peak_mib']>0
            if grid:
                s=row['stats']
                assert s['grid_arm']=='B6' and s['rgb_first_960']==500
                assert s['rgb_phase']==('R' if i<=2000 else 'SH')
                assert [s['geometry_width'],s['geometry_height']]==[480,320]
                assert [s['rgb_width'],s['rgb_height']]==([480,320] if i<500 else [960,640])
                cap=672078+(997952-672078)*(4 if i<5001 else 6 if i<10001 else 7 if i<12501 else 8)//8
                assert 0<row['dynamic_points']<=cap
            sample = [row[k] for k in KEYS]
            if history is not None:
                history.add(row,sample)
            trace.update(json.dumps([i,*sample[3:]],allow_nan=False).encode()+b'\n')
            if window and window<i<=window+11:
                replay.append((sample,row['static_points'],row['dynamic_points'],row['loss']))
            n+=1
            seconds+=row['iteration_cuda_event_seconds']
    assert n==last-first+1 and n>0 and math.isfinite(seconds)
    done=read(folder/'finished.json')
    assert done['status']=='TRAIN_CHECKPOINT_COMPLETE' and done['step']==done['counters']['optimizer_updates']==last
    assert math.isclose(seconds,done['training_cuda_event_seconds'],rel_tol=1e-10)
    if history is not None:
        assert not done['counters']['smoke']
    return dict(log=log.hexdigest(),draws=trace.hexdigest(),cuda_s=seconds,updates=n),replay

def replay_error(a,b,expected):
    assert len(a)==len(b)==11
    assert all(x[:3]==y[:3] for x,y in zip(a,b))
    err=max(abs(x[3]-y[3]) for x,y in zip(a,b))
    assert err==expected and err<=.002, (err,expected)
    return err

def archive(job, folder, stamp, required, aux):
    """The archive writer rehashes cloud objects. Check sidecars, locations and lengths here."""
    p=folder/'archive.json'
    a=read(p)
    assert a['sha' if (folder/'receipt.json').exists() else 'stamp']==stamp
    states={}
    for rel,e in a['files'].items():
        if 'data' not in e:
            continue
        q=job/rel
        assert q.is_relative_to(job) and '..' not in q.parts and q.suffix=='.pt'
        meta=q.with_suffix('.pt.json')
        m=read(meta)
        t=e['data']
        dest=Path(t['path'])
        assert dest.parent==(VAULT/job.name/'states'/t['sha256']/rel).parent
        assert dest.name in (q.name,'v1_'+q.name,'v2_'+q.name)
        assert e==read(q.with_suffix('.cloud.json')) and e['link']==q.is_symlink()
        assert m['status']=='COMPLETE_STATE_SAVED' and m['step']==e['step']
        assert m['sha256']==t['sha256'] and m['bytes']==t['bytes']==q.stat().st_size==dest.stat().st_size
        assert sha(meta)==e['meta']['sha256'] and meta.stat().st_size==e['meta']['bytes']
        if e['link']:
            assert q.resolve(strict=True)==dest.resolve(strict=True)
        states[q]=t['sha256']
    assert required and all(states[k]==v for k,v in required.items())
    for name,digest in aux.items():
        obj=a['files'][str(name.relative_to(job))]
        assert obj['sha256']==digest and name.stat().st_size==obj['bytes'], name
    return sha(p)

def cold(root, tag, step, path, digest, full=True):
    m=read(root/'manifest.json')
    formal = step%5000==0
    held=list(range(4,199,5)) if formal else [49,119,194]
    assert m['status']=='PASS' and m['tag']==tag and m['step']==step and m['plan']==PLAN
    assert m['checkpoint_path']==str(path) and m['checkpoint']==digest and m['optimizer_updates']==0
    assert m['resolution']==[960,640] and m['cameras']==CAM and m['held']==held
    assert m['views']==len(m['files'])==3*len(held)
    if step!=5000:
        assert m['formal']==formal and sha(root/'result.json')==m['evaluation']
        assert m['delete_a9_480']>0 and 0<=m['composition_mae_480']<1e-4 and math.isfinite(m['physical_psnr'])
        res=read(root/'result.json')
        assert all(res[k]==m[k] for k in ('step','checkpoint','tag','physical_psnr','optimizer_updates'))
        assert [(v['raw'],v['camera']) for v in res['views']]==[(i,c) for i in held for c in CAM]
    for i in held:
        for c in CAM:
            name=f'{i:03}_{c}.png'
            v=m['files'][name]
            assert (v['raw'],v['camera'])==(i,c)
            if full:
                assert sha((root/'pred' if step==5000 else root)/name)==v['native'],name
                if step!=5000:
                    assert sha(root/'corrected'/name)==v['corrected'],name
    for key,n in [('rays',108),('depth',13),('body',8)]:
        assert len(m[key])==(n if formal else 0)
        for name,h in m[key].items():
            assert Path(name).name==name
            if full:
                assert sha(root/key/name)==h,name
    return dict(sha=digest,views=m['views'],manifest=sha(root/'manifest.json'),elapsed_s=m['elapsed'])

def benchmark(tag, root, check):
    p=D/'benchmark'/(tag+'.json')
    b=read(p)
    z=b['evidence']
    assert b['status']=='PASS' and b['schema']==1 and b['optimizer_updates']==0
    assert b['script']==sha(D/'benchmark/benchmark.py')
    assert b['inputs'] and all(sha(k)==v for k,v in b['inputs'].items())
    assert b['order']==[tag,'OmniRe-noSMPL-40K'] and b['fitted_on_117_evaluation_views']==[False,True]
    assert z['tag']==tag and z['step']==int(tag[1:])*1000 and z['root']==str(root)
    assert z['checkpoint']==check['sha'] and z['manifest']==check['manifest']
    assert [z[k] for k in ('native_views','rays','deletions','body')]==[117,108,13,8]
    assert z['plan']==PLAN
    n=b['native']; g=b['geometry']; a=g['all']
    assert len(n['views'])==117 and n['actors']==15 and len(n['vehicle_crops'])==n['crops']==377
    assert len(g['rows'])==a['units']==48 and a['beams']==6359
    assert g['road']['visible']['n']==890 and g['road']['deleted_a3_proxy'][0]['n']==33607
    assert abs(n['whole']['all']['psnr'][0]-read(root/'manifest.json')['physical_psnr'])<1e-6
    return dict(receipt=sha(p),script=b['script'],whole={k:v[0] for k,v in n['whole']['all'].items()},
                actor_equal_lpips=n['actor_equal_lpips'][0],stereo_good=a['good'][0],registration=a['success'][0])

def state(p, step, expected, full):
    m=read(p.with_suffix('.pt.json'))
    assert m['status']=='COMPLETE_STATE_SAVED' and m['step']==step and m['sha256']==expected
    assert m['bytes']==p.stat().st_size and m['method']==('R' if step==2000 else 'SH')
    if full:
        assert sha(p)==expected,p
    return m['origin']

def initial(job, code, arm, history, full=True):
    tag=arm+'05'
    test=job/'test/job'
    base=job/tag/'job'
    gate=read(test/'passed.json')
    proof=read(base/'complete.json')
    records=code/'records'
    a,b=read(records/'test.json'),read(records/(tag+'.json'))
    assert a['record']==sha(test/'passed.json')==proof['gate']==b['gate']
    assert a['first_exit']==0 and a['restore']==gate['full_restore'] and a['steps']==gate['replay_n']
    assert b['record']==sha(base/'complete.json') and proof['status']=='TRAINING_AND_COLD_EXPORT_VERIFIED'
    assert proof['name']==tag and proof['training_updates']==b['formal_updates']==5000
    assert gate['preview']['views']==18 and gate['transition_step']==2001 and gate['replay_n']==11
    assert gate['cuda_s']>=600 and gate['loss_max_abs']<=.002
    cut=test/'test_R/complete_000600.pt'
    key=read(cut.with_suffix('.pt.json'))['sha256']
    exact(gate['full_restore'],key)
    eng={v['tag']:v for v in gate['engineering']}
    assert set(eng)=={'test_R','test_SH','replay'} and eng['test_SH']['restored']['parent']==eng['test_R']['sha256']
    assert eng['replay']['restored']==gate['full_restore']
    req={cut:key}
    aux={test/'passed.json':a['record']}
    windows={}
    for name,first,last in [('test_R',1,2000),('replay',601,611),('test_SH',2001,eng['test_SH']['last'])]:
        e=eng[name]
        assert e['first']==first and e['last']==last
        row,windows[name]=logcheck(test/name,first,last,window=600,grid=full)
        assert row['cuda_s']==e['cuda_s'] and row['updates']==e['updates']
        path=test/name/f'complete_{last:06d}.pt'
        assert str(path)==e['checkpoint']
        req[path]=e['sha256']
        aux[test/name/'steps.jsonl']=row['log']
    replay_error(windows['test_R'],windows['replay'],gate['loss_max_abs'])
    assert gate['cuda_s']==eng['test_R']['cuda_s']+eng['test_SH']['cuda_s']
    assert a['archive_manifest']==archive(job,test.parent,a['record'],req,aux)
    req={}; aux={base/'complete.json':b['record']}
    for key,part,first,last in [('first','formal_R',1,2000),('second','formal_SH',2001,5000)]:
        e=proof[key]; p=base/part/f'complete_{last:06d}.pt'
        assert (e['first'],e['last'],e['checkpoint'])==(first,last,str(p))
        v,_=logcheck(base/part,first,last,history,grid=full)
        assert v['cuda_s']==e['cuda_s'] and v['updates']==e['updates']
        req[p]=e['sha256']; aux[base/part/'steps.jsonl']=v['log']
        origin=state(p,last,e['sha256'],full)
        assert not origin['pretrained_C_parameters_used']
    assert origin['sha256']==proof['first']['sha256']==proof['second']['restored']['parent']
    assert origin['source']==str(base/'formal_R/complete_002000.pt') and origin['shared_updates']==2000
    digest=b['weights']
    assert digest==proof['second']['sha256']==proof['sha256'] and str(p)==proof['checkpoint']
    cap=job/'score'/tag
    info=cold(cap,tag,5000,p,digest,full)
    aux[cap/'manifest.json']=info['manifest']
    assert b['archive_manifest']==archive(job,base.parent,b['record'],req,aux)
    billing=[]
    for record,folder,previous in [(a,test,gate),(b,base,proof)]:
        timing=read(folder/'timing.json')
        assert record['timing']==timing and timing['totals']==previous['timing']
        assert all(r['status']==0 for r in timing['legs'])
        for k,v in timing['totals'].items():
            if v['updates']:
                billing.append(dict(stage=5,kind=k,**v))
    assert a['timing']['totals']['smoke']['training_cuda_s']==gate['cuda_s']
    assert a['timing']['totals']['replay']['training_cuda_s']==eng['replay']['cuda_s']
    assert b['timing']['totals']['formal']['training_cuda_s']==proof['formal_cuda']
    info.update(receipt=b['record'],archive=b['archive_manifest'])
    initial_gate=dict(receipt=a['record'],archive=a['archive_manifest'],cuda_s=gate['cuda_s'],
                      replayed=11,max_loss_abs=gate['loss_max_abs'],preview=18)
    return p,origin,info,initial_gate,billing

def leg(job,folder,mode,kind,first,last,parent,digest,gate,pins,origin,history=None,full=True,arm=None):
    rec=folder/'receipt.json'
    m=read(rec)
    r=folder/'run'
    formal=kind=='formal'
    assert formal==(history is not None)
    assert m['status']=='Z_TRAIN_COMPLETE' and (m['mode'],m['kind'])==(mode,kind)
    assert (m['first'],m['last'],m['updates'])==(first,last,last-first+1)
    assert m['parent']==digest and m['pins']==pins and m['gate_path']==str(gate)
    assert m['hardware']==read(gate)['hardware'] and m['controller']==sha(R/job.name/'extend/driver.py')
    if formal:
        assert m['gate']==sha(gate)
    else:
        assert sha(rec)==read(gate)[kind]
    assert all(m[k]==v for k,v in read(folder/'stage.json').items())
    assert all(m[k]==v for k,v in read(r/'verified_z.json').items())
    aux={rec:sha(rec),folder/'stage.json':sha(folder/'stage.json'),gate:sha(gate)}
    for name,key in [('request_z.json','request'),('verified_z.json','child_record'),('finished.json','proof'),
                     ('roundtrip.json','restore'),('lr.jsonl','lr')]:
        assert sha(r/name)==m[key], r/name
        aux[r/name]=m[key]
    req=read(r/'request_z.json')
    assert req['seed_sha256']==pins['seed'] and req['build']==PLAN
    assert req['parent']==str(parent) and req['parent_sha256']==digest and req['start_step']==first-1
    assert req['mode']==mode and req['kind']==kind and req['preflight']==sha(R/job.name/'extend/train_z_cpu.json')
    assert req['until']==(first+110 if kind=='smoke' else last)
    if m['mode']=='high' and kind=='formal':
        assert {'screen_static_hr','screen_dynamic_hr','screen_static_lr','surface_opacity_grad_l2'}<=set(m['active'])
    rt=read(r/'roundtrip.json')
    exact(rt['equal'],digest)
    assert rt['parent']==digest and rt['step']==first-1 and rt['restored']==rt['equal']['probe']
    assert rt['geometry']==[480,320] and (not full or rt['rgb']==[960,640])
    done=read(r/'finished.json')
    assert done['counters']==m['counters'] and done['origin']==origin and done['phase']=='formal'
    c=r/f'complete_{last:06d}.pt'
    assert str(c)==m['checkpoint']==done['checkpoint'] and m['sha256']==m['states'][str(last)]
    assert state(c,last,m['sha256'],formal and full)==origin
    cut=5100 if mode=='low' else 10100
    row,window=logcheck(r,first,last,history,window=0 if formal else cut,grid=full)
    assert all(m[k]==v for k,v in row.items()),r
    aux[r/'steps.jsonl']=m['log']
    required={r/'restore_probe_complete.pt':rt['restored']}
    required.update({r/f'complete_{int(k):06d}.pt':v for k,v in m['states'].items()})
    info=dict(sha=m['sha256'],parent=digest,receipt=sha(rec),gate=sha(gate),log=m['log'],draws=m['draws'])
    if kind!='smoke':
        out=job/'score'/f'{arm}{last//1000:02d}' if formal else folder/'eval'
        info.update(cold(out,folder.name,last,c,m['sha256'],full))
        assert info['manifest']==m['evaluation']
        aux[out/'manifest.json']=m['evaluation']
        aux[out/'result.json']=sha(out/'result.json')
    info['archive']=archive(job,folder,m['sha256'],required,aux)
    charge=dict(stage=last//1000 if formal else mode,kind=kind,updates=m['updates'],
                training_cuda_s=m['cuda_s'],wall_s=m['train_wall_s'])
    return info,window,charge

def engineering(job,gate,mode,parent,digest,pins,origin,full=True):
    g=read(gate)
    start=5000 if mode=='low' else 10000
    assert g['mode']==mode and g['pins']==pins and g['parent']==digest and g['cuda_s']>=600
    engine=hashlib.sha256(json.dumps([g['hardware'],pins],sort_keys=True).encode()).hexdigest()[:24]
    assert gate==job/'scale_z/engineering'/engine/(mode+'_passed.json')
    assert g['replayed']==11 and g['end']>=start+111 and g['max_loss_abs']<=.002
    assert gate.parent.resolve()==gate.parent and not gate.is_symlink()
    smoke=gate.parent/(mode+'_smoke')
    replay=gate.parent/(mode+'_replay')
    s,a,x=leg(job,smoke,mode,'smoke',start+1,g['end'],parent,digest,gate,pins,origin,full=full)
    cut=smoke/'run'/f'complete_{start+100:06d}.pt'
    key=read(smoke/'receipt.json')['states'][str(start+100)]
    t,b,y=leg(job,replay,mode,'replay',start+101,start+111,cut,key,gate,pins,origin,full=full)
    assert x['training_cuda_s']==g['cuda_s']
    replay_error(a,b,g['max_loss_abs'])
    return dict(mode=mode,gate=sha(gate),hardware=g['hardware'],cuda_s=g['cuda_s'],replayed=11,
                max_loss_abs=g['max_loss_abs'],smoke=s,replay=t),[x,y]

def bindings(arm):
    name,method,frozen,cpu,driver=ARMS[arm]
    job=W/name
    code=R/name
    ensure_space(job)
    assert sha(job/'ready.json')==sha(code/'frozen.json')==frozen
    assert sha(code/'extend/train_z_cpu.json')==cpu and sha(code/'extend/driver.py')==driver
    cfg=read(code/'extend/train_z_cpu.json')
    assert cfg['status']=='CPU_PASS' and cfg['arm']==method and cfg['first_960']==500
    assert cfg['sources']['child']==sha(code/'extend/child.py')
    assert cfg['seed']==str(job/(arm+'05')/'job/formal_SH/complete_005000.pt')
    for src,h in read(job/'ready.json')['pins']['extra'].items():
        assert sha(src)==h,src
    for src,h in cfg['sources'].get('growth',{}).items():
        assert sha(code/src)==h,src
    return job,code,method

def close(arm):
    job,code,method=bindings(arm)
    root=job/'scale_z'
    t5,t10=arm+'05',arm+'10'
    early=code/'records'/(t10+'.json')
    for step in STEPS:
        tag=arm+str(step//1000)
        for q in (root/str(step)/'receipt.json',root/str(step)/'archive.json',D/'benchmark'/(tag+'.json')):
            if not q.is_file():
                raise FileNotFoundError(q)
    prev=read(early)
    assert prev['arm']==method and prev['matched_draws']==prev['B2_matched_draws']==10000
    assert prev['source']==sha(code/'finish.py')
    for tag in ('test',t5):
        a=read(code/'records'/(tag+'.json'))
        assert a['arm']==method and a['evaluator']==sha(code/'receipt.py')
    hist=History()
    parent,origin,initial_info,first_gate,billing=initial(job,code,arm,hist)
    seed=initial_info['sha']
    base=parent.parent.parent
    points={t5:initial_info}
    gates={}
    digest=seed
    pins=read(root/'10000/receipt.json')['pins']
    assert pins['seed']==seed and pins['world']==PLAN and pins['seed_receipt']==initial_info['receipt']
    assert pins['initialization_receipt']==sha(base/'formal_R/init_applied.json')
    assert pins['export']==initial_info['manifest']
    for p,h in pins['files'].items():
        assert Path(p).is_relative_to(R) and sha(p)==h,p
    assert pins['files'][str(code/'extend/driver.py')]==ARMS[arm][4]
    for step in STEPS:
        ensure_space(job)
        tag=arm+str(step//1000)
        folder=root/str(step)
        m=read(folder/'receipt.json')
        mode='low' if step==10000 else 'high'
        gate=Path(m['gate_path'])
        if gate not in gates:
            source=base/'formal_SH/complete_005000.pt' if mode=='low' else root/'10000/run/complete_010000.pt'
            g,charged=engineering(job,gate,mode,source,points[t5 if mode=='low' else t10]['sha'],pins,origin)
            gates[gate]=g
            billing.extend(charged)
        assert gates[gate]['mode']==mode
        info,_,charge=leg(job,folder,mode,'formal',step-4999,step,parent,digest,gate,pins,origin,hist,arm=arm)
        billing.append(charge)
        parent=folder/'run'/f'complete_{step:06d}.pt'
        digest=info['sha']
        if step==10000:
            assert prev['extensions']['gate']==info['gate'] and prev['hardware']==m['hardware']
            for k,v in [(t5,initial_info),(t10,info)]:
                assert all(prev['checkpoints'][k][key]==v[key] for key in ('sha','views','manifest'))
        if step==15000:
            count=m['counters']['densification_events']
        if step>=15000:
            assert m['topology_after_15k']==hist.topology and m['counters']['densification_events']==count
        info['benchmark']=benchmark(tag,job/'score'/tag,info)
        points[tag]=info
        print('verified',tag,digest,file=sys.stderr,flush=True)
    hist.verify()
    # Include repeated engineering on later boots once per gate, including unused sealed gates.
    for gate in sorted((root/'engineering').glob('*/*_passed.json')):
        if gate in gates:
            continue
        mode=gate.name.split('_')[0]
        assert mode in ('low','high')
        source=base/'formal_SH/complete_005000.pt' if mode=='low' else root/'10000/run/complete_010000.pt'
        gates[gate],charged=engineering(job,gate,mode,source,points[t5 if mode=='low' else t10]['sha'],pins,origin)
        billing.extend(charged)
    for p in (root/'engineering').glob('*/*/run/steps.jsonl'):
        assert p.parents[2]/(p.parents[1].name.split('_')[0]+'_passed.json') in gates, ('unbilled',p)
    def total(kinds):
        legs=[v for v in billing if v['kind'] in kinds]
        return {k:sum(x[k] for x in legs) for k in ('updates','training_cuda_s','wall_s')}
    formal=total(('formal',))
    assert formal['updates']==hist.last
    assert total(('replay',))['updates']==11*(1+len(gates))
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    return dict(schema=1,status='PASS',tag=arm+'25',arm=method,script=sha(__file__),source10=sha(early),
                frozen=ARMS[arm][2],driver=ARMS[arm][4],preflight=ARMS[arm][3],checkpoint=digest,
                matched_draws=hist.last,draw_fields=KEYS,reference='Z25',draw_sha256=REFERENCE,
                camera_sha256=CAMERAS,topology_after_15k=hist.topology,densification_events=count,
                checkpoints=points,initial_gate=first_gate,gates=list(gates.values()),billing=billing,
                formal=formal,engineering=total(('replay','smoke')),screen_wall_s=prev['probe_wall_s'],
                timing_scope='Training CUDA events and training child wall times. Evaluation and archive excluded.',
                hash_scope='Formal states and exported arrays rehashed. Archived engineering states checked against cloud receipts, targets, sizes and metadata.')

def save(arm,result):
    ensure_space(W/ARMS[arm][0])
    p=D/'records'/(arm+'25.json')
    assert p.parent.resolve()==p.parent and not p.is_symlink()
    data=(json.dumps(result,allow_nan=False,indent=1,sort_keys=True)+'\n').encode()
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.close25-') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name,p)
    assert p.read_bytes()==data, ('Existing receipt differs',p)
    return sha(p)

def self_test():
    for a in ARMS:
        bindings(a)
    j=W/'s1_vehicle_staged_20261229'
    hist=History()
    c,origin,a,g,b=initial(j,R/j.name,'P',hist,False)
    top=j/'scale_z/10000'
    m=read(top/'receipt.json')
    gate=Path(m['gate_path'])
    e,charges=engineering(j,gate,'low',c,a['sha'],m['pins'],origin,False)
    p,_,_=leg(j,top,'low','formal',5001,10000,c,a['sha'],gate,m['pins'],origin,hist,False,'P')
    assert hist.last==10000 and p['sha']=='6dc0db5d996c38e6df481b3b6ef11e72163ea91f064c2fd0bdcad89e91ba95ec'
    # Complete an independent P10 / Z25 sample splice, including actual high-stage logs.
    previous=read(Z/'scale_z/10000/receipt.json')
    for step in STEPS[1:]:
        folder=Z/'scale_z'/str(step)
        row,_=logcheck(folder/'run',step-4999,step,hist,grid=False)
        v=read(folder/'receipt.json')
        assert v['parent']==previous['sha256'] and all(v[k]==x for k,x in row.items())
        z=cold(folder/'eval',str(step),step,v['checkpoint'],v['sha256'],False)
        assert z['manifest']==v['evaluation']
        previous=v
    hist.verify()
    benchmark('Z25',folder/'eval',z)
    root=Z/'scale_z'
    sm=read(root/'high_smoke/receipt.json')
    replay=read(root/'high_replay/receipt.json')
    assert sm['cuda_s']>=600 and sm['states']['10100']==replay['parent']
    _,a=logcheck(root/'high_smoke/run',10001,sm['last'],window=10100,grid=False)
    _,b=logcheck(root/'high_replay/run',10101,10111,window=10100,grid=False)
    err=replay_error(a,b,read(root/'high_passed.json')['max_loss_abs'])
    def reject(fn):
        try:
            fn()
        except AssertionError:
            return
        raise RuntimeError('Negative test unexpectedly passed')
    reject(lambda: hist.add({'step':25002},[]))
    reject(lambda: replay_error(a,b[:-1],err))
    reject(lambda: replay_error(a,list(reversed(b)),err))
    reject(lambda: replay_error(a,b,err+.01))
    reject(lambda: state(c,5000,'0'*64,False))
    reject(lambda: cold(folder/'eval','25000',25000,v['checkpoint'],'0'*64,False))
    print(json.dumps(dict(status='SELF_TEST_PASS',fixtures=['P05','P10','Z15','Z20','Z25'],
                          matched_draws=hist.last,initial_error=g['max_loss_abs'],low_error=e['max_loss_abs'],
                          high_error=err,negative_tests=6,weight_reads=0,writes=0)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=ARMS,nargs='?')
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    opt=parser.parse_args()
    if opt.self_test:
        if opt.arm or opt.write:
            parser.error('Use --self-test by itself')
        return self_test()
    if not opt.arm:
        parser.error('Specify U or V')
    r=close(opt.arm)
    print(json.dumps(dict(status=r['status'],tag=r['tag'],checkpoint=r['checkpoint'],formal=r['formal'],
                          engineering=r['engineering'],receipt=save(opt.arm,r) if opt.write else None)))

if __name__=='__main__':
    main()
