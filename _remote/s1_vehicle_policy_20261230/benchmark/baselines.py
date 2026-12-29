"""Native 10K baseline extension. Existing scorers are read without editing them.

Use nice -n 19 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB baselines.py
followed by one of:
  check L10
  score L10 --write
  pair Q10 L10 --write
  pair U10 K10 --write
  pair V10 P10 --write

The first arm is the trial in paired output. Positive improvement favors it.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, shutil, sys, tempfile

if not __debug__:
    raise RuntimeError('Python assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BENCH='2e0e7d9aaadfa8c95ca390d72df0b2cd58d57a2037dd3d5656968af1d6a7a00a'
PAIR='bdc12ef5caab4695681b60034f2c733ff4daa5a74528d3199b51d66fbcebb957'
REF=HERE.parents[1]/'s1_vehicle_timing_20261229/staged/compare_10_3.json'
REFHASH='d6a17efe6687b1d4fbdf7879b8bcc812a97338c644c6d010a7dfea0ca076e5b7'
DRAWS='bd4b098c3fbae110e3e7cd71249fb7dd1a8660f7dffecaf61134747d14c952f1'
JOBS={'L10':'s1_vehicle_lr_20261228','K10':'s1_vehicle_knn_20261229','P10':'s1_vehicle_staged_20261229'}
EXPORTS={'L10':'22cd8d6f7244fd9a626e53669a40bd6b94acb561396abc02030e290575991e3a',
         'K10':'93ba6395e9918143331fe2ffe5d92671e047642e946206655fd1cb2cbc974039',
         'P10':'570cf5e721e6a9a2b1d71d1260507c1caa43b99b8fe0be5b74a94cae00807568'}
QHASH='6cc862e328b58f5afb66ff6acbf43119cc568c94eec055f831f0079527ec843d'
def module(name,digest):
    path=HERE/(name+'.py')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
b=module('benchmark',BENCH)
assert b.sha(REF)==REFHASH and b.sha(HERE/'Q10.json')==QHASH
ref=b.read(REF)
omni=b.read(HERE/'Q10.json')
assert ref['tags']==list(JOBS) and ref['step']==10000 and omni['status']=='PASS'
assert all(b.sha(k)==v for k,v in b.PINS.items())

def proof(root):
    """Add only the three historical job roots. Keep the original scoring workers."""
    tag=root.name
    assert root.resolve()==root==b.W/JOBS[tag]/'score'/tag
    idx=ref['tags'].index(tag)
    mpath=root/'manifest.json'
    assert b.sha(mpath)==EXPORTS[tag]
    sys.path.insert(0,str(b.H/'scale_z/views'))
    import bindings as z
    assert Path(z.__file__).resolve()==b.H/'scale_z/views/bindings.py'
    m=z.verify(root,'10000',full=False)
    assert m['step']==10000 and m['formal'] and m['cameras']==list(z.CAM)
    assert m['checkpoint']==ref['checkpoints'][idx]
    assert set(m['files'])=={f'{i:03}_{c}.png' for i,c in z.stages(10000)}
    q=b.read(b.Q10/'manifest.json')
    assert b.sha(b.Q10/'manifest.json')==omni['evidence']['manifest']
    for name in ('files','rays','depth','body'):
        assert set(m[name])==set(q[name])
        for f,h in m[name].items():
            if name!='files':
                assert b.sha(root/name/f)==h
    for name in ('views_sha','offsets','ray_index','plan','runtime','cameras','resolution','held'):
        assert m[name]==q[name]
    folder=root.parents[1]/'scale_z/10000'
    ck=folder/'run/complete_010000.pt'
    info=b.read(ck.with_suffix('.pt.json'))
    s=b.read(folder/'stage.json')
    assert info['status']=='COMPLETE_STATE_SAVED' and info['step']==10000
    assert s['checkpoint']==m['checkpoint_path']==str(ck) and ck.resolve()==ck
    assert s['kind']=='formal' and s['status']=='Z_TRAIN_COMPLETE'
    assert (s['first'],s['last'],s['updates'])==(5001,10000,5000)
    assert s['counters']['optimizer_updates']==10000 and not s['counters']['smoke']
    assert s['draws']==DRAWS and info['bytes']==ck.stat().st_size
    assert s['sha256']==info['sha256']==m['checkpoint']==b.sha(ck)
    assert b.sha(mpath)==EXPORTS[tag]
    return dict(tag=tag,step=10000,root=str(root),manifest=EXPORTS[tag],checkpoint=m['checkpoint'],
                bytes=info['bytes'],views_sha=m['views_sha'],offsets=m['offsets'],plan=m['plan'],
                ray_index=m['ray_index'],omni_checkpoint=omni['evidence']['omni_checkpoint'],
                native_views=117,rays=len(m['rays']),deletions=len(m['depth']),body=len(m['body']),
                draws=s['draws'],stage=b.sha(folder/'stage.json'),adapter=b.sha(Path(__file__)),
                historical_reference=REFHASH,arm=ref['arms'][idx])

def check_record(tag):
    assert tag in JOBS
    r=b.read(HERE/(tag+'.json'))
    ix=ref['tags'].index(tag)
    assert r['schema']==1 and r['status']=='PASS' and r['script']==BENCH
    assert r['order']==[tag,'OmniRe-noSMPL-40K'] and r['fitted_on_117_evaluation_views']==[False,True]
    assert r['inputs']==omni['inputs'] and r['protocol']==omni['protocol']
    e=r['evidence']
    assert e['tag']==tag and e['step']==10000 and e['manifest']==EXPORTS[tag]
    assert e['checkpoint']==ref['checkpoints'][ix] and e['historical_reference']==REFHASH
    n,g=r['native'],r['geometry']
    check={k:v[0] for k,v in n['whole']['all'].items()}
    check.update(lpips_actor=n['actor_equal_lpips'][0],lpips_observation=n['observation_equal_lpips'][0])
    check.update({k:g['all'][k][0] for k in ('covered','good','solo_good','le2','success')})
    check.update(road=g['road']['visible']['good'][0],a3_079=g['groups']['a3_raw079']['good'][0])
    check.update({'deleted_'+k:g['road']['deleted_a3_proxy'][0][k] for k in ('covered','good')})
    for key,val in check.items():
        tol=2e-5 if 'lpips' in key else 1e-9
        assert abs(ref['metrics'][key][ix]-val)<tol,(key,val,ref['metrics'][key][ix])
    for actor,item in n['by_actor'].items():
        assert abs(ref['lpips_by_actor'][actor][ix]-item['crop_lpips'][0])<2e-5
    return r

def pair(first,second,write):
    p=module('paired',PAIR)
    original=p.load
    def read_arm(tag):
        r=check_record(tag) if tag in JOBS else original(tag)
        assert r['evidence']['step']==10000
        stage=Path(r['evidence']['root']).parents[1]/'scale_z/10000/stage.json'
        s=b.read(stage)
        assert s['sha256']==r['evidence']['checkpoint'] and s['kind']=='formal'
        return r
    p.load=read_arm
    result=p.compare(first,second)
    result['scripts']['baselines.py']=b.sha(Path(__file__))
    result['historical_reference']=REFHASH
    result['sampling_5001_to_10000']={}
    for tag in [first,second]:
        rec=read_arm(tag)
        stage=Path(rec['evidence']['root']).parents[1]/'scale_z/10000/stage.json'
        result['sampling_5001_to_10000'][tag]=b.read(stage)['draws']
    result['same_sampling_5001_to_10000']=len(set(result['sampling_5001_to_10000'].values()))==1
    data=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if write:
        dst=HERE/(first+'_vs_'+second+'.json')
        if dst.exists():
            assert dst.read_bytes()==data
        else:
            with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as tmp:
                tmp.write(data)
            try:
                os.link(tmp.name,dst)
            finally:
                os.unlink(tmp.name)
    print(data.decode().strip())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','score','pair'))
    parser.add_argument('first',choices=[*JOBS,'Q10','U10','V10'])
    parser.add_argument('second',nargs='?',choices=[*JOBS,'Q10','U10','V10'])
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    assert os.nice(0)==19 and len(os.sched_getaffinity(0))==1 and not os.environ['CUDA_VISIBLE_DEVICES']
    assert shutil.disk_usage(HERE).free>10_000_000_000
    if args.action=='pair':
        assert args.second and args.first!=args.second
        pair(args.first,args.second,args.write)
    else:
        assert args.first in JOBS and args.second is None
        root=b.W/JOBS[args.first]/'score'/args.first
        if args.action=='check':
            assert not args.write
            print(json.dumps(proof(root)))
        else:
            b.evidence=proof
            b.run(root,args.write)
            if args.write:
                check_record(args.first)
                print('Validated against historical 10K reference',args.first,flush=True)
if __name__=='__main__':
    main()

