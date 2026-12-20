"""Read-only by default. Check four model inputs and artifacts before each individual GPU pilot."""
import os,sys,json,hashlib,subprocess as sp,argparse,math
from pathlib import Path
D=Path(__file__).resolve().parent
J=D.parent
U=J/'uniad'
F=D/'preflight.json'
def read(p):return json.loads(p.read_bytes())
def need(v,s):
    if not v:raise ValueError(s)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def dump(p,x):
    t=p.with_suffix('.new')
    t.write_text(json.dumps(x,allow_nan=False,indent=1)+'\n')
    t.replace(p)
MODELS={
'uniad':(U/'u101.pth','0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990'),
'sparsedrive':(D/'sparsedrive/stage2.pth','a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'),
'vad':(D/'vad/VAD/ckpts/VAD_base.pth','4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4'),
'stp3':(D/'stp3/STP3_plan.ckpt','62de2739211dd0d591d125440db7969488b2304ae58531594f60fa47f7e424bd')}
def messages(idx,arm):
    fs=idx['frames']
    for r in fs[:16 if arm=='nine' else 20]:
        views={k:{'path':str(J/item['path']),'K':r['rig'][k]['K'],'T_map_camera':r['rig'][k]['T_map_camera']}
               for k,item in r['variants'][arm]['views'].items()}
        yield dict(op='step',raw=r['raw'],views=views,T_map_ego=r['T_map_ego'],speed=r['speed'],
            yaw_rate=r['yaw_rate'],timestamp=(r['timestamp_us']-fs[0]['timestamp_us'])*1e-6)
def check():
    need(__debug__,'do not use -O')
    from inputs import collect
    idx=read(D/'inputs.json')
    need(json.loads(json.dumps(collect()))==idx,'calibration, input path or observation changed')
    root=J/idx['case']
    for arm in ['actual','nine','native','clean']:
        for q in messages(idx,arm):
            need(set(q)=={'op','raw','views','T_map_ego','speed','yaw_rate','timestamp'},'unexpected model field')
            need(abs(q['timestamp']-q['raw']/10)<.02,'timestamp')
    weights={}
    for m,(p,w) in MODELS.items():
        need(sha(p)==w,'weight mismatch '+m)
        weights[m]={'path':str(p.relative_to(J)),'size':p.stat().st_size,'sha256':w}
    code={}
    for base,files in [(D,'preflight.py benchmark.py inputs.py inputs.json rear_attention.py rear_attention_test.json review_data.py'),(U,'rear.json pose.py pose101.py serve.py'),
            (D/'vad','views.py run.sh bridge.py input_check.json cpu_check.json cpu_stream.py'),
            (D/'sparsedrive','adapter.py run.sh model.py parser_vendor.py native_import.json'),
            (D/'stp3','views.py run.sh net.py run.py score.py')]:
        for name in files.split():
            p=base/name
            if p.suffix=='.sh':sp.run(['bash','-n',str(p)],check=True)
            if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
            code[str(p.relative_to(J))]=sha(p)
    rear=read(D/'rear_attention_test.json')
    need(rear['code']==sha(D/'rear_attention.py') and rear['upstream']==sha(U/'repo/projects/mmdet3d_plugin/uniad/modules/spatial_cross_attention.py'),'attention test outdated')
    ext=read(D/'sparsedrive/native_import.json')
    libs=list((D/'sparsedrive/src/projects/mmdet3d_plugin/ops').rglob('*.so'))
    need(ext['native_states']==1324 and any(sha(p)==ext['ext_sha256'] for p in libs),'DAF extension')
    need(read(root/'driver.json')['weight']==weights['uniad']['sha256'],'UniAD version')
    need(read(D/'vad/cpu_check.json')['model']['keys_exact']==1062,'VAD strict load')
    need(read(D/'stp3/cpu_stream_actual_3_probe.json')['model_state_entries']==1117,'ST-P3 strict load')
    need(sha(D/'inputs.json')==read(D/'sparsedrive/cpu_actual.json')['inputs_sha256'],'SparseDrive input')
    need(read(D/'assoc.json')['code']==sha(D/'assoc.py'),'2D tracker code')
    return dict(protocol=1,ticks=20,paired_ticks=16,verified_arms=4,source=idx['rollout'],weights=weights,code=code,
        association=sha(D/'assoc.json'),gpu_tested_here=False,feedback=False)
def uniad(arm):
    # Preserve archived outputs. One new interpreter and history per arm.
    idx=read(D/'inputs.json')
    init=read(J/idx['case']/'driver.json')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(U/'mmdetection3d-1.0.0rc6')+':'+str(U/'repo'))
    batch=[dict(op='reset',token=init['token']),*messages(idx,arm)]
    p=sp.run([str(U/'venv/bin/python'),'-Bu',str(U/'pose101.py')],cwd=U/'repo',env=env,
        input=''.join(json.dumps(v)+'\n' for v in batch+[dict(op='stop')]),text=True,stdout=sp.PIPE,check=True)
    a=[json.loads(line) for line in p.stdout.splitlines()]
    need(len(a)==len(batch) and all(x.get('ok') for x in a) and a[0]==init,'UniAD replay failed')
    from benchmark import validate
    validate(a[1:],arm,idx)
    dump(D/('uniad_gpu_'+arm+'.json'),dict(arm=arm,complete=True,steps=a[1:],inputs_sha256=sha(D/'inputs.json'),weights_sha256=init['weight']))
def pilot(args):
    need(Path('/dev/nvidia0').is_char_device(),'no GPU device; no power actions')
    need(read(F)==check(),'pinned trial changed')
    free=int(sp.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits']))
    need(free>=6144,'insufficient free memory for pilot')
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    arm=args.arm
    if args.rear:
        need(args.gpu=='uniad' and arm=='actual','rear diagnostic only supports the original UniAD trajectory')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(U/'mmdetection3d-1.0.0rc6')+':'+str(U/'repo'))
        for treatment in ('control','no_rear'):
            sp.run([str(U/'venv/bin/python'),'-Bu',str(D/'rear_attention.py'),'--gpu',treatment],env=env,cwd=U/'repo',check=True)
        return
    if args.gpu=='uniad':uniad(arm)
    elif args.gpu=='stp3':
        phase='pair' if arm=='nine' else args.phase
        p=D/'stp3'
        sp.run(['bash','run.sh','cuda','--batch','original','--arm',arm,'--phase',phase,'--cams',str(args.cams)],cwd=p,check=True)
        sp.run([sys.executable,'score.py',f'cuda_original_{arm}_{args.cams}_{phase}.json'],cwd=p,check=True)
    else:sp.run(['bash','run.sh','gpu',arm],cwd=D/args.gpu,check=True)
    if args.gpu!='stp3':
        from benchmark import run
        r=run('gpu')
        need(arm in r['new'][args.gpu],'no completed output')
        dump(D/'scores_gpu.json',r)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--freeze',action='store_true')
    g.add_argument('--gpu',choices=list(MODELS))
    p.add_argument('--arm',choices=['actual','nine','native','clean'],default='actual')
    p.add_argument('--phase',choices=['probe','sequence'],default='probe')
    p.add_argument('--cams',type=int,choices=[3,6],default=3)
    p.add_argument('--rear',action='store_true',help='additional matched UniAD diagnostic with rear attention disabled')
    a=p.parse_args()
    need(not a.rear or a.gpu=='uniad','rear contrast must be explicit')
    if a.gpu:pilot(a)
    else:
        os.environ['CUDA_VISIBLE_DEVICES']=''
        result=check()
        if a.freeze:dump(F,result)
        need(result==read(F),'configuration drift')
        print('PASS',len(result['weights']),'checkpoints,',len(result['code']),'source/metadata hashes, no GPU requested')
