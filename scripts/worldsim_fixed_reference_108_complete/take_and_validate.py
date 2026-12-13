"""等待GPU与远端CPU完成，取回原始证据、在Windows复算指标并生成交付页。"""
import ast,shutil,sys,traceback,zipfile
from common import *
from collect import collect
from report import build
from build_videos import build as videos
from content_cache import reconstruct

WORK=WS/'_remote/S1_fixed_reference_108_complete_20261205'
PY='C:/Program Files/Python311/python.exe'

def status(phase,**kw):write(LOCAL/'local_execution.json',dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),power_policy='OFF_AFTER_VERIFIED_DELIVERY',**kw))

def compare(a,b,path='root',stats=None):
    if stats is None:stats=dict(numeric_values=0,max_absolute_difference=0,max_difference_key=None)
    if isinstance(a,dict):
        assert set(a)==set(b),(path,'keys')
        for k in a:
            if k!='export_scope':compare(a[k],b[k],path+'.'+k,stats)
    elif isinstance(a,list):
        assert len(a)==len(b),(path,'length')
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f'[{i}]',stats)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        assert isinstance(b,(int,float)),path
        delta=abs(a-b);stats['numeric_values']+=1
        if delta>stats['max_absolute_difference']:stats.update(max_absolute_difference=delta,max_difference_key=path)
        assert delta<=1e-5+1e-6*abs(a),(path,a,b,delta)
    else:assert a==b,(path,a,b)
    return stats

def replay_metrics(root):
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'code'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    out=LOCAL/'verification';out.mkdir(exist_ok=True);results={}
    full=out/'metrics'
    if not (full/'summary.json').exists():subprocess.run([PY,'-X','utf8','-m','motion_proj.worldsim_v9.reference_evaluation','--run',str(root/'run'),'--exports',str(root/'run/exports'),'--source-s1',str(root/'query'),'--output',str(full),'--groups','C','N'],cwd=WS,env=env,check=True)
    for name in ['summary.json','road_pairs.json','actor_pairs.json','single_frames.json']:results['metrics/'+name]=compare(read(root/'metrics'/name),read(full/name))
    texture=out/'texture_metrics'
    if not (texture/'summary.json').exists():
        code="from motion_proj.worldsim_v9.reference_texture import diagnose;diagnose(*__import__('sys').argv[1:],groups=('C','N'))"
        subprocess.run([PY,'-X','utf8','-c',code,str(root/'run'),str(root/'run/exports'),str(root/'query'),str(texture)],cwd=WS,env=env,check=True)
    for name in ['summary.json','pairs.json','single_frames.json']:results['texture_metrics/'+name]=compare(read(root/'texture_metrics'/name),read(texture/name))
    write(LOCAL/'analysis/local_metric_parity.json',dict(passed=True,Linux_Windows=results,new_model_calls=0))
    return results

def main():
    while True:
        state=json.loads(ssh(f"from pathlib import Path\nimport json\nr=Path({REMOTE!r});print(json.dumps(dict(status=json.loads((r/'status.json').read_text()),evidence=json.loads((r/'evidence_state.json').read_text()))))"))
        assert not state['status']['phase'].startswith(('FAILED','STOPPED')),state
        assert state['evidence']['phase']!='FAILED',state
        if state['evidence']['phase']=='EVIDENCE_READY':break
        status('WAITING_GPU_AND_REMOTE_CPU',remote=state);time.sleep(30)
    # 独立增量观察器自然结束后，再做最终取回，避免并发改写页面。
    for _ in range(12):
        observer=read(LOCAL/'observer_state.json');assert observer['phase']!='FAILED',observer
        if observer['phase']=='GENERATION_COLLECTED':break
        time.sleep(20)
    else:raise RuntimeError('增量观察器未自然收口，请核对现场')
    collect()
    receipt=json.loads(ssh(f"from pathlib import Path\nprint(Path({REMOTE!r},'evidence/receipt.json').read_text())"))
    raw=WORK/'raw';raw.mkdir(parents=True,exist_ok=True);target=raw/'fixed108_evidence.zip'
    status('TAKING_FULL_REPLAY_ARCHIVE',expected_bytes=receipt['bytes'])
    while True:
        prefetch=read(LOCAL/'prefetch_state.json');assert prefetch['phase']!='FAILED',prefetch
        if prefetch['phase']=='DONE':break
        time.sleep(20)
    rows=json.loads(ssh(f"from pathlib import Path\nprint(Path({REMOTE!r},'evidence/file_manifest.json').read_text())"))
    if not target.exists():reconstruct(rows,receipt,target)
    assert target.stat().st_size==receipt['bytes'] and sha(target)==receipt['sha256']
    unpacked=raw/('verified_'+receipt['sha256'][:12]);unpacked.mkdir(exist_ok=True)
    with zipfile.ZipFile(target) as z:
        manifest=json.loads(z.read('file_manifest.json'));assert len(manifest)==receipt['files']
        assert set(z.namelist())=={'file_manifest.json',*(x['path'] for x in manifest)}
        for row in manifest:
            dst=unpacked/row['path'];assert dst.resolve().is_relative_to(unpacked.resolve())
            data=z.read(row['path']);assert len(data)==row['bytes'] and __import__('hashlib').sha256(data).hexdigest()==row['sha256']
            dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():assert sha(dst)==row['sha256']
            else:dst.write_bytes(data)
    write(raw/'receipt.json',dict(**receipt,local_archive=str(target),verified_files=len(manifest),archive_and_file_SHA_passed=True))
    root=unpacked/'replay';parity=[]
    calls=[]
    for j in read(root/'run/manifest.json')['jobs']:
        if j['bypass']:continue
        rec=read((root/'run'/j['output']).with_suffix('.json'))
        assert rec['condition_vae'] and all(x['shape'][1]==4 for x in rec['condition_vae']),(j['raw'],j['layer'])
        calls.append(dict(raw=j['raw'],layer=j['layer'],vae_shapes=[x['shape'] for x in rec['condition_vae']]))
    assert len(calls)==213
    write(LOCAL/'analysis/condition_VAE_validation.json',dict(passed=True,calls=len(calls),all_condition_VAE_four_channels=True,rows=calls))
    for p in (root/'code/motion_proj/worldsim_v9').glob('*.py'):
        local=WS/'tmp/github_v9_20261203/motion_proj/worldsim_v9'/p.name
        assert ast.dump(ast.parse(p.read_text(encoding='utf-8')),include_attributes=False)==ast.dump(ast.parse(local.read_text(encoding='utf-8')),include_attributes=False),p.name
        parity.append(p.name)
    write(LOCAL/'analysis/source_AST_parity.json',dict(passed=True,files=parity,line_endings_may_differ=True))
    for name in ['integrity.json','route_boundary_audit.json','source_validation.json','source_snapshot.json','smoke_acceptance.json','formal_entry_replay.json','inference_ledger.json']:
        shutil.copy2(root/name,LOCAL/name)
    for name in ['metrics','texture_metrics']:
        for p in (root/name).glob('*.json'):shutil.copy2(p,LOCAL/name/p.name)
    status('WINDOWS_METRIC_REPLAY');replay_metrics(root)
    write(LOCAL/'analysis/raw_archive_receipt.json',read(raw/'receipt.json'))
    assert len(read(LOCAL/'collection.json')['frame_ids'])==108
    pool=read(POOL/'asset_index.json');assert pool['frames']==131 and set(TARGET).issubset(pool['frame_ids'])
    for rawid in pool['frame_ids']:
        for field,expected in pool['sources'][str(rawid)]['files'].items():assert sha(POOL/f'frames/{rawid:03d}/{field}.png')==expected,(rawid,field)
    write(LOCAL/'analysis/baseline_pool_validation.json',dict(passed=True,target_frames=108,pool_frames=131,extra23_preserved=True,all_indexed_png_SHA_passed=True))
    videos();build();subprocess.run(['node',str(LOCAL/'ops/validate_pages.js')],cwd=WS,check=True)
    status('READY_FOR_VISUAL_AND_PUBLICATION_REVIEW',raw_archive=str(target),unpacked=str(unpacked),verified_files=len(manifest))

if __name__=='__main__':
    try:main()
    except Exception as e:
        status('FAILED',error=repr(e),traceback=traceback.format_exc());raise
