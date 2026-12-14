"""完整108帧完成后，重放原生合成、核对逐调用条件并归档；CPU工作器，无电源动作。"""
import hashlib,json,os,sys,time,traceback,zipfile,shutil
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from motion_proj.worldsim_v9.reference_probe import read,write,conditions,image_info,prediction
from motion_proj.worldsim_v9.native_reference_composition import compose

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def diff(a,b):
    with Image.open(a) as x,Image.open(b) as y:
        assert x.mode==y.mode and x.size==y.size,(a,b)
        return int(np.abs(np.asarray(x).astype(int)-np.asarray(y).astype(int)).max())

def anchor_inputs(run,manifest):
    # 评价A组119使用原生alpha；认可整帧旁路另设重放输入，保持评分掩码不变。
    original=Path(manifest['reused_frames'][0]['source'])/'run/groups/A/04_composite/119'
    overlay=ROOT/'anchor_replay_inputs'
    if not overlay.exists():
        overlay.mkdir()
        shutil.copytree(run/'assets/119',overlay/'assets/119',copy_function=os.link)
        for layer in ['static','a20']:
            source=run/prediction('C',layer,119);target=overlay/prediction('C',layer,119);target.parent.mkdir(parents=True,exist_ok=True)
            os.link(source,target);os.link(source.with_suffix('.json'),target.with_suffix('.json'))
        target=overlay/'groups/A/04_composite/119';target.mkdir(parents=True)
        for field in ['static','a20','joint','delete_a9']:os.link(original/(field+'.png'),target/(field+'.png'))
        m={**manifest,'frame_ids':[119],'windows':{'removal':[119]},'jobs':[j for j in manifest['jobs'] if j['raw']==119]};write(overlay/'manifest.json',m)
    checks=[]
    for field in ['static','a20','joint','delete_a9']:
        assert diff(original/(field+'.png'),run/f'exports/C/119/{field}.png')==0
        checks.append(dict(field=field,source_sha256=sha(original/(field+'.png')),max_pixel_error=0))
    write(ROOT/'anchor_source_receipt.json',dict(original=str(original),overlay=str(overlay),evaluation_A119_mask_unchanged=True,rows=checks,new_model_calls=0))
    return overlay

def query_assets():
    target=ROOT/'query/cache';target.mkdir(parents=True,exist_ok=True);rows=[]
    for raw in read(ROOT/'run/manifest.json')['frame_ids']:
        src=ROOT.parent/f'shadow_takeover_20261201/cache/camera_{raw:03d}.npz';dst=target/src.name
        if not dst.exists():
            with np.load(src,allow_pickle=False) as z:np.savez_compressed(dst,gt=z['gt'])
        rows.append(dict(raw=raw,source_sha256=sha(src),query_only_sha256=sha(dst)))
    write(ROOT/'query/source_receipt.json',dict(role='QUERY only; original float32 gt, no RGB quantization',frames=len(rows),rows=rows))

def audit():
    run=ROOT/'run';m=read(run/'manifest.json');rows=[]
    for j in m['jobs']:
        if j['bypass']:continue
        rec=read((run/j['output']).with_suffix('.json'));expected=conditions(run,m,j)
        expected['actual_image_metadata']=[image_info(run/x['path']) for x in expected['ordered_images']]
        assert rec['status']=='prediction_complete' and rec['num_steps']==40
        assert rec['effective_call']==expected,(j['raw'],j['layer'],'final model conditions')
        assert len(expected['ordered_images'])==2 and expected['seed']==42
        with Image.open(run/j['output']) as im:im.load()
        rows.append(dict(raw=j['raw'],layer=j['layer'],output_sha256=sha(run/j['output']),
            ordered_input_sha256=[sha(run/x['path']) for x in expected['ordered_images']],generated_here=rec.get('generated_here',True)))
    assert len(rows)==213 and sum(x['generated_here'] for x in rows)==117
    reuse=read(ROOT/'reuse_audit.json')['calls'];bykey={(x['raw'],x['layer']):x for x in rows}
    for x in reuse:assert bykey[x['raw'],x['layer']]['output_sha256']==x['output_sha256']
    replay=ROOT/'composition_cpu_replay';checks=[];fallback=[];anchor=anchor_inputs(run,m)
    for raw in m['frame_ids']:
        destination=ROOT/'anchor_cpu_replay_v3' if raw==119 else replay
        folder=destination/f'{raw:03d}'
        if not (folder/'provenance.json').exists():compose(anchor if raw==119 else run,Path(m['native_source']),'C',raw,destination)
        for field in ['static','a20','joint','delete_a9']:
            error=diff(folder/(field+'.png'),run/f'exports/C/{raw:03d}/{field}.png')
            assert error==0,(raw,field,error);checks.append(dict(raw=raw,field=field,max_error=error))
        receipt=read(run/f'exports/C/{raw:03d}/provenance.json')
        if receipt.get('actor',{}).get('source')=='original_native_fallback':fallback.append(dict(raw=raw,actor=receipt['actor']))
        print('CPU_REPLAY',raw,flush=True)
    with Image.open(run/'exports/C/000/a20.png') as im:assert np.asarray(im.getchannel('A')).max()==0
    for field in ['static','a20','joint','delete_a9']:assert diff(run/f'exports/C/119/{field}.png',anchor/f'groups/A/04_composite/119/{field}.png')==0
    write(ROOT/'integrity.json',dict(passed=True,C_calls=213,C_generated_calls=117,C_reused_calls=96,
        unchanged_reused_outputs=True,all_C_inputs_two_images_fixed_seed42=True,input_output_records=rows,
        composition_replay_frames=108,composition_replay_images=len(checks),max_composition_RGBA_error=0,
        composition_checks=checks,raw000_empty_alpha_passed=True,raw119_anchor_passed=True,
        actor_native_fallbacks=fallback,anchor_source='anchor_source_receipt.json',evaluation_A119_mask_unchanged=True,human_verdict=None,new_model_calls=0))
    # 不更改路线边界；显式保留56→57及认可锚点118→119，不混入总体平均。
    slices={}
    for name in ['metrics/road_pairs.json','metrics/actor_pairs.json','texture_metrics/pairs.json']:
        slices[name]=[x for x in read(ROOT/name) if (x['previous'],x['current']) in [(56,57),(118,119)]]
    write(ROOT/'route_boundary_audit.json',dict(boundary='raw056 ROI → raw057 full RGBA',method_changed_here=False,rows=slices,
        note='输入路线沿用既有冻结记录；扩展未消除已有路线切换差异'))

def pack():
    files=[]
    for folder in ['code','run/assets','run/groups/A/04_composite','run/groups/C','run/groups/N','run/exports/C','run/exports/N','query','metrics','texture_metrics','smoke_metrics','smoke/groups/C','smoke_replay/groups/C','anchor_replay_inputs']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:files.append((p,'replay/'+p.relative_to(ROOT).as_posix()))
    for p in ROOT.glob('*.json'):files.append((p,'replay/'+p.name))
    for folder in ['run','smoke','smoke_replay']:
        files.append((ROOT/folder/'manifest.json','replay/'+folder+'/manifest.json'))
    for name in ['controller.py','prepare.py','audit_and_pack.py']:files.append((ROOT/name,'replay/'+name))
    out=ROOT/'evidence';out.mkdir(exist_ok=True);target=out/'fixed108_evidence.zip'
    assert not target.exists(),'保留已有封包'
    seen=set();manifest=[]
    with zipfile.ZipFile(target,'w',zipfile.ZIP_STORED) as z:
        for p,name in sorted(files,key=lambda x:x[1]):
            if name in seen:continue
            seen.add(name);info=zipfile.ZipInfo(name,(2026,12,5,0,0,0));info.create_system=3;info.external_attr=0o100644<<16;info.file_size=p.stat().st_size
            with p.open('rb') as src,z.open(info,'w') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
            manifest.append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
        data=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8');info=zipfile.ZipInfo('file_manifest.json',(2026,12,5,0,0,0));info.create_system=3;info.external_attr=0o100644<<16
        z.writestr(info,data)
    (out/'file_manifest.json').write_bytes(data)
    receipt=dict(path=str(target),bytes=target.stat().st_size,sha256=sha(target),files=len(manifest),frames=108,
        new_formal_calls=117,new_smoke_calls=6,new_replay_calls=1,new_training_updates=0,power_policy='OFF_AFTER_VERIFIED_DELIVERY',archive_format='deterministic_stored_fixed_date')
    write(out/'receipt.json',receipt);print(json.dumps(receipt),flush=True)

def main():
    query_assets()
    while True:
        s=read(ROOT/'status.json')
        if s['phase']=='GENERATION_AND_EVALUATION_COMPLETE':break
        assert not s['phase'].startswith(('FAILED','STOPPED')),s
        proc=Path('/proc')/str(s['pid']);assert proc.exists() and proc.joinpath('stat').read_text().split()[2]!='Z','控制器已退出'
        write(ROOT/'evidence_state.json',dict(phase='WAITING_FULL108',pid=os.getpid(),updated_unix=time.time()));time.sleep(20)
    write(ROOT/'evidence_state.json',dict(phase='CPU_INTEGRITY_AND_PACKAGING',pid=os.getpid(),updated_unix=time.time()))
    audit();pack()
    write(ROOT/'evidence_state.json',dict(phase='EVIDENCE_READY',pid=os.getpid(),updated_unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as e:
        write(ROOT/'evidence_state.json',dict(phase='FAILED',pid=os.getpid(),error=repr(e),traceback=traceback.format_exc(),updated_unix=time.time()))
        raise
