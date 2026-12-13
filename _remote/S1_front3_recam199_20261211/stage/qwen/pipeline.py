"""Selected35K fixed-reference C: native layers, ordered Qwen calls, native visibility composition."""
from pathlib import Path
import argparse, copy, hashlib, importlib.util, inspect, json, math, os, shutil, subprocess, sys, time
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
WS=HERE.parents[1]
NATIVE=WS/'S1_front3_vehicle_box_only_20261210'
ORIGINAL=WS/'S1_fixed_reference_108_complete_20261205'
DUAL=WS/'S1_dual_qwen_199_20261202'
EXPECTED='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
PY='/root/autodl-tmp/envs/qwen-image21/bin/python'
sys.path.insert(0,str(ORIGINAL/'code'))
from motion_proj.worldsim_v9.reference_probe import PROMPTS, prediction, read, write, conditions, image_info
from motion_proj.worldsim_v9.native_reference_composition import _vehicle_module

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def link(a,b):
    a,b=Path(a),Path(b);b.parent.mkdir(parents=True,exist_ok=True)
    if b.exists():assert sha(a)==sha(b),(a,b)
    else:os.link(a,b)
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def environment():
    env=os.environ.copy();env.update(PYTHONPATH=':'.join([str(ORIGINAL/'code'),str(WS/'S1_qwen_probe_20261201/compat'),str(WS/'S1_qwen_probe_20261201/runtime')]),HF_HUB_OFFLINE='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return env

def policy(raw):
    # Preserve each actual C postprocessor where it exists; extend its previously
    # executed full-canvas branch to new frames. No prior predicted RGB is copied.
    existing=ORIGINAL/f'run/assets/{raw:03d}/original_object_postprocess.json'
    other=DUAL/f'vehicle/final/raw{raw:03d}.json'
    chosen=existing if existing.is_file() else other
    old=read(chosen) if chosen.is_file() else {}
    if 'pipeline_sha256' in old:
        return {k:copy.deepcopy(old[k]) for k in ('layer','pipeline_sha256','same_frame_upper_preservation') if k in old},str(chosen),'inherited_exact_frame_algorithm_options'
    fallback=DUAL/f'vehicle/final/raw{1 if raw==0 else 57:03d}.json'
    old=read(fallback)
    return {k:copy.deepcopy(old[k]) for k in ('layer','pipeline_sha256','same_frame_upper_preservation') if k in old},str(fallback),'empty_or_manual_anchor_without_old_algorithm; inherited_executed_branch_only'

def prepare(frames=None):
    root=HERE/'run';root.mkdir(exist_ok=True)
    old=read(ORIGINAL/'run/manifest.json')
    templates={j['layer']:j for j in old['jobs'] if j['group']=='C' and j['raw']==1}
    for layer,rel in old['references'].items():link(ORIGINAL/'run'/rel,root/rel)
    ids=sorted(int(p.name) for p in (HERE/'layers').iterdir() if p.is_dir() and (p/'receipt.json').is_file())
    if frames is not None:ids=[x for x in ids if x in frames]
    jobs=[];sources={}
    for raw in ids:
        native=HERE/f'layers/{raw:03d}';row=read(native/'receipt.json');assert row['checkpoint_sha256']==EXPECTED
        assert all(sha(native/k)==v for k,v in row['files'].items())
        assets=root/f'assets/{raw:03d}';assets.mkdir(parents=True,exist_ok=True)
        for name in ('native_a20_rgba.png','static_model.png'):link(native/name,assets/name)
        link(native/'static.png',assets/'native_static.png')
        pol,origin,reason=policy(raw)
        # Old manual approval and old generated RGB never carry over to35K.
        write(assets/'original_object_postprocess.json',{**pol,'raw':raw,'policy_origin':origin,'adaptation':reason,'contains_old_generated_rgb':False,'new_checkpoint_sha256':EXPECTED})
        with Image.open(assets/'native_a20_rgba.png') as im:
            empty=im.getchannel('A').getbbox() is None
            if empty:
                # Same editor eligibility as original empty native8bit layer.
                # Preserve the float nonzero count separately rather than calling it exactly empty.
                im.save(assets/'a20_model.png')
                mapping=None
            elif pol['layer']=='roi':
                sys.path.insert(0,str(DUAL/'vehicle'));roi=module('new35k_roi',DUAL/'vehicle/roi.py')
                mapping=roi.create(assets/'native_a20_rgba.png',HERE/'roi_build'/f'{raw:03d}')
                link(HERE/f'roi_build/{raw:03d}/model_inputs/native_a20_rgba.png',assets/'a20_model.png')
            else:
                link(assets/'native_a20_rgba.png',assets/'a20_model.png');mapping=None
        write(assets/'input_mapping.json',dict(raw=raw,branch=pol['layer'],roi=mapping,native_size=[480,320],static_model_size=[1536,1024],static_resampling='Pillow LANCZOS full frame',empty_native_8bit=empty,float_nonzero=row['A20_float_nonzero'],raw119_anchor_bypass=False,policy_origin=origin))
        sources[str(raw)]=dict(layer_receipt_sha256=sha(native/'receipt.json'),native_layers_sha256=sha(native/'layers_float32.npz'),mapping_sha256=sha(assets/'input_mapping.json'),policy_sha256=sha(assets/'original_object_postprocess.json'))
        for layer in ('static','a20'):
            job=copy.deepcopy(templates[layer]);job.update(raw=raw,window='front199',primary=f'assets/{raw:03d}/{layer}_model.png',output=prediction('C',layer,raw),source_layer=pol['layer'] if layer=='a20' else 'static',bypass='empty_native_A20_8bit' if layer=='a20' and empty else None,prompt=PROMPTS[layer])
            job['new_source_binding']={**sources[str(raw)],'checkpoint_sha256':EXPECTED,'primary_sha256':sha(root/job['primary']),'fixed_reference_sha256':sha(root/old['references'][layer])}
            if job['bypass']:
                link(assets/'native_a20_rgba.png',root/job['output'])
                write((root/job['output']).with_suffix('.json'),dict(status='bypass',reason=job['bypass'],job=job,raw_prediction_before_postprocessing=False))
            jobs.append(job)
    manifest={k:copy.deepcopy(old[k]) for k in ('seed','num_inference_steps','sampling','model_recipe','references','reference_origin')}
    manifest.update(task_id='S1-FRONT35K-FIXED-C-199-20261211',checkpoint_sha256=EXPECTED,jobs=jobs,frame_ids=ids,windows={'front199':ids},history_disabled=True,compose_after_prediction=False,native_source=str(NATIVE),new_source_binding=sources,old_predictions_reused=0,old_119_anchor_bypass=False,contains_observed_rgb=False)
    previous=read(root/'manifest.json') if (root/'manifest.json').exists() else None
    if previous:
        oldjobs={(j['raw'],j['layer']):j for j in previous['jobs']}
        for j in jobs:
            if (j['raw'],j['layer']) in oldjobs:assert oldjobs[j['raw'],j['layer']]==j
    write(root/'manifest.json',manifest)
    write(HERE/'method_contract.json',dict(checkpoint_sha256=EXPECTED,original_report='deliverables/editable_abc_20261128/evaluation_ABC/index.html#fixed-appearance-baseline',original_fixed_code={p.name:sha(p) for p in (ORIGINAL/'code/motion_proj/worldsim_v9').glob('*.py')},prompts=PROMPTS,ordered_conditions='current35K independent layer, original fixed119 appearance reference; no causal history',seed=manifest['seed'],num_inference_steps=manifest['num_inference_steps'],sampling=manifest['sampling'],model_recipe=manifest['model_recipe'],fixed_references={k:dict(path=v,sha256=sha(root/v)) for k,v in manifest['references'].items()},changes=['new selected35K checkpoint, physical front199 cameras','native render arrays and same-frame inputs regenerated','raw119 manual display anchor disabled; real new35K Qwen edit','raw000 and any empty layer determined from new35K quantized alpha; float emptiness separately recorded','full independent owner data avoids legacy missing-owner grouped-colour/track-centre proxy','native exact learned environment replaces legacy CPU cubemap approximation in guard; no face seam approximation','raw119 guard/release/radiance locks removed because new35K is not an approved anchor'],unchanged=['Qwen2.1 revision and runtime','final prompts, ordered fixed reference bytes, seed42,40 steps,sampling','per-frame old ROI/full processing and versioned A20 matte/registration/own-frame upper options where present','native alphaT static transport and fixed-alpha A20 straightRGB correction','changed A20 contour preview semantics and geometry-only native release with parent lighting','all nontarget vehicle native geometry and colours; environment/geometry/alpha unchanged by Qwen'],forbidden_old_composites_or_observed_rgb=False,training_updates=0,power_policy='KEEP_ON'))
    return manifest

_COMPOSITOR=None
def compositor():
    global _COMPOSITOR
    if _COMPOSITOR:return _COMPOSITOR
    target=HERE/'adapted_scene';target.mkdir(exist_ok=True)
    audit={}
    for name in ('publish.py','static_transport.py','finite_backplate.py','vehicle_radiance.py','native_release.py','contour_environment.py'):
        src=DUAL/'ops/scene'/name;original=src.read_text(encoding='utf8');text=original
        # Only historical accepted-anchor locks are removed. Native algorithm is retained.
        if name in ('publish.py','finite_backplate.py','vehicle_radiance.py','native_release.py'):
            text=text.replace('raw==119','False').replace('raw == 119','False')
        if name=='native_release.py':text=text.replace('f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428',EXPECTED)
        dest=target/name
        if dest.exists():assert dest.read_text(encoding='utf8')==text
        else:dest.write_text(text,encoding='utf8')
        audit[name]=dict(original=str(src),original_sha256=sha(src),adapted_sha256=sha(dest),text_changed=text!=original)
    sys.path.insert(0,str(target))
    p=module('publish',target/'publish.py');p.ROOT=HERE;p.S1=NATIVE;p.LAYERS=HERE/'layers';p.OLD=HERE/'no_old_predictions_allowed'
    import contour_environment
    def native_environment(raw):
        with np.load(HERE/f'layers/{raw:03d}/layers_float32.npz') as z:env=z['environment_rgb'].transpose(1,2,0).copy()
        return env,np.zeros(env.shape[:2],dtype=bool)
    contour_environment.sample=native_environment
    write(HERE/'compositor_source_adaptation.json',dict(checkpoint_sha256=EXPECTED,files=audit,environment='actual same-frame native GPU environment RGB, not old CPU checkpoint or camera cache',raw119_old_anchor_locks=False))
    _COMPOSITOR=p;return p

def register(root,raw):
    assets=root/f'assets/{raw:03d}';original=read(assets/'original_object_postprocess.json');mapping=read(assets/'input_mapping.json')
    with Image.open(assets/'native_a20_rgba.png') as im:native=np.asarray(im.convert('RGBA')).copy()
    if mapping['empty_native_8bit']:return native,dict(bypass='new35K_empty_native8bit',float_nonzero=mapping['float_nonzero'])
    m,path=_vehicle_module(DUAL,original)
    current=m.rgba(root/prediction('C','a20',raw));conditioning=m.rgba(assets/'a20_model.png')
    cutout,matte=m.cutout(current);branch=original['layer']
    if branch=='roi' and matte['mode'] in ('native_unchanged','native_alpha_exterior_cleanup') and hasattr(m,'open_baked_white_gap'):
        cutout,gap=m.open_baked_white_gap(cutout)
        if gap:matte={**matte,'baked_white_gap':gap}
    options={'keep_native_upper':branch=='roi'} if 'keep_native_upper' in inspect.signature(m.fit).parameters else {}
    scale,shift,registration=m.fit(conditioning,cutout,**options)
    if branch=='roi':
        roi=mapping['roi'];shift=(shift+.5)/roi['scale']-.5+np.asarray(roi['crop_xywh'][:2]);scale/=roi['scale']
    result=m.warp(cutout,scale,shift)
    report=dict(source_layer=branch,postprocess_source=str(path),pipeline_sha256=sha(path),matte=matte,registration=registration,scale=float(scale),shift=shift.tolist(),appearance_proxy=m.appearance(cutout),human_verdict=None)
    if original.get('same_frame_upper_preservation'):result,report['same_frame_upper_preservation']=m.keep_source_upper(native,result)
    return result,report

def compose_frame(root,raw):
    out=root/f'exports/C/{raw:03d}';marker=out/'provenance.json'
    manifest=read(root/'manifest.json');jobs={j['layer']:j for j in manifest['jobs'] if j['raw']==raw}
    if not all((root/j['output']).is_file() and (root/j['output']).with_suffix('.json').is_file() for j in jobs.values()):return None
    bind={layer:sha(root/j['output']) for layer,j in jobs.items()}
    if marker.exists():
        rec=read(marker);assert rec['checkpoint_sha256']==EXPECTED and rec['prediction_sha256']==bind
        assert all(sha(out/k)==v for k,v in rec['output_sha256'].items());return rec
    p=compositor();native=HERE/f'layers/{raw:03d}';assets=root/f'assets/{raw:03d}'
    try:actor,actor_audit=register(root,raw)
    except ValueError as e:
        # Exact historical failure semantics; retain this frame nativeA20, mark quality failure.
        with Image.open(assets/'native_a20_rgba.png') as im:actor=np.asarray(im.convert('RGBA')).copy()
        actor_audit=dict(source='original_native_fallback',quality_floor_pass=False,failure=str(e),human_verdict=None)
    with Image.open(root/jobs['static']['output']) as im:edited=np.asarray(im.convert('RGB'))
    with Image.open(assets/'static_model.png') as im:primary=np.asarray(im.convert('RGB'))
    delta=p.road.aligned_delta(edited,primary,(480,320))
    with np.load(native/'layers_float32.npz') as archive:z={k:archive[k] for k in archive.files}
    assert p.ACTORS==read(native/'receipt.json')['owners']
    release=HERE/'native_release/frames'/f'raw{raw:03d}.npz';release.parent.mkdir(exist_ok=True,parents=True)
    if not release.exists():np.savez_compressed(release,**{key+'_'+field:z[key+'_visible_owners'][0:1] if field=='static_w' else z[key+'_rgb'] for key in ('delete_a20','delete_a9_a20') for field in ('rgb','static_w')})
    write(release.with_suffix('.json'),dict(ready=True,raw=raw,checkpoint_sha256=EXPECTED,file_sha256=sha(release),source_layers_sha256=sha(native/'layers_float32.npz')))
    alpha=z['owner0_alpha'][0];supported=np.where(alpha[...,None]>0,delta,0)
    displayed=p.road.rgb8(native/'static.png').astype('f8')/255+supported
    z['owner0_rgb']=z['owner0_rgb'].astype('f8')+supported.transpose(2,0,1)
    old=p.checked_rgba(assets/'native_a20_rgba.png')
    out.mkdir(parents=True,exist_ok=True);captured={};original_png=p.png
    def capture(path,array):
        captured[path.name]=p.disp(array)
        if path.name in ('keep.png','remove_a9.png'):np.save(out/path.with_suffix('.npy').name,array,allow_pickle=False)
    try:
        p.png=capture
        qa={setting:p.per_view(z,old,actor,displayed,delta,None,None,setting,out,native,new_policy=True) for setting in ('keep','remove_a9')}
    finally:p.png=original_png
    for setting,name in (('keep','joint'),('remove_a9','delete_a9')):
        Image.fromarray(captured[setting+'.png']).save(out/(name+'.png'))
        Image.fromarray(captured[setting+'_fixed.png']).save(out/(name+'_fixed_alpha.png'))
    Image.fromarray(p.disp(displayed)).save(out/'static.png');Image.fromarray(actor).save(out/'a20.png')
    with Image.open(native/'delete_a9.png') as im:native_deleted=np.asarray(im.convert('RGB'))
    affected=(captured['remove_a9.png']!=native_deleted).any(-1)
    Image.fromarray((affected*255).astype('uint8')).save(out/'repair_affected_mask.png')
    Image.fromarray((((old[:,:,3]>0)|(actor[:,:,3]>0))*255).astype('uint8')).save(out/'a20_edit_union.png')
    Image.fromarray(((abs(delta).max(-1)>0)*255).astype('uint8')).save(out/'static_delta_support.png')
    layer_processing={layer:dict(status=read((root/job['output']).with_suffix('.json'))['status'],primary_sha256=sha(root/job['primary']),fixed_reference_sha256=job['new_source_binding']['fixed_reference_sha256'],prediction_sha256=bind[layer],native_source='new35K',seed=manifest['seed'],steps=manifest['num_inference_steps'],bypass=job['bypass']) for layer,job in jobs.items()}
    protection=dict(native_visibility_closure_pass=all(x['owner_sum_vs_joint_alpha_max_error']<1e-5 for x in qa.values()),outside_A20_union_max_delta=max(x['outside_union_max_delta'] for x in qa.values()),A9_native_removed=True,other_owner_ids=[i for i in p.ACTORS if i not in (0,10,21)],other_owner_source='same35K native geometry/radiance; unchanged independent owners; same-frame recomputed native alphaT',A20_registration_quality_floor_pass=actor_audit.get('quality_floor_pass',True),native_release='same35K A20 geometry-only deletion with parent lighting',scientific_quality='pending')
    assert protection['native_visibility_closure_pass'] and protection['outside_A20_union_max_delta']==0
    rec=dict(status='complete',method='fixed_reference_C_static_plus_independent_A20_native_visibility',raw=raw,camera='front',checkpoint_sha256=EXPECTED,prediction_sha256=bind,source_layers_sha256=sha(native/'layers_float32.npz'),source_receipt_sha256=sha(native/'receipt.json'),contains_observed_rgb=False,old_generated_RGB_reused=False,raw119_anchor_bypass=False,native_float_compositor=True,size=[480,320],input_mapping=read(assets/'input_mapping.json'),layer_processing=layer_processing,protection_audit=protection,repair_mask='repair_affected_mask.png',actor=actor_audit,views=qa,output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='provenance.json'},human_verdict=None)
    write(marker,rec);print('COMPOSITE_COMPLETE',raw,actor_audit.get('source','generated'),flush=True);return rec

def delivery():
    rows=[]
    for native in sorted((HERE/'layers').glob('*/receipt.json')):
        rec=read(native);raw=rec['raw']
        choices=[('delete_native',native.parent/'delete_a9.png',native)]
        exported=HERE/f'run/exports/C/{raw:03d}'
        if (exported/'provenance.json').is_file():choices += [('delete_qwen',exported/'delete_a9.png',exported/'provenance.json'),('delete_qwen_background',exported/'static.png',exported/'provenance.json'),('delete_qwen_foreground',exported/'a20.png',exported/'provenance.json')]
        for stage,p,provenance in choices:
            with Image.open(p) as im:im.load();width,height=im.size;mode=im.mode
            relative=p.relative_to(HERE.parent).as_posix()
            rows.append(dict(raw=raw,camera='front',stage=stage,remote_file=relative,file=f'media/qwen/{stage}/raw{raw:03d}.png',sha256=sha(p),bytes=p.stat().st_size,width=width,height=height,mode=mode,provenance=provenance.relative_to(HERE.parent).as_posix(),checkpoint_sha256=EXPECTED,source_size=[480,320],contains_observed_rgb=False))
    value=dict(status='partial' if len([r for r in rows if r['stage']=='delete_qwen'])!=199 else 'complete',checkpoint_sha256=EXPECTED,remote_prefix=str(HERE.parent),rows=rows)
    write(HERE/'delivery_manifest.json',value);return value

def infer(root,limit):
    root=Path(root);manifest=read(root/'manifest.json')
    for j in manifest['jobs']:
        b=j['new_source_binding'];assert sha(root/j['primary'])==b['primary_sha256'];assert sha(root/manifest['references'][j['layer']])==b['fixed_reference_sha256']
    # Experimental queue control only. A trigger is consumed at the next NEW
    # batch entry, after the previous inference process composed and saved it.
    # No polling/termination signal is sent to a running model call.
    trigger=HERE/'yield_after_batch.json'
    if root==HERE/'run' and trigger.is_file():
        request=read(trigger);ident=str(request['id'])
        assert ident and len(ident)<=96 and all(c.isalnum() or c in '-_.' for c in ident),'Invalid unique yield id'
        consumed=HERE/'yield_consumed'/f'{ident}.json';consumed.parent.mkdir(exist_ok=True)
        if consumed.exists():
            duplicate=HERE/'yield_duplicates'/f'{time.time_ns()}_{ident}.json';duplicate.parent.mkdir(exist_ok=True);trigger.replace(duplicate)
        else:
            saved=[];pairs={}
            for j in manifest['jobs']:
                dest=root/j['output'];record=dest.with_suffix('.json')
                if not dest.exists() and not record.exists():continue
                assert dest.is_file() and record.is_file(),('Incomplete saved output',str(dest))
                previous=read(record)
                if j['bypass']:
                    assert previous['status']=='bypass';continue
                call=conditions(root,manifest,j)
                call['actual_image_metadata']=[image_info(root/x['path']) for x in call['ordered_images']]
                assert previous['status']=='prediction_complete' and previous['effective_call']==call,('Resume call differs',j['raw'],j['layer'])
                with Image.open(dest) as image:image.load();assert image.size==tuple(call['actual_image_metadata'][0]['size'])
                saved.append(dict(raw=j['raw'],layer=j['layer'],prediction_sha256=sha(dest),record_sha256=sha(record),primary_sha256=j['new_source_binding']['primary_sha256']))
                pairs.setdefault(j['raw'],[]).append(j['layer'])
            completed=sorted(raw for raw,layers in pairs.items() if set(layers)=={'static','a20'})
            for raw in completed:assert compose_frame(root,raw)['status']=='complete'
            delivery()
            request_sha=sha(trigger);trigger.replace(consumed)
            receipt=dict(status='yielded',id=ident,checkpoint_sha256=EXPECTED,exit_code=75,at_new_batch_entry=True,previous_batch_saved=True,gpu_call_active=False,semantic_or_method_failure=False,consumed_request=consumed.relative_to(HERE.parent).as_posix(),request_sha256=request_sha,completed_predictions=len(saved),completed_frames=completed,saved_predictions=saved,unique_id_consumed_once=True,unix=time.time(),reason=request.get('reason','Cooperative GPU handoff'),pipeline_sha256=sha(Path(__file__)))
            write(HERE/'yield_receipt.json',receipt)
            write(HERE/'yield_receipts'/f'{ident}.json',receipt)
            print('COOPERATIVE_YIELD_AT_NEW_BATCH',ident,len(saved),flush=True)
            raise SystemExit(75)
    cmd=[PY,'-Bu','-m','motion_proj.worldsim_v9.reference_inference','--run',str(root),'--group','C','--limit',str(limit),'--model','/root/autodl-tmp/models/Qwen/Qwen-Image-2.1','--model-receipt','/root/autodl-tmp/models/Qwen/Qwen-Image-2.1/download_receipt_20261201.json','--cap-gib','27']
    subprocess.run(cmd,env=environment(),check=True)
    for raw in manifest['frame_ids']:compose_frame(root,raw)
    if root==HERE/'run':delivery()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','infer','compose','delivery']);ap.add_argument('--limit',type=int,default=2);ap.add_argument('--root',type=Path,default=HERE/'run');a=ap.parse_args()
    if a.mode=='prepare':prepare();delivery()
    elif a.mode=='infer':infer(a.root,a.limit)
    elif a.mode=='compose':
        for raw in read(a.root/'manifest.json')['frame_ids']:compose_frame(a.root,raw)
        delivery()
    else:delivery()

if __name__=='__main__':main()
