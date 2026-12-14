"""新建108帧续作现场；旧现场只读，逐调用核对后复用。"""
from pathlib import Path
import copy,hashlib,os,shutil,json,sys,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from motion_proj.worldsim_v9.reference_probe import read,write,conditions,image_info,prediction
from motion_proj.worldsim_v9.native_reference_composition import _vehicle_module

def main():
    old=ROOT.parent/'S1_fixed_reference_108_20261204';om=read(old/'run/manifest.json')
    original=Path(om['reused_frames'][0]['source']);base=read(original/'run/manifest.json')
    assert not (ROOT/'run/manifest.json').exists(),'已完成准备；禁止覆盖'
    for folder in ['assets','groups','exports']:
        if not (ROOT/'run'/folder).exists():shutil.copytree(old/'run'/folder,ROOT/'run'/folder,copy_function=os.link)
    m=copy.deepcopy(om)
    m['jobs']=sorted([j for j in base['jobs'] if j['group']=='C']+om['jobs'],key=lambda j:(j['raw'],j['layer']=='a20'))
    assert len(m['jobs'])==216
    m['native_source']=str(ROOT.parent/'S1_dual_qwen_199_20261202')
    m.update(task_id='WS-V9-FIXED-REFERENCE-108-COMPLETE-20261205',compose_after_prediction=True,
             history_disabled=True,resources={'planned_new_calls':117,'reused_calls':96,'engineering_smoke_calls':6,'engineering_replay_calls':1})
    reused=[];missing=[]
    for j in m['jobs']:
        if j['bypass']:continue
        expected=conditions(ROOT/'run',m,j)
        expected['actual_image_metadata']=[image_info(ROOT/'run'/x['path']) for x in expected['ordered_images']]
        p=(ROOT/'run'/j['output']).with_suffix('.json')
        if p.exists():
            rec=read(p);assert rec['effective_call']==expected,(j['raw'],j['layer'],'prior call differs')
            assert rec['status']=='prediction_complete'
            original_record=old/'run'/p.relative_to(ROOT/'run')
            rec.update(generated_here=False,new_inference_steps=0,reused_from=str(original_record),
                previous_run_seconds=rec.get('previous_run_seconds',rec.get('seconds',0)),seconds=0)
            write(p,rec)
            reused.append({'raw':j['raw'],'layer':j['layer'],'record':str(original_record),
                'output_sha256':hashlib.sha256((ROOT/'run'/j['output']).read_bytes()).hexdigest(),
                'ordered_input_sha256':[hashlib.sha256((ROOT/'run'/x['path']).read_bytes()).hexdigest() for x in expected['ordered_images']]})
        else:missing.append({'raw':j['raw'],'layer':j['layer']})
    assert len(reused)==96 and len(missing)==117,(len(reused),len(missing))
    source=Path(m['native_source']);versions={}
    for raw in m['frame_ids']:
        if raw in (0,119):continue
        record=read(ROOT/f'run/assets/{raw:03d}/original_object_postprocess.json')
        mod,path=_vehicle_module(source,record)
        versions[str(raw)]={'version':record['pipeline_sha256'],'path':str(path)}
    write(ROOT/'run/manifest.json',m)
    smoke=ROOT/'smoke';smoke.mkdir()
    for folder in ['assets','groups/A']:shutil.copytree(ROOT/'run'/folder,smoke/folder,copy_function=os.link)
    sm=copy.deepcopy(m);sm['jobs']=[j for j in m['jobs'] if j['raw'] in (41,57,58)]
    sm['engineering_only']=True;assert len(sm['jobs'])==6
    write(smoke/'manifest.json',sm)
    write(ROOT/'reuse_audit.json',{'calls':reused,'reused':96,'new_required':117,'all_calls_exact':True})
    write(ROOT/'postprocess_versions.json',versions)
    write(ROOT/'contract.json',{'task_id':m['task_id'],'registered_unix':time.time(),'target_frame_ids':m['frame_ids'],
        'missing_frames':list(range(41,100)),'partial_static_reused':41,'planned_formal_calls':117,'planned_formal_steps':4680,
        'reused_calls':96,'prior_complete_frames':49,'smoke_frames':[41,57,58],'smoke_calls':6,'smoke_steps':240,
        'smoke_restore_after_calls':4,'fresh_smoke_replay_calls':1,'fresh_smoke_replay_steps':40,
        'same_model_prompt_ordered_references_seed42_40steps_as_productionC':True,
        'source_model_sha256':read(old/'contract.json')['source_checkpoint_sha256'],
        'extra23_C_frames_preserved':True,'expected_pool_frames_after_target_completion':131,
        'power_policy':'OFF_AFTER_DELIVERY_AND_NO_OTHER_TASKS','new_training_updates':0,'new_scene_updates':0,'new_PE_calls':0,
        'old_controllers_not_resumed':True,'human_verdict':None,'failure_ledger_refs':['V82-F01','V82-F06'],'failure_ledger_delta':'none'})
    write(ROOT/'source_snapshot.json',{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'code').rglob('*.py')})
    print({'prepared':str(ROOT),'reused':96,'new':117,'versions':len(versions)},flush=True)

if __name__=='__main__':main()
