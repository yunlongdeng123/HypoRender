"""Separate fixed teacher/world provenance from the individual refresh outputs."""
import hashlib,json
from pathlib import Path

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze(p,d):
    text=json.dumps(d,sort_keys=True,indent=1,allow_nan=False)+'\n'
    if not p.exists():
        with p.open('x') as out:out.write(text)
    if p.read_text()!=text:raise RuntimeError('provider drift: '+str(p))
    return digest(p)

def sources(runtime,run,model,query):
    cfg=json.loads((runtime/'config_C.json').read_bytes())
    calibration=digest(cfg['front3_views'])
    assert calibration==query['calibration_sha256']==cfg['front3_views_sha256']
    obs=Path(cfg['editable_observations'])/'observations'
    meta=[digest(obs/f'{i:03}.json') for i in range(199)]
    assert meta[query['raw']]==query['anchor_metadata_sha256']
    assert cfg['dynamic_actor_ids']==query['actor_ids'] and cfg['delete_actor_ids']==query['edited']==[]
    world=dict(scene='scene-065',views_sha256=calibration,metadata_sha256=meta,actor_ids=cfg['dynamic_actor_ids'],
               roster=digest(runtime/'evidence/actor_roster.json'),edited=[],mode='unchanged recorded world')
    fixed={k:model[k] for k in ['model','vendor_revision','checkpoint_revision','checkpoint_sha256',
      'runner_sha256','config_sha256','torch','attention','dimensions','seed','first_image','frame_stride',
      'cfg','guidance_rescale','eta','perframe_ae','ddim_steps','prompt']}
    fixed.update(adapter_sha256=query['adapter_sha256'],crop_xywh=query['crop_xywh'],resize=query['resize'],
        sensor_to_teacher=query['teacher_from_student'])
    result={}
    for k,values in [('teacher',fixed),('world',world)]:
        p=run/(k+'_source.json')
        result[k+'_file']=str(p)
        result[k+'_sha256']=freeze(p,values)
    return result
