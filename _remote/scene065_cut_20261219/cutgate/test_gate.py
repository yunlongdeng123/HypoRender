"""Preflight on the server. Does not create model or admission receipts."""
from plan import D,F,J,PROBE,STAGES,need,read,save,sha,stem
from gate import jobs,prompt,redo,gates,check,target,q
import numpy as np
import ast,sys
from unlock import handoff,readiness
from rewrite import SYS,MODEL
from pathlib import Path
import subprocess

def main():
    for f in D.glob('*.py'): ast.parse(f.read_text())
    subprocess.run(['bash','-n',str(D/'run.sh')],check=True)
    need(sha(Path('/cloud/cloud-s3fs/HypoRender-065-20261219/models')/MODEL/'system_prompt.txt')==SYS,'PE system text')
    need(len(read(D/'inventory.json')['records'])==89,'episode')
    k=read(D/'regression.json')
    need(len(k['results'])==13 and len(k['tests'])==12 and all(k['tests'].values()),'replay')
    calls={}
    for name in ('reference_only','preview'):
        rec=read(D/'probe'/name/'checks/C_dry_run.json')
        need(not rec['gpu_executed'] and len(rec['calls'])==4,'dry run')
        calls[name]=rec['calls']
    old=read(F/'pe/manifest.json')
    for k,j in enumerate(jobs('probe')):
        i=j['raw']; ca=calls['reference_only'][k]; cb=calls['preview'][k]
        need(ca['prompt']==old['jobs'][k]['prompt'] and ca['prompt']!=cb['prompt'],'A/B text')
        for arm in (ca,cb):
            need(arm['job']['raw']==i and arm['seed']==42 and arm['num_inference_steps']==8,'recipe')
            need([r['role'] for r in arm['ordered_images']]==['current_geometry','fixed_appearance'],'order')
            base=D/'probe'/arm['job']['new_source_binding']['mode']
            need([sha(base/r['path']) for r in arm['ordered_images']]==j['inputs'],'handoff')
        need(not any(s in cb['prompt'] for s in ['three-quarter','wiper','stop lamp','bumper']),'PE geometry leak')
        if not j['lamps']: need('rear lights' not in cb['prompt'],'out of frame')
        need(prompt(j,ca['prompt'],2,['temporal_jump'])!=cb['prompt'],'retry unchanged')
    rows=[dict(approved=not err,metrics=dict(reject=err)) for err in ([],['lost_bright_plate_cue'],['temporal_jump'])]
    rows.append(dict(approved=False,metrics=dict(reject=[])))
    need([redo(r) for r in rows]==[False,True,True,False],'retry policy')
    a,m,x,_=target(75)
    norm=gates.normalize(a,a,m)
    jump=gates.normalize(np.clip(a.astype(float)+36,0,255),a,m)
    need(not gates.temporal(norm,norm)['reject'] and gates.temporal(norm,jump)['reject']==['temporal_jump'],'temporal guard')
    results=readiness('probe')
    if not (D/'probe/admitted').exists():
        need(results['approved']==0 and results['rejected']==PROBE,'absent images admitted')
        for target_stage in ('short','episode'):
            try: handoff(target_stage)
            except (FileNotFoundError,ValueError):continue
            raise RuntimeError('advanced without approvals')
    code={str(f.relative_to(J)):sha(f) for f in list(D.glob('*.py'))+[D/'run.sh',J/'poseguide/guide.py',J/'recamguard/gates.py']}
    status=dict(stage='CPU before GPU',gpu_calls=0,archived_outputs=13,negative_controls=12,
                two_image_previews=8,reference_only_text_identical=True,production_prompts_generated=False,
                material_filter_preview=True,selective_retry=True,temporal_negative_rejected=True,
                admitted_now=results['approved'],blocked_now=results['rejected'],code=code)
    save(D/'preflight.json',status,True)
    print('CPU OK',results['approved'],'current approvals')
if __name__=='__main__':main()
