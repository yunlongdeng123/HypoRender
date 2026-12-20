"""CPU-only negative tests, archived frames and in-memory perturbations. Never creates admitted frames."""
import hashlib,json
from pathlib import Path
import numpy as np
import guard,runner
from guard import D,J,R,CASES,sha,state,require,read,rgb,require_candidate
from gates import normalize,temporal,frame

def verify():
    tests={}
    def reject(k,fn):
        try:
            fn()
        except (ValueError,AssertionError) as e:
            tests[k]=str(e)
        else:raise AssertionError('should reject '+k)
    b=state(75)
    source=J/'fullq/pe/completed/raw075/front.png'
    row=dict(raw=75,camera='front',episode='work/diff115/L1',sensor_sha256=b['sensor'],
             input_sha256=sha(b['clean']),output_sha256=sha(source),approved=True,
             qwen_steps=8,attempt=1,reference_raw=10,source_latest_raw=75)
    q=require_candidate(row,b,source)
    for key,value in [('raw',76),('camera','front_right'),('episode','work/clean115/L1'),
                      ('sensor_sha256','stale'),('input_sha256',sha(b['native'])),('output_sha256',sha(b['clean'])),
                      ('approved',False),('qwen_steps',4),('attempt',0),('reference_raw',95),('source_latest_raw',76)]:
        reject('wrong_'+key,lambda:require_candidate(dict(row,**{key:value}),b,source))
    for key,path in [('no_edit',b['clean']),('dirty_road',b['native']),('wrong_t',J/'fullq/pe/completed/raw060/front.png')]:
        reject(key,lambda:require_candidate(dict(row,output_sha256=sha(path)),b,path))
    b['condition']=b['clean'];b['source']=source;b['card']['source']=sha(source)
    reject('duplicate',lambda:guard.consecutive([b,b]))
    reject('dropped',lambda:guard.consecutive([b,state(77,False)]))
    reject('reversed',lambda:guard.consecutive([b,state(74,False)]))
    reject('conflicting_condition',lambda:guard.consecutive([dict(b,condition=b['native'])]))
    reqs={}
    for arm in runner.ARMS:
        req=runner.request([b],'probe',arm,D/'runs'/'unit_preflight'/arm)
        runner.worker_preflight(req)
        inrow=req['inputs'][0]
        reqs[arm]=(inrow['source_sha256'],inrow['condition_sha256'])
        reject('modified_'+arm,lambda:runner.worker_preflight(dict(req,inputs=[dict(inrow,source_sha256='wrong')])))
    require(len(set(reqs.values()))==4,'factorial roles')
    schedule=runner.windows('episode')
    ticks=guard.decision_ticks()
    require([z[-1] for z in schedule]==CASES['episode'] and len(schedule)==89,'episode coverage')
    require(all(z==list(range(max(10,z[-1]-16),z[-1]+1)) for z in schedule),'temporal coverage')
    require(len(ticks)==18 and max(ticks)==95 and not 98 in ticks,'terminal decision')
    require(runner.windows('short')==[list(range(67,84))],'short coverage')
    n,a,m=rgb(b['native']),rgb(b['clean']),b['mask']
    p=normalize(q,a,m)
    require(not temporal(p,p)['reject'],'unchanged')
    tinted=q.copy()
    tinted[m]=np.minimum(255,tinted[m].astype(float)+25).astype('uint8')
    require('temporal_jump' in temporal(p,normalize(tinted,a,m))['reject'],'flash')
    require('old_footprint_dark' in frame(n,a,q,n,m)['reject'],'ghost')
    require('scene_mismatch' in frame(n,a,q,np.zeros_like(a),m)['reject'],'black output')
    reg=read(D/'archived.json')
    require(all(sha(J/name)==digest for name,digest in reg['source_code'].items()),'stale audit')
    checks={r['raw']:r for r in reg['paired']}
    for stage in ['qwen_only','source']:
        require('lost_bright_plate_cue' in checks[60][stage]['reject'],'lost plate')
    require('invented_pair' in checks[95]['control']['reject'] and
            'invented_pair' not in checks[95]['source']['reject'],'spurious lamps')
    require(len(reg['actual_l1'])==8 and all(v['readout']==68 for v in reg['actual_l1']),'decision offsets')
    require(len(reg['short_grid_rejected'])==3,'short grid')
    return dict(cpu=True,gpu=0,live_actions=0,archive=sha(D/'archived.json'),
                negative_cases=tests,negative_count=len(tests),conditions_orthogonal=True,
                temporal_flash_rejected=True,ghost_rejected=True,black_output_rejected=True,
                qwen_drop_plate_rejected=True,control_added_lamps_rejected=True,
                episode_windows=len(schedule),decision_times=ticks,terminal_display_only=98,
                code=runner.code())

if __name__=='__main__':print(json.dumps(verify(),allow_nan=False,indent=2))
