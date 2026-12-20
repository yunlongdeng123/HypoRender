"""Run after scoring. The receipt is also verifiable offline without any model or raw arrays."""
from pathlib import Path
import hashlib
import json
import sys
D=Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_bytes())

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def verify(local):
    pre='cpu_stream_actual_'
    tasks=['3_probe','3_sequence','6_probe']
    nums={'3_probe':[45,60,75,95],'3_sequence':list(range(10,96,5)),'6_probe':[45,60,75,95]}
    paths=[D/p for p in ['net.py','views.py','run.py','run.sh','prepare.sh','deps.txt',
                          'score.py','diagnose.py','geometry_audit.py','validate_warp.py',
                          'rig_check.json','warp_check.json','checks.py','compare.py','paired.json']]
    results={}
    tables={}
    for task in tasks:
        path=D/(pre+task+'.json')
        trial=load(path)
        check(trial['ok'] and trial['inputs']==sha(D.parent/'inputs.json'),'missing observations')
        check(trial['strict'] and trial['model_state_entries']==1117 and
              trial['checkpoint']=='62de2739211dd0d591d125440db7969488b2304ae58531594f60fa47f7e424bd','model')
        check(all(sha(D/k)==v for k,v in trial['code'].items()),'source changed')
        check([s['raw'] for s in trial['steps']]==nums[task],'window selection')
        check(trial['args']['device']=='cpu' and trial['args']['cams']==int(task[0]),'input shape')
        results[task]={s['raw']:s for s in trial['steps']}
        if not local:
            for s in trial['steps']:
                check(sha(D/s['path'])==s['sha256'],'array checksum')
        paths.append(path)
        for label in ['score','nearest','components']:
            tab=D/(pre+task+'_'+label+'.json')
            doc=load(tab)
            check(doc.get('sha256',doc.get('source_sha256'))==sha(path),'summary mismatch')
            check([s['raw'] for s in doc['steps']]==nums[task],'summary times')
            if label=='score':
                tables[task]={s['raw']:s for s in doc['steps']}
                for r in doc['steps']:
                    check(0<=r['vehicle_hit']<=r['hit']<=r['total'],'hits')
            paths.append(tab)
    for r in nums['3_probe']:
        a=results['3_probe'][r]
        b=results['3_sequence'][r]
        check((a['sha256'],a['input'])==(b['sha256'],b['input']),'probe replay mismatch')
        check(tables['3_probe'][r]==tables['3_sequence'][r],'scoring replay mismatch')
    pair=load(D/'paired.json')
    check([s['raw'] for s in pair['steps']]==nums['3_probe'],'pair ticks')
    for row in pair['steps']:
        for name,task in [('front3','3_probe'),('black6','6_probe')]:
            check(row[name]['a17']==tables[task][row['raw']]['vehicle_hit'],'paired counts')
    warp=load(D/'warp_check.json')
    check([r['raw'] for r in warp['steps']]==nums['3_probe'],'warp ticks')
    for row in warp['steps']:
        check(row['bev_identical'] and row['current_label_identical'] and row['max_ray_error_m']<1e-4 and
              row['input']==results['3_probe'][row['raw']]['input'],'geometry')
    receipt=dict(ok=True,stacks=tasks,strict_model=True,slots=[3,6],grid_cell_m=.5,reproduced=4,
                 cpu_windows=sum(map(len,nums.values())),history_s=1.,gpu_forwards=0,
                 files={p.name:sha(p) for p in paths})
    dst=D/'verified.json'
    if local:
        check(load(dst)==receipt,'local mismatch')
    else:
        dst.write_text(json.dumps(receipt,indent=2)+'\n')
    print('verified',sha(dst),len(paths),receipt['cpu_windows'])
    for k,v in tables.items():
        r=v[75]
        print(k,'raw075',r['hit'],r['total'],r['peak_vehicle_p'])

if __name__=='__main__':
    verify('--local' in sys.argv)
