from pathlib import Path
import json,os
p=Path(__file__).resolve().parent/'job_specs.json'
m=json.loads(p.read_bytes()) if p.exists() else {}
for key,mode,receipt in [('qwen_smoke','smoke','qwen/smoke_complete.json'),('qwen_all','all','qwen/all_complete.json')]:
    argv=['/root/autodl-tmp/envs/qwen-image21/bin/python','-Bu',str(p.parent/'execute.py'),mode]
    if mode=='all':argv+=['--spec-revision','cooperative-yield-v1']
    m[key]=dict(argv=argv,receipt=receipt)
t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(m,indent=2)+'\n');t.replace(p)
print(json.dumps(m))
