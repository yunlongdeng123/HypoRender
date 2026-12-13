"""Atomically publish the experimental yield hook; preserve the running revision."""
from pathlib import Path
import ast,hashlib,json,os,shutil,subprocess,time
q=Path(__file__).resolve().parent
history=q/'deployment_history'/str(time.time_ns());history.mkdir(parents=True)
rows=[]
for name in ('pipeline.py','execute.py','register_jobs.py'):
    original=q/name;staged=q/(name+'.next')
    ast.parse(staged.read_bytes())
    old=original.read_bytes();new=staged.read_bytes()
    shutil.copy2(original,history/name)
    rows.append(dict(file=name,before_sha256=hashlib.sha256(old).hexdigest(),after_sha256=hashlib.sha256(new).hexdigest(),before_mtime=original.stat().st_mtime,archived_before_path=(history/name).relative_to(q.parent).as_posix()))
    os.replace(staged,original)
subprocess.run(['/usr/bin/python3','-B',str(q/'register_jobs.py')],check=True)
value=dict(revision='cooperative-yield-v1',unix=time.time(),files=rows,running_calls_interrupted=False,trigger_created=False,scope='Experimental scheduling control only; no method, prompt, reference, steps, seed or composition changes')
temp=q/'deployment_receipt_cooperative_yield_v1.json.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(q/'deployment_receipt_cooperative_yield_v1.json')
print(json.dumps(value,indent=2))
