import time,subprocess,sys,os
from pathlib import Path
import dispatch as d
H=d.D/'driving'
U=d.W/'scene065_cut_20261219/trackerlab/diag'
root=H/('cpu_sd_'+str(time.time_ns()))
root.mkdir()
env=dict(d.ENV,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
assert d.sha(U/'run.sh')=='669a533237e795fe07da689111aa313b5a8ca836a35605986375f094b7e3fa04'
assert d.read(H/'paired_parsers.json')['script']==d.sha(d.A.parent/'driving_probe.py')
print('CPU',root,flush=True)
script=os.path.relpath(d.A.parent/'driving_probe',U)
with (root/'sd.log').open('x') as log:
    subprocess.run(['/bin/bash',str(U/'run.sh'),'cpu','sd',script,str(root/'sd.json')],
        check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
subprocess.run([d.P,'-Bu','action_score.py',str(root/'sd.json'),str(root/'sd_score.json')],cwd=d.A.parent,env=env,check=True)
print('CPU VERIFIED',root,flush=True)
