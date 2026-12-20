"""Set an isolated CUDA allocator budget, then invoke the unmodified native entry point."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import torch

cmd=sys.argv[1:]
assert cmd[0] in ('run.py','bridge.py') and os.environ['CUDA_VISIBLE_DEVICES']=='0'
entry=Path.cwd()/cmd[0]
sys.argv=cmd
sys.path[0]=str(entry.parent)
dst=Path(os.environ['RECEIPT'])
assert not dst.exists()
free,uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free,uuid','--format=csv,noheader,nounits'],text=True).strip().split(', ')
assert int(free)>=8192,free
meta=dict(cmd=cmd,entry=str(entry),device=uuid,free_before_MiB=int(free),pid=os.getpid(),
          torch=torch.__version__,cuda=torch.version.cuda,allocator_limit_MiB=7168,
          boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
torch.cuda.set_per_process_memory_fraction(7168*2**20/torch.cuda.get_device_properties(0).total_memory,0)
start=time.monotonic()
try:
    runpy.run_path(str(entry),run_name='__main__')
    torch.cuda.synchronize()
    meta['ok']=True
finally:
    meta.update(seconds=round(time.monotonic()-start,3),
                peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,2),
                peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20,2))
    dst.write_text(json.dumps(meta,indent=2)+'\n')
    print('CUDA_RECEIPT',meta,flush=True)
