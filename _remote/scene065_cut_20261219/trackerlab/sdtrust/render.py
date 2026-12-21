"""GPU-only 35K worker, one short batch at a time. Each input binds the full sensor state."""
import os,sys,json,hashlib,time
from pathlib import Path
D=Path(__file__).resolve().parent
J=D.parents[1]
sys.path.insert(0,str(J/'sensor'))
import service as sensor
import torch
def main():
    torch.cuda.set_per_process_memory_fraction(2048*2**20/torch.cuda.get_device_properties(0).total_memory)
    ctx=sensor.init()
    print('loaded',torch.cuda.memory_reserved()/2**20,flush=True)
    reqs=json.loads(Path(sys.argv[1]).read_bytes())
    for r in reqs:
        s=sensor.render(ctx,r)
        assert s['camera_error']<1e-4 and s['rig_error']<1e-4 and not s['diffusion']
        print(r['out'],s['raw'],s['peak_bytes']/2**20,torch.cuda.max_memory_reserved()/2**20,flush=True)
    print('render_complete',len(reqs))
if __name__=='__main__':main()
