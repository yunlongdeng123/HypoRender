"""Run the unchanged rear pilot or UniAD v1.0.1 under the same tracing hooks."""
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
D = HERE.parent
J = D.parent
U = J/'uniad'
sys.path[:0] = [str(D),str(J/'trackwhy'),str(U),str(J)]
import preflight as p
import rear_attention as ra
import probe
assert Path(probe.__file__).resolve()==J/'trackwhy/probe.py'
import pose101,serve,torch,world

mode = sys.argv[1]
assert mode in ('control','no_rear','clean')
CUDACAP = 4096
torch.cuda.set_per_process_memory_fraction(CUDACAP*2**20/torch.cuda.get_device_properties(0).total_memory)
start = time.perf_counter()
extra = []
def save(path, data):
    assert len(extra)==len(data['steps'])==20
    for s,details in zip(data['steps'],extra):
        assert s['raw']==details['raw']
        s.update(details)
    p.dump(HERE/path.name, dict(data, reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
           allocated_MiB=torch.cuda.max_memory_allocated()/2**20,cap_MiB=CUDACAP,
           gpu=torch.cuda.get_device_name(), elapsed_s=time.perf_counter()-start,
           pilot_sha=p.sha(D/'preflight.py'), probe_sha=p.sha(Path(probe.__file__)),
           worker_sha=p.sha(Path(__file__)), launch_sha=p.sha(HERE/'launch.py')))
orig = probe.analyze
def analyze(sc,r,out,st):
    check = out['pose_check']
    assert check['history']==(r['raw']>0) and check['max_error']<=1e-4
    extra.append(dict(raw=r['raw'],pose=check,tracks=out['tracks']))
    return orig(sc,r,out,st)
probe.analyze = analyze
if mode in ('control','no_rear'):
    ra.dump = save
    ra.pilot(mode)
else:
    pose101.activate()
    idx = p.read(D/'inputs.json')
    states = p.read(J/idx['case']/'rollout.json')['states']
    sc = world.Scene()
    class Recorder(serve.Agent):
        def __init__(self):
            super().__init__()
            assert list(self.cams)==ra.order
            self.st = probe.install(self.model.module)
            self.out = []
            self.counts = []
            self.layers = [z for z in self.model.module.modules() if type(z).__name__=='SpatialCrossAttention']
            assert self.layers
            for z in self.layers:
                z.register_forward_pre_hook(ra.hook(False,self.counts),with_kwargs=True)
        def run(self,q):
            self.st.clear()
            self.st.update(keep=.35,active=.35)
            self.counts.clear()
            out = super().run(q)
            assert len(self.counts)==len(self.layers) and all(f and b for f,b,_ in self.counts)
            i=q['raw']
            assert i==len(self.out)*5 and out['bgr_sha256']==idx['frames'][i//5]['variants']['clean']['bgr']
            row=probe.analyze(sc,states[i],out,self.st)
            self.out.append(dict(row, visibility=list(self.counts)))
            if len(self.out)==20:
                save(HERE/'rear_clean.json',dict(arm='clean',source=p.sha(D/'inputs.json'),
                   code=p.sha(D/'rear_attention.py'),checkpoint=serve.WEIGHT,steps=self.out,closed_loop=False))
            return out
    serve.Agent = Recorder
    serve.main()
