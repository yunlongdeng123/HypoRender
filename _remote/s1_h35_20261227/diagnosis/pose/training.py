"""Inspect actual training time assignments, as distinct from physical eval and per-column LiDAR labels."""
from pathlib import Path
import sys,json,os
import numpy as np
D=Path(__file__).resolve().parent;B=D.parents[1]
sys.path.insert(0,str(B/'coord/vehicle_depth'))
from audit import b,sha,read,output
def main(step):
    assert step in b.FORMAL
    views={(r['raw'],r['camera']):r for r in read(b.VIEWS)}
    plan=b.J/'coord/trials/z1/job'
    phases=[(2000,plan/'formal_R'),(5000,plan/'formal_SH')]
    phases.extend((i,b.J/'scale_z'/str(i)/'run') for i in b.FORMAL if i<=step)
    by_camera={name:[] for name in b.CAM}
    checks={};expected=1
    for stop,root in phases:
        path=root/'steps.jsonl'
        checks[stop]=sha(path)
        with path.open('r') as f:
            for line in f:
                v=json.loads(line);raw=v['raw'];cam=v['camera_name'];ref=views[raw,cam]
                assert raw%5!=4 and v['step']==expected,(expected,v['step'],path)
                expected+=1
                model=v['pose_timestamp'];exposure=ref['model_timestamp'];nominal=(raw-99)*.02
                assert abs(model-(nominal if cam=='CAM_FRONT' else exposure))<1.e-8
                by_camera[cam].append([(model-nominal)*5000,(model-exposure)*5000,v['time_shift'] is not None])
        assert expected==stop+1
    out={}
    for c,rows in by_camera.items():
        arr=np.asarray(rows)
        out[c]=dict(n=len(rows),model_relative_raw_ms=np.quantile(arr[:,0],[0,.5,1]).tolist(),
             train_minus_physical_time_ms=np.quantile(arr[:,1],[0,.5,1]).tolist(),time_shift_sampler_calls=int(arr[:,2].sum()))
    path=b.R/'base_code/editable_models.py'
    src=path.read_text().split('def editable_raster_state(self,cam,pipe,other,mask,time_shift):',1)[1].split('def shape_regularizers',1)[0]
    assert 'p,q,av=self.bank.pose_for(cam)' in src and 'time_shift' not in src
    print(out)
    output(D/f'training_{step}.json',dict(script=sha(__file__),views=b.PINS[b.VIEWS],source=sha(path),stages=checks,through=step,cameras=out,
       notes=['Raw and exposure are the time arguments in S1 normalization (0.02 model units per nominal 100 ms). Observed values cover every formal update through this stage. Percentiles [0,50,100].',
          'The sampler time_shift field is logged separately. The rigid actor forward uses pose_for(cam) without passing time_shift. The original TRAIN front time is raw; physical EVAL uses model_timestamp from the per-camera physical view. Actor pose and actual sensor readout are distinct.']))
if __name__=='__main__':main(int(sys.argv[1]))
