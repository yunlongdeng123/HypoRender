"""Numerical backend comparison on identical archived RGB and history."""
from layers import *
from sdvalid.collect import archived
import world as w
if __name__=='__main__':
    out=Path(sys.argv[3]);out.mkdir()
    p=runtime.Policy('sd',sys.argv[1])
    if p.device=='cpu':
        torch.set_num_threads(6)
    rows=archived(w.Scene(),'base')
    prior=json.loads((J/'work/sd_live_native/base/rollout.json').read_bytes())['states']
    tests=[]
    for i,frame in enumerate(rows):
        x,r=p.sd.parse(frame,'base',rows[0],p.rear)
        ref=prior[frame['raw']]
        assert ref['sparsedrive']['image_tensor_sha256']==r['image_tensor_sha256']
        y=infer(p,x,r)
        delta=np.array(y['plan'])-ref['plan']
        tests.append(dict(raw=frame['raw'],ade=float(np.linalg.norm(delta,axis=-1).mean()),
                 first_fwd=delta[0,1],right_1s=delta[1,0],elapsed=y['seconds'],image=y['image']))
        print(tests[-1],flush=True)
        save(out/'steps.json',tests)
    save(out/'done.json',dict(weight=p.weight,device=p.device,steps=tests))
