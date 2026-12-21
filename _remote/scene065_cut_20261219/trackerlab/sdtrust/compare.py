"""Compare independent histories including the original timestamp precision."""
from layers import *
import official
def run_all():
    dest=Path(sys.argv[3])
    dest.mkdir(exist_ok=False,parents=True)
    assert torch.cuda.mem_get_info()[0]>2900*2**20
    p=runtime.Policy('sd','cuda')
    torch.cuda.set_per_process_memory_fraction(1936*2**20/torch.cuda.get_device_properties(0).total_memory)
    f=real.frames(0)[:16];a={}
    def capture(name):
        def save_layer(mod,inp,y):
            if name=='planning':
                for key,o in zip(('motion','planning'),y):
                    a[key]=list(parts({k:v for k,v in o.items() if k in ('classification','prediction','status')}))
            elif name in ('detection','map'):
                a[name]=list(parts({k:v for k,v in y.items() if k in ('classification','prediction')}))
            else:a[name]=list(parts(y))
        return save_layer
    m=p.model;head=m.head
    hooks=[x.register_forward_hook(capture(name)) for name,x in [('backbone',m.img_backbone),('neck',m.img_neck),
          ('detection',head.det_head),('map',head.map_head),('planning',head.motion_plan_head)]]
    refs=[];rows=[];calls=0
    for stage in ['native','repeat','official','collated']:
        p.reset()
        for j,z in enumerate(f):
            a.clear()
            sample,r=(p.sd.parse if stage in ('native','repeat') else official.parse)(z,'real',f[0],p.rear)
            if stage=='collated':
                sample['timestamp']=torch.tensor(sample['img_metas']['timestamp'],dtype=torch.float64)
            ans=infer(p,sample,r);calls+=1
            tensors=dict(**norm(sample),**a,output=[torch.as_tensor(ans['plan'])])
            if stage=='native':
                refs.append(tensors)
                rows.append(dict(raw=z['raw'],plan=ans['plan'],estimated=ans['v_pred']))
            else:
                xy=np.asarray(ans['plan'])-rows[j]['plan']
                rows[j][stage]=dict(ade=np.linalg.norm(xy,axis=1).mean(),right_1s=xy[1,0],first=xy[0,1],
                    estimate_delta=ans['v_pred']-rows[j]['estimated'],layer={k:stats(refs[j][k],tensors[k]) for k in tensors})
            print(stage,z['raw'],calls,flush=True)
            save(dest/'progress.json',dict(calls=calls,stage=stage,raw=z['raw']))
    for handle in hooks:handle.remove()
    save(dest/'done.json',dict(calls=calls,weight=p.weight,rows=rows,code=sha(Path(__file__)),official=sha(D/'official.py'),
        reserved_mib=torch.cuda.max_memory_reserved()/2**20))
if __name__=='__main__':run_all()
