"""960 physical rendering, applying only the heads fitted on 480 training views."""
from fixed import *
import native_eval as n
import cv2
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES']=''
VIS=A.parent/'scene065_consistency_20261221/omni/visual.py'
assert sha(VIS)=='6b7f82f6e29d28457c50bc97a3d67d919ff29429c0e4d4e9d65ccd2f9ee42aad'
vis=mod('cpu_visual',VIS)
import torch
torch.set_num_threads(2)
def calibrated(row,x,t,grid,heads):
    k=np.asarray(row['K'],float)
    row=dict(row,K=np.diag([2.,2.,1.])@k)
    r=heads[CAMS.index(row['camera'])]
    # Chunk the direction lookup to bound memory on the no-card instance.
    out=np.empty_like(x,dtype='d')
    for j in range(0,len(t),64):
        y,u=np.indices(t[j:j+64].shape)
        idx,w=n.cap.design(row,u.ravel(),y.ravel()+j)
        diff=np.einsum('nh,nhd->nd',w,grid[idx]).reshape(y.shape+(3,))
        out[j:j+64]=(x[j:j+64]+t[j:j+64,:,None]*diff-.5)@r[:3]+r[3]+.5
    assert np.isfinite(out).all()
    return n.to8(out)
@torch.inference_mode()
def lp(model,images,valid):
    pixels=np.stack(images)
    pixels[:,~valid]=128
    t=torch.from_numpy(pixels).permute(0,3,1,2).float().div_(127.5).sub_(1)
    values=model(t[:1],t[1:]).flatten().tolist()
    assert len(values)==len(images)-1 and np.isfinite(values).all()
    return values
def prepare(root,sha0):
    app=root/'15k/appearance'
    q=read(app/'fit.json')
    assert q['checkpoint']==sha0 and tuple(q['training'])==n.cap.TRAIN
    assert q['models']['supported']==sha(app/'supported.npz')
    with np.load(app/'supported.npz') as f:
        return f['grid'],f['response']
def run():
    labels=['D15','H15']
    checkpoints=[REFERENCE,read(G/'15k/job/complete.json')['sha256']]
    params=[prepare(root,h) for root,h in zip((SCALE,G),checkpoints)]
    proofs=[n.validate(n.ROOT/k,k,h) for k,h in zip(labels,checkpoints)]
    v=n.cap.views()
    net=vis.network()
    records=[];objects=[]
    for i in n.cap.HELD:
        for c in CAMS:
            row=v[i,c];gt,valid=n.gt_for(row)
            raw=[];color=[];links={}
            for label,(grid,heads),d in zip(labels,params,proofs):
                folder=n.ROOT/label
                stem=f'{i:03}_{c}'
                payload=(folder/(stem+'.npz')).read_bytes()
                assert hashlib.sha256(payload).hexdigest()==d['files'][stem+'.npz']['sha']
                x,t=n.decoded(payload)
                raw.append(n.to8(x))
                color.append(calibrated(row,x,t,grid,heads))
                dst=folder/'corrected'/(stem+'.png')
                dst.parent.mkdir(exist_ok=True)
                if not dst.is_file():
                    assert cv2.imwrite(str(dst),color[-1][:,:,::-1])
                assert np.array_equal(cv2.imread(str(dst),1)[:,:,::-1],color[-1])
                links[label]=sha(dst)
            unit,small=n.measure(row,gt,valid,color)
            values=lp(net,[gt,*raw,*color],valid)
            records.append(dict(unit,lpips_raw=values[:2],lpips=values[2:],hashes=links))
            objects.extend(small)
        if len(records)%15==0:print(i,len(records),flush=True)
    assert (len(records),len(objects))==(117,44)
    summaries=n.summarize(records,objects)
    for c in ('all',*CAMS):
        q=[r for r in records if c=='all' or c==r['camera']]
        for metric in ('lpips','lpips_raw'):summaries[c][metric]=n.paired(q,metric)
    save(A/'records/hires_color.json',dict(views=records,objects=objects,summary=summaries,
        labels=labels,checkpoints=checkpoints,source=sha(__file__),kernel=sha(VIS),
        weights=vis.WEIGHTS,lpips='Alex v0.1 with common invalid pixels set to 128. Other measures use the original physical masks.',
        fit='Same 480-grid fit per model from 160 training times only. Apply to full 960 directions.'))
    print(summaries['all']['lpips'])
if __name__=='__main__':run()

