"""Numerical checks of CPU inference kernels and fixed-history replay; no GPU needed."""
import json,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from model import V,sha,torch_daf,sdpa,WEIGHTS_SHA

def kernels():
    torch.manual_seed(0)
    # Compare against the explicit CUDA bilinear rule, including edge/out-of-FOV samples.
    shapes=torch.tensor([[[2,4],[1,2]],[[3,3],[2,2]]])
    offsets=torch.tensor([[0,8],[10,19]])
    col=torch.randn(1,23,8)
    points=torch.rand(1,4,7,2,2)
    points[0,0,:,0,0]=torch.tensor([-.5,0.,.01,.5,.99,1.,2.])
    weights=torch.rand(1,4,7,2,2,4)
    expected=np.zeros((4,8),float)
    for a,p,c,l in np.ndindex((4,7,2,2)):
        x,y=points[0,a,p,c].tolist()
        if not (0<x<1 and 0<y<1): continue
        h,w=shapes[c,l].tolist()
        u,v=x*w-.5,y*h-.5
        for du,dv in np.ndindex((2,2)):
            i,j=math.floor(u)+du,math.floor(v)+dv
            if not (0<=i<w and 0<=j<h): continue
            q=(1-abs(u-i))*(1-abs(v-j))
            expected[a]+=q*col[0,int(offsets[c,l])+j*w+i].double().numpy()*np.repeat(weights[0,a,p,c,l].numpy(),2)
    dae=float(np.abs(expected-torch_daf(col,shapes,offsets,points,weights)[0].numpy()).max())
    assert dae<1.e-5
    q=torch.randn(2,4,3,8)
    kv=torch.randn(2,6,2,3,8)
    da=[]
    for mask in (None,torch.rand(2,6)>.4):
        if mask is not None: mask[:,0]=True
        ref=torch.einsum('bnhd,bshd->bhns',q.double(),kv[:,:,0].double())/math.sqrt(q.size(-1))
        if mask is not None: ref.masked_fill_(~mask[:,None,None,:],-torch.inf)
        expected=torch.einsum('bhns,bshd->bnhd',ref.softmax(-1),kv[:,:,1].double())
        got=sdpa(SimpleNamespace(training=False,softmax_scale=None),q,kv,key_padding_mask=mask)[0]
        da.append(float((expected-got).abs().max()))
    assert max(da)<1.e-5
    return dict(daf_max_abs=dae,sdpa_max_abs=da,reference='explicit bilinear and double dot-product softmax, CPU only')

def replay(variant):
    file=V/('cpu_'+variant+'.json')
    data=json.loads(file.read_bytes())
    steps=data['steps']
    assert data['complete'] and data['n_finite_states']==1324 and data['weights_sha256']==WEIGHTS_SHA
    assert [r['raw'] for r in steps]==list(range(0,76 if variant=='nine' else 96,5))
    expected=json.loads((V.parent/'inputs.json').read_bytes())['frames']
    assert data['inputs_sha256']==sha(V.parent/'inputs.json')
    # Post hoc diagnostic using world positions only, never imported by adapter.py.
    truth=json.loads((V.parent.parent/'trackwhy/audit.json').read_bytes())['cases']['diff115/L1']['steps']
    rows=[]
    for step,w,f in zip(steps,truth,expected):
        assert w['raw']==f['raw']==step['raw']
        assert step['bgr_sha256']==f['variants'][variant]['bgr']
        assert np.isfinite(np.array(step['plan'])).all() and len(step['plan'])==6
        assert len(step['tracks'])==300
        best=min((item for item in step['tracks'] if item['label']==0),key=lambda item:math.dist(w['xy'],item['box'][:2]))
        delta=math.dist(w['xy'],best['box'][:2])
        rows.append(dict(raw=w['raw'],id=best['id'],score=best['score'],center_error_m=delta,
                         a17_xy_m=w['xy'],predicted_xy_m=best['box'][:2],plan0=step['plan'][0],
                         bgr=step['bgr_sha256']))
    return dict(sha256=sha(file),rss_MiB=data['rss_MiB'],wall_s=data['wall_forward_s'],
                projection_max_abs_px=max(r['projection_check_px'] for r in steps),
                winner_rule='nearest class-0 center in published top 300, no score cutoff',steps=rows)

if __name__=='__main__':
    output=dict(kernels=kernels(),cpu_actual=replay('actual'),gpu_runs=0)
    if '--nine' in sys.argv:
        output['cpu_nine']=replay('nine')
        actual,nine=[json.loads((V/('cpu_'+key+'.json')).read_bytes())['steps'] for key in ('actual','nine')]
        assert [r['bgr_sha256'] for r in actual[:15]]==[r['bgr_sha256'] for r in nine[:15]]
        assert actual[15]['bgr_sha256'] != nine[15]['bgr_sha256']
        output['cold_replay_identical_outputs_first_15']=actual[:15]==nine[:15]
    out=V/'cpu_receipt.json'
    out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(output['kernels'],len(output['cpu_actual']['steps']),output.get('cold_replay_identical_outputs_first_15'))
    print(sha(out))
