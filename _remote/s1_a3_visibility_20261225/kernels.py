"""Read only the frozen a3 parameters on the instance. No changes to optimizer or weights."""
from anchor import *
import torch,numpy as np,gzip
def main():
    pin()
    with gzip.open(FILE,'rb') as f:a=torch.load(f,map_location='cpu',weights_only=False)
    d=a['dynamic'];ids=d[18];sel=(ids==4)
    assert 0<int(sel.sum())<len(ids)
    result=dict(ids=torch.where(sel)[0].numpy(),xyz=d[1][sel].numpy(),sigma=d[4][sel].exp().numpy(),
        quat=d[5][sel].numpy(),opacity=d[6][sel].sigmoid().numpy().reshape(-1))
    result.update({k:v.numpy() for k,v in a['bank'].items()})
    np.savez(H/'local_a3.npz',**result)
    scale=np.linalg.norm(np.loadtxt(ROOT/'runtime/inputs/transform_matrix.txt')[:3,0])
    print('a3',len(result['xyz']),len(ids),'half',result['half_dims'][2]/scale)
    for k in ['xyz','sigma','opacity']:
        x=result[k]/(1 if k=='opacity' else scale)
        print(k,np.percentile(x,[0,50,90,99,100],axis=0))
    print('opacity_mass',sum(result['opacity']>.01))
if __name__=='__main__':main()
