"""Extract only matched OmniRe rigid nodes on the host, once. No export to workstation."""
from pathlib import Path
import hashlib, sys, os, json, shutil
import numpy as np
H=Path(__file__).resolve().parent
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
D=N/'probe_v3'
OMNI='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'
PLAN='9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66'
BIND='6420e8c5998704185c120fc01af93917548aae53dcd20c865f1b01228d358f50'
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fd:
        for x in iter(lambda:fd.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def read(f):return json.loads(f.read_bytes())
def seal(f,x):
    b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if f.exists():assert b==f.read_bytes()
    else:f.write_bytes(b)
def main():
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
    assert min(shutil.disk_usage(p).free for p in ('/',N))>10**10
    ck=N.parent/'s1_registration_20261227/omni/cache/full_040000.pt'
    assert sha(ck)==OMNI
    model=torch.load(str(ck),mmap=True,map_location='cpu',weights_only=False)
    cfg=model['config']
    assert model['model']['step']==40000 and not cfg['trainer']['render']['antialiased']
    assert cfg['data']['pixel_source']['test_image_stride']==0
    layers=model['model']['models']
    a=layers['Affine']
    assert all(not v.count_nonzero() for k,v in a.items() if k!='decoder.2.bias')
    aff=a['decoder.2.bias'].numpy().reshape(3,4)+np.eye(3,4,dtype='f')
    n=layers['RigidNodes']
    r=H.parent/'s1_robust_20261230/edit_plan.json'
    assert sha(r)==BIND and read(r)['bindings']['omni']==OMNI
    match={v['actor']:v['omni_rigid_node'] for v in read(r)['requests']}
    assert len(match)==len(set(match.values()))==14
    files={}
    for tag in sorted({x['actor'] for x in read(N/'cohort/keys.json') if x['group'].startswith('left_')}):
        i=match[tag]
        ids=(n['points_ids'].numpy().ravel()==i)
        data={k:n[k].numpy()[ids] for k in n if k.startswith('_')}
        for k in ['instances_trans','instances_quats','instances_fv']:data[k]=n[k].numpy()[:,i]
        f=D/(tag+'.npz')
        if f.exists():
            with np.load(f,allow_pickle=False) as old:
                for k,v in data.items():assert np.array_equal(v,old[k])
        else:np.savez(f,**data)
        files[tag]=dict(node=i,points=int(ids.sum()),sha=sha(f))
        print(tag,files[tag])
    seal(H/'binding.json',dict(nodes=files,model=OMNI,aff=aff.tolist(),binding=BIND,extract=sha(Path(__file__))))
if __name__=='__main__':main()
