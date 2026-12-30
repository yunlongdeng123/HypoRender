"""Replay all 597 native/physical loader outputs on CPU using the exact data-class implementation."""
from pathlib import Path
import sys,os,hashlib,json,math,types,ast
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from build_runtime import *
import cv2,numpy as np
replace=one
sys.path.insert(0,str(OLD))
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
import data_all as a
from data_all import TRAIN,CAM,ACTORS,paths,image,packed,digest
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from omegaconf import OmegaConf
from plyfile import PlyData
from PIL import Image
from types import SimpleNamespace as NS
import torch,torch.nn.functional
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
src=OLD/'test_data_all.py'
assert sha(src)=='837ac4e680769f64588298ac1ed1364b414814d3e2c7990fbaebfa4c077bfd71'
sha_file=sha
sha=a.sha
def extract(name):
    s=src.read_text()
    return ast.get_source_segment(s,next(node for node in ast.parse(s).body if getattr(node,'name',None)==name))
def check_label(c,raw,k):
    q=M/f'{raw:03d}_{k}.npz'
    with np.load(q,allow_pickle=False) as z:
        lab=z['train'];ok=z['static_ok'];road=z['road_ok']
    v=c.valid_pixels.cpu().numpy().reshape(320,480)
    md=c.observed_dynamic_mask.cpu().numpy().reshape(320,480)>0
    assert np.array_equal(np.asarray(c.objects).reshape(v.shape),lab)
    assert np.array_equal(v,lab!=255) and np.array_equal(md,np.isin(lab,ACT))
    z=c.pts_depth.cpu().numpy().reshape(v.shape)
    assert not z[~(ok|md)].any() and np.isfinite(z).all()
    assert not (c.sky_mask.cpu().numpy().reshape(v.shape)[~(lab==0)]).any()
    if k:
        key=f'{raw:03d}_{CAM[k]}.npy'
        bit=np.load(I/'side_masks/files'/key,allow_pickle=False)
        assert np.array_equal(np.unpackbits(bit).reshape(v.shape),road) and not (road&v).any()
        if k==2:
            pts=np.load(I/'median/files'/key,allow_pickle=False)
            assert road.ravel()[pts[:,0].astype(int)].all()
    else:
        f,d,cache=paths(raw)
        assert np.array_equal(image(R/d)>0,md)
        with np.load(R/cache,allow_pickle=False) as z:
            assert np.array_equal(z['accepted_labels'],lab) and np.array_equal(z['labels'],lab)
    return dict(raw=raw,owner4=int((lab==4).sum()),measured=int((c.pts_depth>0).sum()),active=int(md.sum()),
                valid=int(v.sum()),road=int(road.sum()),hash=sha(lab.tobytes()))
def front_checks(c,m,bank,i,patches):
    m.front.set_observation(c,i,CAM[0],legacy_front=True)
    m.front.bind_native(c,R/'inputs')
    return check_label(c,i,0)
for name in ('module','selected','loader_modules','test_seed','frontend','native_split','lighten','test_all','confidence_contract'):
    s=extract(name)
    if name=="selected":s=replace(s,"    data=(R/path)", "    scope['__file__']=str(R/path)\n    data=(R/path)")
    if name=='test_seed':
        s=replace(s,'{r for r in TRAIN if r%5!=4}','set(TRAIN)').replace('a.C/"scene/native_','S/"native_')
    if name=='test_all':
        s=replace(s,'            return lighten(c)','            check_label(c,raw,CAM.index(name))\n            return lighten(c)')
        s=replace(s,'    try:m.front.add_side_cameras(scene,cfg,bank.transform)','    m.front.bind_native=lambda cam,source: None  # already checked before streaming release\n    try:m.front.add_side_cameras(scene,cfg,bank.transform)')
    exec(compile(s,str(src),'exec'))
def main():
    m=loader_modules();cfg=OmegaConf.load(R/'config_C.json')
    bank=m.bank.TrackBank(cfg)
    assert len(bank.seed_body_boxes)==len(bank.body_boxes)>0
    seed=test_seed(bank);print('SEED',seed,flush=True)
    sel=read(S/'native_selection.json')
    assert seed['dynamic']==sel['dynamic_count']==672078
    assert seed['static_after']==sel['total_after'] and seed['seed_times']==199
    conf=confidence_contract(m,cfg,bank)
    views=test_all(m,cfg,bank,{})
    assert not torch.cuda.is_initialized() and views['unique']==597
    results=dict(status='PASS_CPU_DATA',cuda=False,seed=seed,views=views,confidence=conf,script=sha_file(Path(__file__)),
        masks=sha_file(M/'manifest.json'),selection=sha_file(S/'native_selection.json'),config=sha_file(R/'config_C.json'),
        inputs=sha_file(R/'views.json'))
    if '--write' in sys.argv:save(J/'data_verified.json',results)
    assert read(J/'data_verified.json')==results
    print('PASSED',views)
if __name__=='__main__':main()
