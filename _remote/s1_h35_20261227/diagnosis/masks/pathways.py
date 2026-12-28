"""CPU reconstruction of the *training* mask and depth path. See audit.py."""
from timeline import *
import torch,cv2
torch.set_num_threads(1);cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation,Slerp
from PIL import Image
from importlib.util import spec_from_file_location,module_from_spec
def module(path):
    spec=spec_from_file_location(path.stem,path)
    obj=module_from_spec(spec)
    sys.modules[spec.name]=obj
    spec.loader.exec_module(obj)
    return obj
paper=module(D/'engine/utils/paper_losses.py')
hybrid=module(D/'engine/utils/hybrid30k_losses.py')
historical=module(D/'engine/utils/paper_masks.py')
lens=module(HR/'native_rgb.py').get_physical_valid(CAM['R']).numpy().astype('i').reshape(320,2,480,2).sum((1,3))
depth_eps=1e-5
rows={(r['raw'],codes[r['camera']]):r for r in read(S/'views.json') if r['raw']%5!=4}
dz=read(S/'offsets.json')['dz_m']
shape=(320,480)
size=int(np.prod(shape))
assert cfg['depth_blend_mode']==0 and cfg['editable_arm']=='G1'
assert (cfg['lambda_identity'],cfg['editable_identity_ramp_end'],cfg['hybrid_lambda_dynamic_opacity'],cfg['paper_lambda_depth'],cfg['lidar_decay'])==(.1,2000,100,.1,1)
def loadcache():
    p=LR/'training_confidence.pt'
    assert sha(p)==read(p.with_name('confidence_receipt.json'))['map_sha256']
    t=torch.load(p,map_location='cpu',weights_only=False)
    assert set(t)=={f'{i:03}/'+CAM[c] for i,c in rows}
    return t
from functools import lru_cache
@lru_cache(maxsize=4)
def anno(i):
    assert i%5!=4
    info=read(S/f'observations/observations/{i:03}.json')
    boxes={b['track']:b for b in info['boxes']}
    return np.asarray(info['ego_world']).reshape(4,4),{a:boxes[roster[str(a)]] for a in actors if roster[str(a)] in boxes},info['timestamp_micros']
def obb(i,a,c):
    ego,boxes,t=anno(i);b=boxes[a]
    m=np.array(b['world_from_actor']).reshape(4,4);half=np.array(b['dimensions'])/2
    if c=='R' and i<198:
        # Never fetch a held-out object pose. Use next training box for the time-of-exposure probe.
        j=i+1+int((i+1)%5==4)
        _,nxt,t2=anno(j)
        if a in nxt:
            n=np.array(nxt[a]['world_from_actor']).reshape(4,4)
            n[2,3]+=dz[i]-dz[j]
            u=np.clip((rows[i,c]['timestamp_s']-t*1.e-6)/((t2-t)*1.e-6),0,1)
            m[:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([m[:3,:3],n[:3,:3]])))([u]).as_matrix()[0]
            m[:3,3]=(1-u)*m[:3,3]+u*n[:3,3]
    return m,half
def readframe(i):
    assert i%5!=4
    ego,boxes,t=anno(i)
    assert np.allclose(ego,np.loadtxt(IN/f'pose/{65000+i:07}.txt'),rtol=0,atol=1e-8)
    raw=np.fromfile(IN/f'velodyne/{65000+i:07}.bin',dtype='f').reshape(-1,6)[:,:3]
    co=raw@ego[:3,:3].T+ego[:3,3]
    from scipy.spatial import cKDTree
    tree=cKDTree(co)
    own=np.zeros(len(co),np.int16)
    moved=co.copy()
    for a,b in boxes.items():
        m,h=obb(i,a,'F')
        ids=np.asarray(tree.query_ball_point(m[:3,3],np.linalg.norm(h)),dtype='i')
        local=(co[ids]-m[:3,3])@m[:3,:3]
        use=(np.abs(local)<=h).all(1)
        ids=ids[use]
        m_r,_=obb(i,a,'R')
        moved[ids]=local[use]@m_r[:3,:3].T+m_r[:3,3]
        own[ids]=np.where(own[ids]==0,a,-1)
    return raw,co,moved,own
def project(x,k,tr):
    pc=x@tr[:3,:3].T+tr[:3,3]
    z=pc[:,2];uv=(pc@k.T)[:,:2]/np.maximum(z[:,None],1e-12)
    valid=(z>.5)&(z<80)&(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320)
    xy=uv[valid].astype(int);ids=xy[:,1]*480+xy[:,0]
    source=np.flatnonzero(valid)
    # z-buffer all returns including all other objects to reject occluded surfaces.
    order=np.lexsort((z[source],ids))
    keep=order[np.r_[True,np.diff(ids[order])!=0]]
    return source[keep],ids[keep],z[source[keep]],(ids,z[valid])
def loadview(i,c,cache,points):
    raw,co,moved,own=points
    r=rows[i,c]
    if c=='F':
        name=f'{65000+i:07}'
        path=IN/'dynamic_masks/dynamic_mask_0'/f'{name}.png'
        md=historical._read_mask(str(path),480,320)[0].numpy()>0
        shadow=IN/'dynamic_masks/shadow_mask_0'/f'{name}.png'
        if shadow.exists():md|=historical._read_mask(str(shadow),480,320)[0].numpy()>0
        with np.load(D/f'cache/camera_{i:03}.npz') as f:labels=f['labels'];dep=f['depth'][0]
        valid=np.ones(shape,bool)
        source=labels;semveh=md;sub=np.full(shape,4,'B')
        rec={k:np.fromstring(v,sep=' ') for k,v in (line.split(':',1) for line in (IN/f'calib/{name}.txt').read_text().splitlines())}
        tr=np.eye(4);tr[:3]=rec['Tr_velo_to_cam_0'].reshape(3,4)
        k=rec['P0'].reshape(3,4)[:,:3].copy();k[:2]/=4
        idx,xy,z,allz=project(raw,k,tr)
        # Reproduce original last-return assignment; do not replace with a z-buffer.
        scratch=np.zeros(size,'f');scratch[allz[0]]=allz[1]*scale
        compare=(dep>.5*scale)&(dep<80*scale)
        assert np.array_equal(scratch.reshape(shape)[compare],dep[compare]),i
        world2cam=tr@np.linalg.inv(anno(i)[0])
    else:
        assert c=='R' and Path(r['depth']).parent==MV/'data/lidar_fast'
        for key in ('depth','instance','semantic','valid'):
            assert sha(Path(r[key]))==r['input_sha256'][key]
        with Image.open(r['valid']) as im:valid=np.asarray(im)>0
        with Image.open(r['instance']) as im:source=np.asarray(im)
        sem=np.load(r['semantic'])
        semveh=np.isin(sem,(13,14,15,16,17,18))
        with np.load(r['depth']) as pack:optical_z=pack['depth'].astype('f')
        valid&=(np.isin(source,actors)&semveh)|((source==0)&(sem<=10))
        labels=np.where(valid,source,255).astype('B')
        md=np.isin(labels,actors)
        dep=np.where(valid,optical_z*scale,0)
        sub=lens
        k=np.array(r['K'])
        world2cam=np.linalg.inv(r['T_source_world_from_camera'])
        idx,xy,z,_=project(moved,k,world2cam)
    cached=cache[f'{i:03}/'+CAM[c]]
    measured=(dep>.5*scale)&(dep<80*scale)
    assert np.array_equal(measured,cached['measured'].numpy()),(i,c,'depth',int(np.count_nonzero(measured!=cached['measured'].numpy())))
    # Owner cache equals .25 + .75 * matching neighbors in 5x5 on known classes.
    owner=np.zeros(shape,'f')
    classes=[a for a in np.unique(labels) if a in [0]+actors]
    cores=np.zeros(shape,'B')
    ncore=0
    for a in classes:
        mask=(labels==a).astype('B')
        count=cv2.boxFilter(mask,cv2.CV_32F,(5,5),normalize=False,borderType=cv2.BORDER_CONSTANT)
        owner+=mask*(.25+.75*(count/25))
        if a:
            core=cv2.erode(mask,np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=1)>0
            if core.sum()>=8:
                ncore+=1
                cores[core]=a
    assert np.allclose(owner,cached['owner'].numpy(),rtol=0,atol=1.e-6),(i,c,'owner',np.max(np.abs(owner-cached['owner'].numpy())))
    return dict(labels=labels,md=md,valid=valid,source=source,semveh=semveh,dep=dep,sub=sub,cores=cores,ncore=ncore,owner=owner,
                geometry=cached['geometry'].numpy(),k=k,w2c=world2cam,xy=xy,z=z,ids=own[idx],source_idx=idx)
if __name__=='__main__':
    cache=loadcache()
    for i in (40,45,53,70,75,80,85):
        points=readframe(i)
        a=18 if i<60 else 4
        for c in 'FR':
            v=loadview(i,c,cache,points);lab=v['labels']==a
            xy=v['xy'][v['ids']==a]
            print(i,c,'source,gt,md,core,depth',np.sum(v['source']==a),lab.sum(),np.sum(lab&v['md']),np.sum(v['cores']==a),np.sum(lab&(v['dep']>0)),
                  'rays,total/match/md/dep',len(xy),lab.flat[xy].sum(),v['md'].flat[xy].sum(),np.sum(v['dep'].flat[xy]>0))

