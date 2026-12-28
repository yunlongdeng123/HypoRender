"""CPU-only scene inputs shared by the UID selector and the disjoint ray analysis."""
from pathlib import Path
import os,json,sys,time,re,gzip,hashlib,ast,types,gc
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
from types import SimpleNamespace
from textwrap import dedent
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]
Q=B.parent
W=Path('/root/autodl-tmp/_wsjob')
J=W/B.name
S=J/'coord/scene'
G=J/'coord/guard'
R0=W/'s1_surface_20261226/D/runtime'
R1=J/'coord/D/runtime'
N=W/'s1_nearfield_20261227'
TRAIN=[i for i in range(199) if i%5!=4]
OLD=R0.parent/'job/formal_R/complete_002000.pt'
Z1=J/'coord/trials/z1/job/formal_R/complete_002000.pt'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(4<<20),b''):h.update(part)
    return h.hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(p,record):
    p=Path(p)
    assert (G in p.parents or HERE in p.parents) and p.resolve()==p
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with tmp.open('x') as f:json.dump(record,f,indent=1,allow_nan=False);f.write('\n')
    os.replace(tmp,p)
def checked_label(name):
    assert re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}',name)
    assert G.resolve()==G and (G/name).resolve()==G/name
    return G/name
def source_functions(path,funcs,ns):
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in funcs]
    assert len(nodes)==len(funcs)
    exec(compile(ast.Module(nodes,[]),str(path),'exec'),ns)
def metadata(runtime):
    assert runtime in (R0,R1)
    cfg=read(runtime/'config_C.json')
    selection=read(cfg['capture_box_receipt'])
    assert sha(cfg['capture_box_mask'])==selection['native_mask_sha256']
    assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
    assert sha(runtime/'inputs/points3d.ply')==selection['reference_static_sha256']
    assert cfg['sgcm_dr_m']==.5 and cfg['densification_interval']==100 and cfg['densify_until_iter']==15000
    return cfg,selection
T=np.loadtxt(R0/'inputs/transform_matrix.txt')
inv=np.linalg.inv(T)
world=lambda x:x@inv[:3,:3].T+inv[:3,3]
off=read(S/'offsets.json')
assert off['source']==sha(B/'clone/space.json') and off['train_raw']==TRAIN
assert sha(R0/'inputs/transform_matrix.txt')==off['transform_sha256']==sha(R1/'inputs/transform_matrix.txt')
dz=np.asarray(off['dz_m'])
assert np.allclose(dz[TRAIN],[-read(B/'clone/space.json')['offset_m'][str(i)] for i in TRAIN],rtol=0,atol=0)
def native_rows(runtime,points,raw,remove):
    # Original PLY rows remain the stable identity across coordinate systems,
    # including XYZ duplicates. No fuzzy nearest mapping used to name sources.
    cfg,selection=metadata(runtime)
    if runtime==R1:
        assert sha(S/'seed_rows.npz')==selection['seed_rows_sha256']
        with np.load(S/'seed_rows.npz') as z:
            native,kept=z['native'],z['kept']
            row=np.flatnonzero(native)
            assert np.array_equal(z['uid'][row],np.arange(len(row)))
            assert np.array_equal(z['raw'],raw)
            assert np.array_equal(kept[row],~remove[:len(row)])
            sup=z['road_ids']
    else:
        assert runtime==R0
        ns=dict(np=np,cKDTree=cKDTree,Path=Path,Rotation=Rotation,SimpleNamespace=SimpleNamespace,cfg=cfg,T=T,train=TRAIN,shift=dz,scale=np.linalg.norm(T[:3,0]),
                obs=[read(Path(cfg['editable_observations'])/f'observations/{i:03d}.json') if i in TRAIN else None for i in range(199)],
                roster=read(R0/'evidence/actor_roster.json'))
        source_functions(B/'clone/entrances.py',{'bank','loadply','model'},ns)
        src=(R0/'base_code/editable_models.py').read_text()
        exec(dedent(src[src.index('    def reject_static('):src.index('    def regularization(')]),ns)
        dynamic=np.concatenate([ns['loadply'](p)[0] for p in sorted((R0/'inputs').glob('points3d_dynamic_*.ply'))])
        native=cKDTree(dynamic).query(points,k=1,distance_upper_bound=.10,workers=1)[0]>=.10
        native[native]=~ns['reject_static'](ns['bank'](0),ns['model'](points[native]))
        row=np.flatnonzero(native)
        old=Path(cfg['capture_box_mask']).parent
        assert sha(old/'capture_row_mask.npz')==read(old/'capture_boxes.json')['mask_sha256']
        with np.load(old/'capture_row_mask.npz') as z:assert np.array_equal(z['removed'][row],remove[:len(row)])
        sup=np.asarray(read(R0/'evidence/road_initialization_latest.json')['road_ids'])
    assert len(row)==selection['ordinary_before']
    return row,sup

def identity(runtime):
    cfg,selection=metadata(runtime)
    with np.load(cfg['capture_box_mask']) as z:
        start=z['xyz_model'];remove=z['remove']
    pt=world(start);eligible=~remove
    assert digest(np.flatnonzero(eligible).astype('<i8'))==selection['kept_lineage_i64_sha256']
    dims=selection['ordinary_before']
    load=dict(np=np,train=TRAIN)
    source_functions(B/'clone/entrances.py',{'loadply'},load)
    xyz,raw=load['loadply'](runtime/'inputs/points3d.ply')
    row,sup=native_rows(runtime,xyz,raw,remove)
    model=xyz[row]@T[:3,:3].T+T[:3,3]
    assert np.max(abs(model-start[:dims]))<1e-6
    origin=np.full(len(pt),-1,int)
    origin[:dims]=row
    time0=np.full(len(pt),-1,int)
    time0[:dims]=raw[row]
    with np.load(runtime/'cache/road_map.npz') as z:
        assert np.array_equal(z['xyz'][sup],start[dims:])
        time0[dims:]=z['source_raw'][sup]
    assert np.all(np.isin(time0,TRAIN))
    assert not remove[dims:].any() and np.count_nonzero(eligible[:dims])==selection['ordinary_after']
    return dict(pt=pt,raw=time0,row=origin,supplement_id=sup,eligible=eligible,dims=dims,points=xyz)
def road_flags(runtime,d):
    import cv2
    cv2.setNumThreads(1)
    cfg,_=metadata(runtime)
    pt,raw,rows,xyz=[d[k] for k in ('pt','raw','row','points')]
    use=(rows>=0)&d['eligible']
    idx=np.flatnonzero(use)
    dist=cKDTree(xyz).query(pt[idx],k=2,workers=1)[0]
    assert dist[:,0].max()<1e-4
    # Keep the conservative source-ambiguity screen even when row IDs are available.
    unique=np.zeros(len(pt),bool);unique[idx]=dist[:,1]>1e-4
    core=np.zeros_like(unique);pole=np.zeros_like(unique);edge=np.zeros(len(pt),int)
    assert read(OLD.parent/'loaded_protocol.json')['train_raws']==TRAIN
    for view in read(cfg['front3_views']):
        t=view['raw']
        if t not in TRAIN:continue
        # Native loaded_protocol has all 160 training times. Legacy view.train omitted another 20.
        assert sha(view['semantic'])==view['input_sha256']['semantic']
        assert sha(view['valid'])==view['input_sha256']['valid']
        sem=np.load(view['semantic']);valid=cv2.imread(view['valid'],0)>0
        road=cv2.erode((sem==0).astype('B'),np.ones((9,9),'B'))>0
        ids=np.flatnonzero(use&(raw==t))
        pose=np.array(view['T_source_world_from_camera'])
        uvz=((pt[ids]-pose[:3,3])@pose[:3,:3])@np.asarray(view['K']).T
        x,y=np.floor(uvz[:,:2]/np.maximum(uvz[:,2:],1e-6)+.5).astype(int).T
        good=(uvz[:,2]>.2)&(x>=0)&(x<480)&(y>=0)&(y<320)
        x,y,ids=x[good],y[good],ids[good]
        take=valid[y,x];x,y,ids=x[take],y[take],ids[take]
        pole[ids]|=np.isin(sem[y,x],[5,6,7])
        ed=np.minimum.reduce([x+1,480-x,y+1,320-y]);better=ed>edge[ids]
        ids=ids[better];edge[ids]=ed[better];core[ids]=road[y[better],x[better]]
    if runtime==R0:
        with np.load(J/'clone/seeds.npz') as z:
            assert np.array_equal(idx,z['ids'])
            assert np.array_equal(unique[idx],z['unique'])
            assert np.array_equal(raw[unique],z['raw'][z['unique']])
            # Resolve exact original rows for duplicated XYZ, but use the same
            # source semantics on the training subset where the match is unique.
            assert np.array_equal(core[unique],z['road_core'][z['unique']])
            assert np.array_equal(pole[unique],z['pole'][z['unique']])
    assert not np.any(core[rows<0])
    return dict(core=core,pole=pole,unique=unique)
def checkpoint(path,step,method,runtime,extra=False):
    import torch
    assert not torch.cuda.is_initialized() and torch.get_num_threads()==1
    path=Path(path)
    assert path.is_file()
    m=read(path.with_suffix('.pt.json'))
    assert m['status']=='COMPLETE_STATE_SAVED' and m['step']==step and m['method']==method
    assert path.stat().st_size==m['bytes'] and sha(path)==m['sha256']
    with path.open('rb') as f:gzip_mode=f.read(2)==b'\x1f\x8b'
    with (gzip.open(path,'rb') if gzip_mode else path.open('rb')) as f:
        a=torch.load(f,map_location='cpu',weights_only=False)
    assert a['step']==step and a['method']==method and a['counters']['optimizer_updates']==step
    assert a['protocol_sha256']==sha(runtime/'protocol.json')
    for name,h in a['source_sha256'].items():assert sha(runtime/name)==h,name
    st=a['static']
    fields=dict(uid=a['unique_rows']['static']['uid'],lineage=st[14]['sgcm_lineage_v1']['lineage_ids'],xyz=st[1],sd=st[4],
                birth=a['local']['static']['birth'])
    if extra:fields.update(q=st[5],op=st[6][:,0])
    record={k:v.detach().numpy().copy() for k,v in fields.items()}
    record.update(step=step,digest=m['sha256'],method=method,smoke=bool(a['counters']['smoke']),
        next_uid=int(a['unique_rows']['static']['next_uid']),config_hash=a['config_hash'])
    del a,st,fields
    gc.collect()
    assert not torch.cuda.is_initialized()
    return record

if __name__=='__main__':
    for r in (R0,R1):
        d=identity(r)
        g=road_flags(r,d)
        print(r.name,'rebased',r==R1,{'ordinary':int((d['row']>=0).sum()),'core_unique_without_pole':int((g['core']&~g['pole']&g['unique']).sum())},flush=True)
