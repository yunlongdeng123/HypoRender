"""CPU-only Z05 audit. No models, checkpoint reads, cache writes or updated labels.
Run with /root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu coord/roadcheck/check.py.
"""
from pathlib import Path
import sys,os,types,json,importlib.util,ast
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent
A=here.parent
B=A.parent
sys.path.insert(0,str(B.parent/'s1_d_hires_20261227'))
import depth_score as ds
sha,read=ds.digest,ds.data
J=ds.W/B.name
G=ds.grids(ds.load_meta())
road=A/'records/road.json'
dual=A/'records/dual_reference.json'
ref=read(road)
assert sha(road)=='c359660cc279d0a516b6604bc592d5c8b0c1e539b6994cc36ba00dd1424de4bd'
assert sha(dual)=='e0808b7f08890e299ea9833ebb2298b33e456d7866090084978e46de5197869f'
assert ref['source']==sha(B/'init_eval/road5.py') and ref['dependencies']['projection']==sha(ds.CHECK)
ds.METHODS=ref['labels']
paths=(J/'init_eval/D05',J/'coord/eval/Z05')
off=J/'coord/scene/offsets.json'
dz=np.array(read(off)['dz_m'])
assert sha(off)=='22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627'
assert np.array_equal(dz[4::5],(dz[3:198:5]+dz[5:199:5])*.5)
assert dz[30]==0
def bind(j):
    path=paths[j]
    rec=read(path/'manifest.json')
    assert sha(path/'manifest.json')==ref['manifests'][j] and rec['checkpoint']==ref['checkpoints'][j]
    assert rec['step']==5000 and rec['optimizer_updates']==0 and rec['status']=='PASS'
    assert rec['views_sha']==sha(ds.VIEWS)
    if j:
        assert rec['source']==sha(A/'readout_coord.py') and rec['reader_sha']==sha(B/'init_eval/capture.py')
        assert rec['plan']==sha(J/'coord/D/build.json')
    else:assert rec['source']==sha(B/'init_eval/capture.py')
    rt=Path(rec['runtime'])
    cfg=read(rt/'config_C.json')
    assert sha(rt/'config_C.json')==rec['config']
    assert cfg['front3_views_sha256']==sha(cfg['front3_views'])
    assert Path(cfg['front3_views'])==(J/'coord/scene/views.json' if j else ds.VIEWS)
    transform=path/'setup/transform_matrix.txt'
    probe=read(path/'setup/transform.json')
    assert probe['source']==sha(rt/'inputs/transform_matrix.txt') and probe['export']==sha(transform)
    assert probe['float32_equal'] and probe['max_abs']<1e-10
    T=np.loadtxt(transform)
    mod=rt/'base_code/front3_data.py'
    src=importlib.util.spec_from_file_location('physical',mod)
    module=importlib.util.module_from_spec(src)
    src.loader.exec_module(module)
    p=module.PhysicalViews(types.SimpleNamespace(**cfg),T,None)
    # Use exact CPU view transform function from this runtime.
    gfx=rt/'engine/utils/graphics_utils.py'
    tree=ast.parse(gfx.read_text())
    body=[fn for fn in tree.body if getattr(fn,'name',None)=='getWorld2View2']
    assert len(body)==1
    local={'np':np}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(gfx),'exec'),local)
    assert 'add_side_cameras(scene,args,bank.transform)' in (rt/'base_code/train_pair.py').read_text()
    assert 'return self.inner.physical_views.camera(raw,camera_name,supervision=False)' in (rt/'code/rendering.py').read_text()
    mapp=rt/'cache/road_map.npz'
    with np.load(mapp) as data:
        inv=np.linalg.inv(T)
        w=data['xyz']@inv[:3,:3].T+inv[:3,3]
        supports=data['views']
        assert np.all(data['source_raw']%5!=4)
    source=dict(manifest=ref['manifests'][j],checkpoint=rec['checkpoint'],views=sha(cfg['front3_views']),
        capture_row_lookup=rec['views_sha'],physical_loader=sha(mod),w2c=sha(gfx),transform=sha(transform),map=sha(mapp))
    return types.SimpleNamespace(idx=j,reader=p,T=T,rec=rec,src=source,pose=local['getWorld2View2'],root=path,world=w,tree=cKDTree(w[:,:2]),supports=supports)
arms=list(map(bind,[0,1]))
assert np.array_equal(arms[0].T.astype('f'),arms[1].T.astype('f'))
assert arms[0].src['physical_loader']==arms[1].src['physical_loader']
# Stub tensor wrapping and the GPU Camera constructor only. Keep physical camera intrinsics/extrinsics readout.
class Tensor(np.ndarray):
    permute=np.ndarray.transpose
sys.modules['torch']=types.SimpleNamespace(from_numpy=lambda x:x.view(Tensor))
sys.modules['scene.cameras']=types.SimpleNamespace(Camera=types.SimpleNamespace)
def camera(arm,i,k,q):
    c=ds.CAM[k]
    cam=arm.reader.camera(i,c,supervision=False)
    row=ds.V[i,c]
    assert cam.raw==i and cam.camera_name==c and not cam.legacy_front
    assert cam.timestamp==row['model_timestamp'] and cam.resolution==(480,320)
    K=2*np.array([[cam.fx,0,cam.cx],[0,cam.fy,cam.cy],[0,0,.5]])
    assert np.array_equal(K,np.diag([2,2,1])@row['K'])
    P=np.array(row['T_source_world_from_camera'])
    P[2,3]+=dz[i]*arm.idx
    assert np.allclose(P,arm.reader.rows[i,c]['T_source_world_from_camera'],atol=1e-10,rtol=0)
    M=arm.pose(cam.R,cam.T)
    origin=np.linalg.inv(M.astype('d'))[:3,3]
    want=arm.T[:3,:3]@P[:3,3]+arm.T[:3,3]
    world=P[:3,3]+q['dirs']*q['z'][:,None]
    model=world@arm.T[:3,:3].T+arm.T[:3,3]
    reproj=(model@M[:3,:3].T+M[:3,3])/arm.reader.scale
    uv=reproj@K.T
    diff=uv[:,:2]/uv[:,2:]-np.stack([q['x'],q['y']],1)-.5
    checks=[np.linalg.norm(origin-want)/arm.reader.scale,np.abs(diff).max(),np.max(abs(reproj[:,2]-q['z']))]
    assert np.all(np.array(checks)<[.0001,.002,.0001])
    return P[:3,3],checks
def fields(arm,i,k):
    stem=f'{i:03}_{ds.CAM[k]}'
    p=arm.root/'depth'/(stem+'.npz')
    rec=read(p.with_suffix('.json'))
    assert sha(p)==rec['sha256']==arm.rec['depth'][p.name]
    assert rec['stem']==stem and rec['step']==5000 and rec['delete_a3_max']==0
    assert rec['camera']==ds.CAM[k] and rec['time']==ds.V[i,ds.CAM[k]]['model_timestamp']
    with np.load(p,allow_pickle=False) as f:
        return {n:f[n] for pair in ds.LAYERS.values() for n in pair}
def maps(arm,points):
    d,rows=arm.tree.query(points[:,:2],k=5)
    err=np.median(arm.world[rows,2],1)-points[:,2]
    return dict(near_xy_q50_90=np.quantile(d[:,0],[.5,.9]).tolist(),map_minus_point_height_q10_50_90=np.quantile(err,[.1,.5,.9]).tolist(),
                nearest_views=float(np.median(arm.supports[rows[:,0]])))
def hit(q):
    return (q['a']>=.5)&(abs(q['dz'])<=.15+.025*q['z'][:,None])
def sample(q,sel):
    return {key:val[sel] for key,val in q.items()}
def summary(q,origins):
    rows=[]
    good=hit(q)
    aligned=(q['a']>=.5).all(1)
    for j,arm in enumerate(arms):
        err=q['dz'][:,j]
        tol=.15+.025*q['z']
        valid=q['a'][:,j]>=.5
        surface=origins[j]+q['dirs']*q['z'][:,None]
        predicted=surface+q['dirs']*err[:,None]
        rows.append(dict(n=len(err),optical_z_median=float(np.median(q['z'])),covered=int(valid.sum()),good=int(good[:,j].sum()),
            near=int(((err<-tol)&valid).sum()),far=int(((err>tol)&valid).sum()),
            mean_signed=float(err[valid].mean()),median_signed=float(np.median(err[valid])),
            common_mae=float(abs(err[aligned]).mean()),implied_height_median=float(np.median((err*q['dirs'][:,2])[valid])),
            lidar=maps(arm,surface),expected_depth=maps(arm,predicted[valid])))
    return rows
def main():
    evidence={key:{layer:{} for layer in ds.LAYERS} for key in ('primary','sensitivity')}
    check=[];origins={};one={}
    for i,k in ds.PAIRS:
        arrays=[fields(a,i,k) for a in arms]
        for dom,convention in [('primary','native'),('sensitivity','raster')]:
            q=G[i,k][convention]
            x,y=q['x'],q['y']
            for layer,(depth,alpha) in ds.LAYERS.items():
                get=lambda key:np.stack([arr[key][y,x] for arr in arrays],1)
                evidence[dom][layer][i,k]=dict(q,dz=get(depth)-q['z'][:,None],a=get(alpha))
        centers,errors=zip(*(camera(a,i,k,G[i,k]['native']) for a in arms))
        check.extend(errors)
        origins[i,k]=centers
        one[f'{i:03}_{k}']=summary(evidence['primary']['static'][i,k],centers)
    for key,by_layer in evidence.items():
        for layer,value in by_layer.items():
            new=ds.summarize(value,key=='primary')
            assert new==ref['visible'][key][layer],(key,layer)
    paired={}
    for layer in ds.LAYERS:
        nodes=evidence['primary'][layer]
        out={};outside=[[],[]];all_lost=[]
        for i in ds.FOUR:
            f,r=nodes[i,1],nodes[i,3]
            _,lf,rt=np.intersect1d(f['beam'],r['beam'],assume_unique=True,return_indices=True)
            a,b=sample(f,lf),sample(r,rt)
            if i!=69:outside[0].append(a);outside[1].append(b)
            accepted=hit(a)&hit(b)
            lost=accepted[:,0]&~accepted[:,1]
            both=(a['a']>=.5)&(b['a']>=.5)
            closer=np.stack([x['dz'][:,1]<-(.15+.025*x['z']) for x in (a,b)],1)
            far=np.stack([x['dz'][:,1]>(.15+.025*x['z']) for x in (a,b)],1)
            covered=lost&both[:,1]
            diag=dict(loss_coverage=int((lost&~both[:,1]).sum()),covered_failed=int(covered.sum()),
                near_either=int((covered&closer.any(1)).sum()),near_both=int((covered&closer.all(1)).sum()),
                far_either=int((covered&far.any(1)).sum()))
            out[str(i)]=dict(ds.cross(a,b),loss_detail=diag)
            if layer=='static':
                out[str(i)].update(front=summary(a,origins[i,1]),right=summary(b,origins[i,3]))
        out['excluding_069']=ds.cross(*[ds.stack(x) for x in outside])
        paired[layer]=out
    dual_ref=read(dual)
    assert dual_ref['source']==sha(A/'dual_reference.py')
    dual_summary={k:dual_ref['results'][k] for k in ds.METHODS}
    result=dict(source=sha(__file__),inputs=[a.src for a in arms],fixed_road=sha(road),dual_source=sha(dual),
        offsets=sha(off),methods=ds.METHODS,layer_reproduction='Full equality of primary and alternate summaries for all three layers',
        projection_max=dict(zip(('camera_center_m','roundtrip_px','optical_z_m'),np.max(check,0).tolist())),
        same_beam=ref['same_beam'],paired=paired,static_all_13=one,revealed_a3=dual_summary,
        notes=['Per-arm array order D05, Z05. Raw 1 front, 3 front right. Positive signed error is behind LiDAR. Near/far counts use alpha>=.5 and tolerance .15+.025 Z.',
            'CPU reproduces physical camera arguments with the actual loader, archived setup transform and float32 getWorld2View2. No CUDA construction or rendering. Roundtrip uses archived sample ray centers, not new measured pixel correspondences.',
            'Each same-frame physical camera and surface receives the same world vertical translation. Pixel and optical Z reference stay unchanged. Old views hash in the capture is the row lookup. Runtime camera creation reads the transformed views file.',
            'Map check uses nearest five training-map XY cells, not a new target. Implied heights use expected alpha-normalized optical depth, not a measurement of the first opaque surface.',
            'Deletion references are cross-frame projections of training-road proxies. Compare both models against the same projection. This does not modify same-frame visible LiDAR.'])
    path=here/'check.json'
    data=json.dumps(result,allow_nan=False,indent=1)+'\n'
    if path.exists():assert path.read_text()==data
    else:path.write_text(data)
    print('PASS',path.stat().st_size,sha(path),result['projection_max'])
    print(paired['static']['69'])
    print('rest',paired['static']['excluding_069'])
if __name__=='__main__':main()
