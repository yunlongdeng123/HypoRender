"""CPU replay of the installed scene. The only TrackBank source substitution is device cuda -> cpu."""
from install import *
from scene_ground import clouds
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
import resource,time,math
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
dst=D.parent/'D/runtime'
def get_bank(runtime):
    p=runtime/E;s=p.read_text()
    block=s[s.index('def qmul('):s.index('class WorldStatic(')]
    ns=globals().copy()
    exec(compile(block.replace("device='cuda'","device='cpu'"),str(p),mode='exec'),ns)
    return ns['TrackBank'](SimpleNamespace(**read(runtime/'config_C.json')))
def np3(t):return t.detach().cpu().numpy().astype(float)
def eval_bank():
    a=get_bank(R);b=get_bank(dst)
    assert torch.equal(a.available,b.available)
    assert torch.equal(a.base_quaternions,b.base_quaternions)
    assert torch.equal(a.reliable_body,b.reliable_body)
    assert set(a.state_dict())==set(b.state_dict()) and '_frame_delta' not in b.state_dict()
    err=abs((np3(b.base_positions)-np3(a.base_positions))-delta[:,None,:]).max()/scale
    assert err<1e-5,err
    sa,sd=[],[]
    for i in range(199):
        x=a.fixed_body_samples[i];y=b.fixed_body_samples[i]
        if len(x):sa.append(float(abs(y.astype(float)-x-delta[i]).max()/scale))
    assert max(sa)<1e-5,max(sa)
    x=read(cfg['front3_views']);c=read(D/'views.json');assert len(x)==len(c)==597
    report=dict(raw_center_max_m=float(err),body_sample_max_m=max(sa),camera_delta_max_m=0.,queries=len(c),modes=[],identity_time_unchanged=True)
    for v,w in zip(x,c):
        m=v['raw']
        for k in v:
            if k in ('T_source_world_from_camera','T_world_from_camera','T_world_from_ego_exposure'):
                d=np.asarray(w[k])-np.asarray(v[k]);d[2,3]-=dz[m]
                report['camera_delta_max_m']=max(report['camera_delta_max_m'],float(abs(d).max()))
            else:assert w[k]==v[k],(m,k)
    generator=torch.Generator().manual_seed(1907)
    with torch.no_grad():
        # Check the bounded residual path and finite difference queries too.
        a.residual.copy_(torch.randn(a.residual.shape,generator=generator)*.12)
        b.residual.copy_(a.residual)
        for mode in [False,True]:
            a.enabled_residual=b.enabled_residual=mode
            errs=[];adj=[];slop=[];naive=[]
            for v in c+[dict(raw=i,model_timestamp=.02*i-1.98) for i in range(199)]:
                r=v['raw'];t=v['model_timestamp'];cam=SimpleNamespace(raw=r,timestamp=t)
                pre,ori=a.base_pose(t);post,o2=b.base_pose_for(cam)
                assert torch.equal(ori,o2)
                adj.append(float(abs(np3(post)-np3(pre)-delta[r]).max()/scale))
                naive.append(float(abs(np3(b.pose(t)[0])-np3(a.pose(t)[0])-delta[r]).max()/scale))
                for query in [t,max(-1.98,t-.01),min(1.98,t+.01)]:
                    p,q,k=a.pose(query);p2,q2,k2=b.pose_for(cam,query)
                    assert torch.equal(q,q2) and torch.equal(k,k2)
                    e=float(abs(np3(p2)-np3(p)-delta[r]).max()/scale)
                    (errs if query==t else slop).append(e)
            assert max(errs+adj+slop)<2e-5,max(errs+adj+slop)
            report['modes'].append(dict(residual=mode,n_views=796,pose_max_m=max(errs),neighbor_query_max_m=max(slop),base_pose_max_m=max(adj),unbridged_max_m=max(naive)))
    b.enabled_residual=True
    x=b.pose_for(SimpleNamespace(raw=1,timestamp=-1.969))[0].square().sum()
    x.backward();assert torch.isfinite(b.residual.grad).all() and b.residual.grad.abs().sum()>0
    report['residual_grad_finite_nonzero']=True
    return report,b
def camera():
    f=(dst/L).read_text()
    block=f[f.index('    # Coordinates are already'):f.index('    print(scale_factor)')]
    old=(R/L).read_text()
    namespace={'np':np,'os':os,'args':SimpleNamespace(source_path=str(dst/'inputs'))}
    exec(old[old.index('def pad_poses('):old.index('def transform_poses_pca(')],namespace)
    rigs=[]
    for i in range(199):
        name=f'{65000+i:07}.txt'
        q=dst/'inputs'
        k={k:np.fromstring(v,sep=' ') for k,v in (line.split(':',1) for line in (q/'calib'/name).read_text().splitlines())}
        t=np.eye(4);t[:3]=k['Tr_velo_to_cam_0'].reshape(3,4)
        rigs.append((np.loadtxt(q/'pose'/name)@np.linalg.inv(t))[:3])
    from textwrap import dedent
    namespace.update(c2ws=np.asarray(rigs))
    exec(dedent(block),namespace)
    assert np.array_equal(namespace['transform'],T) and namespace['scale_factor']==scale
    c2ws=namespace['pad_poses'](namespace['c2ws'])
    xt=np.linalg.inv(c2ws)
    discrepancy=[]
    for i in range(199):
        new=np.load(dst/f'cache/camera_{i:03}.npz')['w2c']
        discrepancy.append(float(abs(xt[i]-new).max()))
    assert max(discrepancy)<1e-6
    return dict(count=199,legacy_w2c_vs_cache_max=max(discrepancy),world_to_model_sha256=sha(dst/'inputs/transform_matrix.txt'),norm_scale=scale,original_extent=legacy_extent())
def capture(b):
    x,y,keep=clouds()
    loc=(np.pad(x[keep],((0,0),(0,1)),constant_values=1)@T.T)[:,:3]
    valid=~b.reject_static(loc)
    z=np.load(dst/'cache/road_map.npz')
    ids=np.flatnonzero((z['views']>=2)&(z['rmse_m']<.12))
    ids=ids[np.linspace(0,len(ids)-1,min(16384,len(ids))).astype(int)]
    ids=ids[~b.reject_static(z['xyz'][ids])]
    points=np.concatenate([loc[valid],z['xyz'][ids]])
    assert not b.reject_static(points).any()
    spec=read(dst/'config_C.json');receipt=read(spec['capture_box_receipt'])
    m=np.load(spec['capture_box_mask'])
    assert np.array_equal(points.astype('f'),m['xyz_model'])
    rows=np.load(D/'seed_rows.npz')
    assert np.array_equal(ids,rows['road_ids'])
    assert np.array_equal(np.flatnonzero(keep)[valid],np.flatnonzero(rows['native']))
    assert np.array_equal(np.where(~m['remove'])[0][:rows['kept'].sum()],rows['uid'][rows['kept']])
    assert m['remove'][-len(ids):].sum()==0
    # Canonical coordinates: shift dynamic points and actor centers by the same per-raw model vector.
    mx=0.
    for f in sorted(O.glob('points3d_dynamic_*.ply')):
        _,x0,raw=load_ply(P/f.name);_,x1,rr=load_ply(f)
        assert np.array_equal(raw,rr)
        k=b.index[int(f.stem.split('_')[-1])]
        assert np.all(np3(b.available)[raw,k])
        # Difference before the shared orthogonal actor transform (Euclidean norm invariant).
        dp=(x1['xyz'].astype(float)-x0['xyz'])@T[:3,:3].T
        mx=max(mx,float(np.linalg.norm(dp-delta[raw],axis=1).max()/scale))
    assert mx<1.1e-6
    return dict(pre_capture=len(points),ordinary=int(valid.sum()),roads=len(ids),removed=int(m['remove'].sum()),kept=int((~m['remove']).sum()),map_429812=receipt['ply429812'],f32_pre_capture_bitwise=True,canonical_point_rounding_max_m=mx)
def main():
    start=time.time()
    geo=checks();s=source_text()
    assert all((dst/k).read_text()==v for k,v in s.items())
    for file,h in geo['files'].items():assert sha(dst/'cache'/file)==h
    rep,b=eval_bank()
    print(rep,flush=True)
    cameras=camera();st=capture(b)
    assert not torch.cuda.is_initialized()
    proof=dict(status='PASS_CPU_COORDINATES',script=sha(Path(__file__)),source={p.name:sha(p) for p in A.glob('*.py')},
        files={p.name:sha(p) for p in (D/'geometry.json',D/'native_selection.json',D/'offsets.json',D/'views.json',D/'sources.json',D/'plane.json',D/'seed_rows.npz')},
        rule='Add dz_m at source frame only. Keep old T. At camera raw i evaluating t, post-interpolation add delta_model[i] - lerp(delta_model,t). No map offset.',
        cache={k:v for k,v in geo.items() if k!='files'},bank=rep,camera=cameras,capture=st,installed_sources={k:sha(dst/k) for k in s},
        seconds=round(time.time()-start,4),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu=False,
        limitations='NumPy and CPU PyTorch including real TrackBank code with device substitution. No CUDA rasterization, full runtime optimizer or learned model loaded.')
    record=A/'verified.json'
    tmp=A/'verified.tmp'
    tmp.write_text(json.dumps(proof,indent=1,allow_nan=False)+'\n');tmp.replace(record)
    print('PASS',st,cameras,proof['seconds'],proof['peak_kib'],sha(record))
if __name__=='__main__':main()
