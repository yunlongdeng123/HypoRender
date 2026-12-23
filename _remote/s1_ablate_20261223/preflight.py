"""Small CPU operator checks, plus the exact old/new FOV numerical comparison."""
from isolate import *
import numpy as np
from types import SimpleNamespace as NS
def test(name):
    root,r=setup(name)
    seal=verify(name)
    sys.path[:0]=[str(r/'code')]
    import train,torch
    assert not torch.cuda.is_available()
    import rendering
    result=dict(build=seal)
    if name=='camera':
        torch.manual_seed(5)
        x=torch.rand((3,320,480),requires_grad=True)
        d=dict(render=x,render_s=x,render_d=2*x,depth=x[0],alpha=x[1])
        before=d.copy()
        rendering.front_rgb_sensor(d)
        assert d['depth'] is before['depth'] and d['alpha'] is before['alpha']
        assert torch.equal(d['render']*2,d['render_d'])
        d['render'].sum().backward()
        assert torch.isfinite(x.grad).all() and (x.grad>0).any()
        mask=rendering.front_rgb_sensor.keep[0]
        assert torch.equal(d['render'][:,~mask],x[:,~mask])
        result.update(valid=int(mask.sum()),finite_gradient=True,unchanged=['depth','alpha','outside'])
    if name=='clock':
        import editable_models as e
        ids=read(B/'config_C.json')['dynamic_actor_ids']
        bank=NS(base_positions=torch.zeros(199,16,3),base_quaternions=torch.zeros(199,16,4),
                available=torch.ones(199,16,dtype=torch.bool),enabled_residual=False)
        bank.base_quaternions[:,:,0]=1.
        bank.interpolate_base=lambda lo,hi,w:e.TrackBank.interpolate_base(bank,lo,hi,w)
        bank.available[15,0]=False
        shifts=[]
        prev={(r['raw'],r['camera']):r['model_timestamp'] for r in read(Path(read(B/'config_C.json')['front3_views']))}
        exact=0
        mat=np.loadtxt(r/'inputs/transform_matrix.txt')
        for rec in read(O/'obs/all.json')['rows']:
            i,k=rec['raw'],rec['camera']
            cam=NS(raw=i,camera_name=CAMS[k-1],observation_id='test')
            cam.timestamp=prev[i,cam.camera_name]
            a,q,v=e.TrackBank.pose(bank,cam)
            _,q0,v0=e.TrackBank.pose(bank,cam.timestamp)
            assert torch.equal(v,v0) and torch.equal(q0,q)
            exact+=1
            with np.load(O/f'obs/065/{i:03d}_{k}.npz') as z:
                truth=(z['offset_world'][ids]@mat[:3,:3].T).astype('f')
            truth[(~(v&bank.available[i])).numpy()]=0
            assert np.array_equal(a.numpy(),truth)
            shifts.append(np.linalg.norm(truth,axis=1)/np.linalg.norm(mat[:3,0]))
            assert (q[:,0]==1).all()
        bank.enabled_residual=True; x=torch.zeros(16,6,requires_grad=True)
        bank.residual_at=lambda raw:x
        bank.scale=np.linalg.norm(mat[:3,0]);bank.args=NS(**read(r/'config_C.json'))
        p,q,v=e.TrackBank.pose(bank,cam)
        (p.sum()+q.sum()).backward()
        assert torch.isfinite(x.grad).all() and (x.grad!=0).all()
        result.update(nonzero_offsets=int(np.count_nonzero(shifts)),views=len(shifts),gradient_entries=x.numel(),roster_rotation_equal=exact)
    if name=='prior':
        from utils import camera_utils
        src=(r/'engine/utils/camera_utils.py').read_text()
        lines=src[src.index('        pts_depth[0, uv[:, 1]'):src.index('        # plt.imshow(cv2.cvtColor(pts_depth')]
        from textwrap import dedent
        ns=dict(np=np,pts_depth=np.zeros((1,2,3)),uv=np.array([[0,1],[0,1],[2,1],[2,1]]),
                uvz=np.array([[0,1,1.],[0,1,7.],[2,1,5.],[2,1,2.]]))
        exec(dedent(lines),ns)
        assert ns['pts_depth'][0,1].tolist()==[7,0,2] and ns['near'][0,1].tolist()==[1,0,2]
        result.update(last=[7,0,2],nearest=[1,0,2])
    if name=='fov':
        same=0;values={}
        for v in read(Path(read(B/'config_C.json')['front3_views'])):
            a=np.diag(v['K'])[:2]
            new=np.array([240,160])/a
            old=np.array([math.tan(math.atan(t)) for t in new])
            assert np.array_equal(old.astype('f'),new.astype('f'))
            same+=1;values[v['camera']]=old.tolist()
        result.update(same=same,tan_yx_original=[math.tan(-.5)]*2,tan_xy_physical=values)
    save(root/'preflight.json',result);print(name,result)
if __name__=='__main__':test(sys.argv[1])
