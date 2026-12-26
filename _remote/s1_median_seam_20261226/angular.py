"""Fit an angular environment residual with and without an independent RGB response.
All rays share the world field, 160 S1 training times only. No edit, validation mask, seam
location, visibility-loss run or candidate depth is consumed by the training solve.
"""
import os,sys,json,hashlib
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,cv2,scipy.sparse as sp
from scipy.sparse.linalg import splu
cv2.setNumThreads(1)
K=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
H=W/K.name
D=H/'angular'
cam=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
V=W/'S1_full_scene_retrain_20261206/prepared/views.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,a):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(a,indent=1,allow_nan=False)+'\n')
    tmp.replace(p)
assert sha(V)=='193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'
v={(r['raw'],r['camera']):r for r in read(V)}
spec=read(H/'native/complete.json')
assert spec['checkpoint']=='8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
assert spec['updates']==0 and len(spec['views'])==597
assert spec['source']==sha(K/'native.py')
frozen={(r['raw'],r['camera']):r for r in spec['views']}
tr=[i for i in range(199) if i%5!=4]
N=360*181
def layers(i,c):
    r=frozen[i,c]
    p=H/'native/layers'/(r['name']+'.npz')
    assert sha(p)==r['layers']
    with np.load(p,allow_pickle=False) as q:
        z=1.-q['alpha']
        x=q['rgb']+z[:,:,None]*q['env']
    return x,z
def design(i,c,x,y):
    # 1 degree world longitude / elevation grid. Bilinear basis wraps through the azimuth seam.
    row=v[i,c];R=np.asarray(row['T_source_world_from_camera'])[:3,:3]
    dirs=np.column_stack((x+.5,y+.5,np.ones(len(y))))@(R@np.linalg.inv(row['K'])).T
    a,b,h=dirs.T
    u=(np.degrees(np.arctan2(b,a))+180)%360
    t=np.clip(np.degrees(np.arctan2(h,np.hypot(a,b)))+90,0,180-1e-8)
    k=np.floor(u).astype('i');j=np.floor(t).astype('i')
    du=u-k;dt=t-j
    x0=k%360+360*j;x1=(k+1)%360+360*j
    ids=np.column_stack((x0,x1,x0+360,x1+360))
    w=np.column_stack(((1-du)*(1-dt),du*(1-dt),(1-du)*dt,du*dt))
    assert np.max(abs(w.sum(1)-1))<1.e-12
    return ids,w
def apply(i,c,x,t,grid,heads):
    y,u=np.indices(t.shape)
    k,w=design(i,c,u.ravel(),y.ravel())
    delta=np.einsum('nh,nhd->nd',w,grid[k]).reshape(*x.shape)
    canonical=x+t[:,:,None]*delta
    a=heads[cam.index(c)]
    # x_observed + [x_observed - 0.5, 1] @ a = x_canonical
    return (canonical-.5-a[-1])@np.linalg.inv(np.eye(3)+a[:3])+.5
def fit():
    assert __debug__ and not (D/'joint.npz').exists()
    D.mkdir(exist_ok=True)
    # Normal equations of the inverse display-RGB mapping. Identical data and prior for both arms.
    G=sp.csr_matrix((N,N),dtype='d')
    cross=np.zeros((N,12));L=np.zeros((12,12))
    target=np.zeros((N+12,3));obs=np.zeros(3,'i');raws=[]
    for i in tr:
        assert i%5!=4
        for k,c in enumerate(cam):
            sl=slice(4*k,4*k+4)
            row=v[i,c]
            assert sha(row['image'])==row['sha256'] and sha(row['valid'])==row['input_sha256']['valid']
            assert frozen[i,c]['replay'] is None
            valid=cv2.imread(row['valid'],0)>0
            y,u=np.nonzero(valid[(i//4)%4::4,i%4::4])
            y=4*y+(i//4)%4;u=4*u+i%4
            assert valid[y,u].all()
            gt=cv2.imread(row['image'],1)[y,u,::-1].astype('d')/255
            x,t=layers(i,c)
            ids,w=design(i,c,u,y)
            w*=t[y,u,None]
            B=sp.csr_matrix((w.ravel(),ids.ravel(),4*np.arange(len(y)+1,dtype='i')),shape=(len(y),N))
            B.eliminate_zeros()
            off=-np.column_stack((gt-.5,np.ones(len(y))))
            err=gt-x[y,u]
            G+=B.T@B
            cross[:,sl]+=B.T@off
            L[sl,sl]+=off.T@off
            target[:N]+=B.T@err
            target[N+sl.start:N+sl.stop]+=off.T@err
            obs[k]+=len(y)
        raws.append(i)
        if len(raws)%40==0:print('fit times',len(raws),flush=True)
    assert len(set(raws))==160
    # Ridge = one unit-transmission observation per direction, 0.5% identity prior per camera.
    G=(G+sp.eye(N,format='csr')).tocsc()
    L+=np.diag(.005*np.repeat(obs,4))
    solve=splu(G)
    control=solve.solve(target[:N])
    schur=solve.solve(cross)
    h=np.linalg.solve(L-cross.T@schur,target[N:]-cross.T@control)
    joint=control-schur@h
    errors=[float(abs(G@control-target[:N]).max()),float(abs(G@joint+cross@h-target[:N]).max()),float(abs(cross.T@joint+L@h-target[N:]).max())]
    assert max(errors)<1e-6
    h=h.reshape(3,4,3)
    tests={}
    for k,c in enumerate(cam):
        A=np.eye(3)+h[k,:3]
        assert np.linalg.det(A)>0 and np.linalg.cond(A)<5
        tests[c]=dict(condition=float(np.linalg.cond(A)),singular_values=np.linalg.svd(A,compute_uv=False).tolist(),
                      matrix=np.linalg.inv(A).tolist(),bias=(.5-(.5+h[k,3])@np.linalg.inv(A)).tolist())
    for tag,field,heads in [('env',control,np.zeros_like(h)),('joint',joint,h)]:
        np.savez(D/(tag+'.npz'),grid=field,heads=heads)
    result=dict(training=raws,cameras=cam,samples=obs.tolist(),directions=N,extra_per_camera=12,
        solve_max_abs=errors,response=tests,checkpoint=spec['checkpoint'],input_sha=sha(H/'native/complete.json'),
        prior=dict(grid=1.,response=.005),source=sha(K/'angular.py'),models={n:sha(D/(n+'.npz')) for n in ('env','joint')})
    save(K/'records/angular.json',result)
    print('done',obs,errors,{c:t['condition'] for c,t in tests.items()})
if __name__=='__main__':fit()
