"""Isolate projected a3 footprints on CPU. No background, color, or edit quality claims."""
from measure import *
from scipy.spatial.transform import Rotation
from ctypes import CDLL,c_void_p,c_int
fn=CDLL(str(H/'splat.so')).project
fn.argtypes=[c_int,c_void_p,c_void_p]
fn.restype=None
a=dict(np.load(H/'local_a3.npz'))
arg=read(ROOT/'runtime/config_C.json')
T=np.loadtxt(ROOT/'runtime/inputs/transform_matrix.txt')
scale=np.linalg.norm(T[:3,0])
V={(v['raw'],v['camera']):v for v in read(arg['front3_views'])}
j=arg['dynamic_actor_ids'].index(4)
def rot(q):
    return Rotation.from_quat(np.roll(q,-1,axis=-1)).as_matrix()
train=[i for i in range(199) if i%5!=4]
def res(i):
    if i in train:return a['residual'][train.index(i),j]
    return .5*(res(i-1)+res(i+1))
def physical(i,k,correct=True):
    v=V[i,CAM[k]]
    t=np.clip((v['model_timestamp']+1.98)/.02,0,198)
    lo=int(t);hi=min(lo+1,198);w=t-lo
    c=T@np.array(v['T_source_world_from_camera'])
    c[:3,:3]/=scale
    def interp(x):return a[x][lo,j]*(1-w)+a[x][hi,j]*w
    p=interp('base_positions')
    Q=rot(interp('base_quaternions'))
    if correct:
        r=np.tanh((1-w)*res(lo)+w*res(hi))
        p=p+r[:3]*arg['editable_pose_translation_bound_m']*scale
        Q=Q@rot(np.r_[1,r[3:]*np.deg2rad(arg['editable_pose_rotation_bound_deg'])/2])
    R=c[:3,:3].T@Q
    centre=c[:3,:3].T@(p-c[:3,3])/scale
    pts=a['xyz']@R.T/scale+centre
    K=np.array(v['K'])
    xy=pts[:,:2]/np.maximum(pts[:,2:],.001)
    uv=xy*K.diagonal()[:2]+K[:2,2]-.5
    return R,centre,pts,uv,K
sigma=a['sigma']/scale
Q=rot(a['quat'])
def splat(i,k,d,correct=True,factor=None):
    R,c,pts,uv,K=physical(i,k,correct)
    if factor is None:factor=np.ones(len(pts))
    B=R@Q*(sigma*factor[:,None])[:,None,:]
    fl=K.diagonal()[:2]
    z=np.maximum(.001,pts[:,2:])
    limit=1.3*np.array([240,160])/fl
    ratio=np.clip(pts[:,:2]/z,-limit,limit)
    J=(B[:,:2]-B[:,2:]*ratio[:,:,None])*(fl/z)[:,:,None]
    xx=(J[:,0]**2).sum(1)+.3
    yy=(J[:,1]**2).sum(1)+.3
    xy=(J[:,0]*J[:,1]).sum(1)
    x,y=np.floor(uv+.5).astype(int).T
    ok=(x>=0)&(y>=0)&(x<480)&(y<320)
    label=np.full(len(x),3)
    label[ok]=np.where(d['added'][y[ok],x[ok]],0,np.where(
        np.isin(d['sem'][y[ok],x[ok]],range(13,19))&(d['o'][y[ok],x[ok]]==4),1,2))
    width=np.digitize(sigma.max(1),[.05,.1,.2])
    param=np.ascontiguousarray(np.c_[uv,xx,xy,yy,a['opacity'],pts[:,2],label,width],dtype='d')
    out=np.zeros((9,320,480),'d')
    fn(len(pts),param.ctypes.data,out.ctypes.data)
    return 1-np.exp(-out[0]),out
def main():
    prep=read(REC/'pre.json')
    logs=[read(REC/'p01.json')]
    rows=[]
    for i,k in pairs('probe'):
        if k==2:continue
        d=load(i,k,prep,logs)
        m,h=splat(i,k,d)
        assert np.max(abs(h[1:5].sum(0)-h[0]))<1e-7
        x,y,z,o,_=d['rays'].T;x=x.astype(int);y=y.astype(int)
        sel=(o==0)&d['added'][y,x]
        road=(y[sel],x[sel])
        strong=sel&(d['front_lower']>=.5)
        on=(y[strong],x[strong])
        err=abs(m[road]-d['a3'][road])
        diffs=h[:,on[0],on[1]]
        if diffs.shape[1]:parts=np.mean(diffs[1:]/np.maximum(1e-9,diffs[0]),1).tolist()
        else:parts=None
        q,_=splat(i,k,d,False)
        p=physical(i,k)[1]
        delta=float(abs(p[2]-logs[0]['views'][f'{i:03}_{k}']['bin_edges_m'][9]))
        assert delta<.0001
        row=dict(raw=i,k=k,n=len(err),error=summary(err),strong=int(strong.sum()),model=int((m[road]>=.5).sum()),
            raw_pose_only=int((q[road]>=.5).sum()),pose_check=delta,parts=parts)
        print(i,k,len(err),np.round([err.mean(),np.percentile(err,95)],6),row['strong'],row['model'],row['raw_pose_only'],np.round(parts,3) if parts else '')
        rows.append(row)
    save(REC/'footprint.json',dict(rows=rows,a3=len(sigma),sigma_m=np.percentile(sigma.max(1),[10,50,90,99,100]).tolist(),
        opacity=np.percentile(a['opacity'],[10,50,90,99,100]).tolist(),axis=['road','vehicle','other','offscreen','<5cm','5-10cm','10-20cm','>=20cm'],input=sha(H/'local_a3.npz')))
if __name__=='__main__':main()
