"""Use a one-percentage-point budget on actor transmittance at projected car returns."""
from guard import *
from scipy.sparse import csr_matrix, vstack
dst=D/'stable'
BUDGET=.01
def constraints(i,k,uv,p,xyz,base,opacity):
    idx=np.searchsorted(f.a['ids'],p['parent'])
    fixed=np.ones(len(f.a['ids']),bool);fixed[idx]=False
    mat,_=project(i,k,np.vstack([f.a['xyz'][fixed],xyz]),np.concatenate([f.Q[fixed]*f.sigma[fixed,None,:],base]))
    alpha=np.ascontiguousarray(np.r_[f.a['opacity'][fixed],opacity],dtype='d')
    mask=np.zeros((320,480),'B')
    x,y=uv.T
    mask[y,x]=1
    y,x=np.where(cv2.dilate(mask,np.ones((3,3),'B')))
    row=np.r_[0,np.cumsum(np.bincount(y,minlength=320))].astype('i')
    col=np.ascontiguousarray(x,dtype='i')
    out=np.zeros((len(y),len(idx)),'f')
    fn=ct.CDLL(str(D/'bound.so')).bounds
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    fn.restype=None
    fn(int(fixed.sum()),len(idx),len(y),*(v.ctypes.data for v in (mat,alpha,row,col,out)))
    assert np.isfinite(out).all() and (out>=0).all()
    return csr_matrix(out)
def matrix(times,q):
    all_rows=[]
    for i in times:
        uv=common(i)
        if not len(uv):continue
        for j,k in enumerate([1,3]):
            all_rows.append(constraints(i,k,uv[:,j],*q))
    return vstack(all_rows,format='csc')
def gains(times,q):
    p,xyz,base,a=q
    t=np.zeros((len(p['parent']),3))
    for i in times:
        pix=road(i)
        if len(pix[0]):
            mat,_=project(i,3,xyz,base)
            t+=thickness(mat,a,pix).reshape(-1,3)
    return t[:,0]-t[:,1:].sum(1)
def run():
    tic=time.monotonic()
    q=cloud()
    p=q[0]
    benefit=gains(FIT,q)
    assert np.min(benefit)>0
    mat=matrix(FIT,q)
    print('constraint matrix',mat.shape,mat.nnz,flush=True)
    # Deterministic binary subset. Preserve exact split geometry from the primary run.
    priority=benefit/np.maximum(np.asarray(mat.sum(axis=0)).ravel(),1.e-12)
    take=np.zeros(len(benefit),bool)
    bound=np.zeros(mat.shape[0],'d')
    for j in np.argsort(-priority,kind='stable'):
        segment=slice(*mat.indptr[j:j+2])
        ids=mat.indices[segment]
        raised=bound[ids]+mat.data[segment]
        if np.all(raised<=BUDGET):
            take[j]=True
            bound[ids]=raised
    assert abs(bound-mat@take.astype('d')).max()<1e-8 and bound.max()<=BUDGET
    path=dst/'plan.npz'
    assert not path.exists()
    np.savez(path,**{k:v[take] for k,v in p.items()})
    plan=dict(chosen=int(take.sum()),before=len(take),source=sha(Path(__file__)),cpp=sha(A/'bound.cpp'),
        plan=sha(path),reference=sha(D/'plan.npz'),budget=BUDGET,
        training_gain=[benefit.sum(),benefit[take].sum()],constraints=len(bound),max_bound=bound.max(),
        time=time.monotonic()-tic)
    print(plan,flush=True)
    save(REC/'preserve.json',plan)
    del mat
    mat=matrix(CHECK,q)
    test_bound=mat@take.astype('d')
    g=gains(CHECK,q)
    stat=dict(plan=sha(path),max_bound=test_bound.max(),p95=float(np.percentile(test_bound,95)),limits_exceeded=int((test_bound>BUDGET).sum()),
        constraints=len(test_bound),gain=[float(g.sum()),float(g[take].sum())])
    save(REC/'preserve_check.json',stat)
    print(stat)
if __name__=='__main__':run()
