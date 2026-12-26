"""Two missing controls. Affine-only with the same RGB heads, then forward + local sky differences.
The same training samples, no seam coordinates. Difference loss is averaged by count
within each camera, like the single-pixel term, and uses half weight for two endpoints.
"""
from angular import *
import scipy.sparse.linalg as sl
def prepare():
    packed=[];stats=[];plain=[]
    for k,c in enumerate(cam):
        G=sp.csr_matrix((N,N),dtype='d')
        P=np.zeros((N,7));Q=np.zeros((7,7))
        H=G.copy();U=P.copy();T=Q.copy();n=0
        for i in tr:
            row=v[i,c]
            assert i%5!=4 and frozen[i,c]['replay'] is None
            assert sha(row['image'])==row['sha256'] and sha(row['valid'])==row['input_sha256']['valid']
            valid=cv2.imread(row['valid'],0)>0
            y,u=np.nonzero(valid[(i//4)%4::4,i%4::4]);y=4*y+(i//4)%4;u=4*u+i%4
            gt=cv2.imread(row['image'],1)[y,u,::-1].astype('d')/255
            x,t=layers(i,c)
            ids,w=design(i,c,u,y);w*=t[y,u,None]
            B=sp.csr_matrix((w.ravel(),ids.ravel(),4*np.arange(len(y)+1,dtype='i')),shape=(len(y),N))
            B.eliminate_zeros()
            block=np.column_stack([x[y,u].astype('d')-.5,np.ones(len(y)),gt-.5])
            G+=B.T@B
            P+=B.T@block
            Q+=block.T@block
            assert sha(row['semantic'])==row['input_sha256']['semantic']
            sky=(np.load(row['semantic'],allow_pickle=False)==10)&valid
            interior=cv2.erode(sky.astype('B'),np.ones((3,13),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            j=np.flatnonzero((u<=467)&(interior[y,(u+6).clip(0,479)]>0))
            z=np.searchsorted(y*480+u,y[j]*480+u[j]+12)
            assert (u[z]==u[j]+12).all() and (y[z]==y[j]).all()
            # Sky endpoints are a subset of the original deterministic pixel lattice.
            g=B[z]-B[j];q=block[z]-block[j]
            H+=g.T@g;U+=g.T@q;T+=q.T@q;n+=len(z)
        plain.append(Q.copy())
        assert n>0 and np.max(abs(T[3]))==0
        scale=float(Q[3,3]/(2*n))
        stats.append(dict(camera=c,pairs=n,coefficient=scale))
        packed.append((G+scale*H,P+scale*U,Q+scale*T))
        print('inputs',c,Q[3,3],flush=True)
    return packed,plain,stats
def fit():
    inv=read(K/'records/angular.json')
    assert sha(K/'angular.py')==inv['source'] and tr==inv['training']
    assert inv['prior']==dict(grid=1.,response=.005)
    data,plain,stats=prepare()
    assert [int(q[3,3]) for g,p,q in data]==inv['samples']
    valid=sum([g.diagonal() for g,p,q in data])>0
    data=[(g[valid][:,valid],p[valid],q) for g,p,q in data]
    n=int(valid.sum())
    lu=splu((sum(g for g,p,q in data)+sp.eye(n)).tocsc())
    def solvevec(a):return lu.solve(a.reshape(-1,3)).ravel()
    pre=sl.LinearOperator((n*3,n*3),matvec=solvevec,dtype=np.float64)
    ident=np.vstack((np.eye(3),np.zeros(3)))
    def solvegrid(grid,sensors):
        rhs=np.zeros_like(grid);H=[]
        for (g,p,q),r in zip(data,sensors):
            rhs+=(p[:,4:]-p[:,:4]@r)@r[:3].T
            H.append((g,r[:3]@r[:3].T))
        def prod(vec):
            z=vec.reshape(-1,3)
            return (z+sum((g@z)@w for g,w in H)).ravel()
        op=sl.LinearOperator((n*3,n*3),matvec=prod,dtype=np.float64)
        sol,info=sl.cg(op,rhs.ravel(),x0=grid.ravel(),M=pre,rtol=1e-10,maxiter=120)
        assert info==0
        return sol.reshape(-1,3)
    def solve_sensor(grid,fixed=False):
        cost=(grid**2).sum()
        heads=[];all_err=[]
        for g,p,q in data:
            a=q.copy()
            z=p.T@grid
            a[:,:3]+=z
            a[:3,:]+=z.T
            a[:3,:3]+=grid.T@(g@grid)
            reg=.005*a[3,3]
            r=ident if fixed else np.linalg.solve(a[:4,:4]+reg*np.eye(4),a[:4,4:]+reg*ident)
            b=np.vstack((r,-np.eye(3)))
            mse=np.trace(b.T@a@b)
            cost+=mse+reg*((r-ident)**2).sum()
            all_err.append(float(mse/(3*a[3,3])));heads.append(r)
        return cost,np.asarray(heads),all_err
    a=np.zeros((n,3))
    ctrl=solvegrid(a,np.stack([ident]*3))
    cost,r,e=solve_sensor(ctrl,True)
    curve=[dict(iteration=0,objective=float(cost),mse=e)]
    grid=ctrl
    for j in range(1,81):
        _,r,_=solve_sensor(grid)
        grid=solvegrid(grid,r)
        value=0.;errors=[]
        for (g,p,q),s in zip(data,r):
            rows=np.vstack([s,-np.eye(3)])
            e=np.trace(rows.T@q@rows)+2*np.sum((p@rows)*(grid@s[:3]))+np.sum(((g@grid)@s[:3])*(grid@s[:3]))
            value+=e+.005*q[3,3]*np.sum((s-ident)**2)
            errors.append(float(e/(3*q[3,3])))
        value+=np.sum(grid**2)
        assert value<=cost+1e-8
        curve.append(dict(iteration=j,objective=float(value),mse=errors))
        if cost-value < cost*1e-9:break
        cost=value
    grid_all=np.zeros((N,3));grid_all[valid]=grid
    sensor_fixed=[]
    for q in plain:
        reg=.005*q[3,3]
        sensor_fixed.append(np.linalg.solve(q[:4,:4]+reg*np.eye(4),q[:4,4:]+reg*ident))
    checks={};models={}
    for name,mat,arr in [('affine',sensor_fixed,np.zeros_like(grid_all)),('gradient',r,grid_all)]:
        models[name],checks[name]=emit(name,mat,arr)
    save(K/'records/control.json',dict(source=sha(Path(__file__)),base=sha(K/'records/angular.json'),models=models,
        training=tr,samples=inv['samples'],active=n,pairs=stats,sensors=checks,iterations=curve))
    print(stats,curve[0],curve[-1],flush=True)

def emit(name,r,grid):
    sensor=[];checks=[]
    for c,map_ in zip(cam,r):
        mat=map_[:3];b=map_[3]
        assert np.linalg.det(mat)>0 and np.linalg.cond(mat)<5
        J=np.linalg.inv(mat)
        sensor.append(np.vstack([J-np.eye(3),-b@J]))
        checks.append(dict(camera=c,condition=float(np.linalg.cond(mat)),matrix=mat.tolist(),
           singular=np.linalg.svd(mat,compute_uv=False).tolist(),bias=(.5-np.full(3,.5)@mat+b).tolist()))
    total=grid
    h=np.stack(sensor)
    out=D/(name+'.npz')
    assert not out.exists()
    np.savez(out,grid=total,heads=h)
    return sha(out),checks
if __name__=='__main__':fit()

