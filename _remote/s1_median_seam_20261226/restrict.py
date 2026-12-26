"""Keep the original sky-only environment domain, using only frozen render state.
E = neutral 0.5 for every untouched cube texel. No segmentation at inference.
Maintain all training pixels and same sky differences. Test tied versus independent RGB heads.
"""
import control,scipy.sparse.linalg as sl
from angular import *
def supported(i,c):
    item=frozen[i,c]
    p=H/'native/layers'/(item['name']+'.npz')
    assert sha(p)==item['layers']
    with np.load(p,allow_pickle=False) as f:
        env=f['env']; t=1-f['alpha']; x=f['rgb']+t[:,:,None]*env
        active=np.any(env!=np.float32(.5),axis=-1)
    return x,t*active
def solve(data):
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
    ctrl=solvegrid(a,np.stack([ident]*len(data)))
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
    if len(data)==1:r=np.repeat(r,3,axis=0)
    grid_all=np.zeros((N,3));grid_all[valid]=grid
    seed=np.zeros_like(grid_all);seed[valid]=ctrl
    return r,grid_all,curve,seed
def main():
    assert __debug__
    inv=read(K/'records/control.json')
    assert inv['source']==sha(K/'control.py') and inv['training']==tr
    control.layers=supported
    try:data,_,stats=control.prepare()
    finally:control.layers=layers
    assert stats==inv['pairs'] and [int(q[3,3]) for g,p,q in data]==inv['samples']
    single=[tuple(sum(vs) for vs in zip(*data))]
    independent,field,curve,seed=solve(data)
    common,field_c,curve_c,seed_c=solve(single)
    assert np.max(abs(seed-seed_c))<1.e-8
    ident=np.stack([np.vstack([np.eye(3),np.zeros(3)])]*3)
    models={};checks={}
    for name,m,g in (('sky_only',ident,seed),('tied',common,field_c),('supported',independent,field)):
        models[name],checks[name]=control.emit(name,m,g)
    save(K/'records/restrict.json',dict(source=sha(Path(__file__)),parent=sha(K/'records/control.json'),models=models,
        training=tr,samples=inv['samples'],pairs=stats,sensors=checks,iterations=curve,common_curve=curve_c))
    print(curve[0],curve[-1],curve_c[-1],flush=True)
if __name__=='__main__':main()

