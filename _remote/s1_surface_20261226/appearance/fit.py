"""Fit global RGB responses and a single shared source-world angular residual.

The normal equations contain only the 480 training observations. No held-out
image, label or metric enters solve(). The same optimizer and priors were used
for the scene-065 S1 baseline in s1_median_seam_20261226/restrict.py.
"""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from .capture import CAMS, N, PAIRS, SAMPLES, TRAIN, VIEWS_SHA, sha, read, save


def unpack(p, k, info):
    assert p.name == CAMS[k]+'.npz' and sha(p) == info['files'][p.name]['sha']
    with np.load(p,allow_pickle=False) as z:
        keep = z['keep']
        g = sp.csr_matrix((z['values'],z['indices'],z['ptr']),shape=(N,N))
        p = np.zeros((N,7))
        p[keep] = z['p']
        q = z['q']
    assert np.array_equal(keep, g.diagonal()>0) and q[3,3]==SAMPLES[k]
    assert all(np.isfinite(v).all() for v in (p,q,g.data))
    return g,p,q


def solve(data):
    valid = sum(g.diagonal() for g,p,q in data) > 0
    data = [(g[valid][:,valid],p[valid],q) for g,p,q in data]
    n = int(valid.sum())
    lu = sl.splu((sum(g for g,p,q in data)+sp.eye(n)).tocsc())
    def solvevec(a):
        return lu.solve(a.reshape(-1,3)).ravel()
    pre = sl.LinearOperator((n*3,n*3),matvec=solvevec,dtype=np.float64)
    ident = np.vstack((np.eye(3),np.zeros(3)))

    def solvegrid(grid,sensors):
        rhs = np.zeros_like(grid)
        blocks = []
        for (g,p,q),r in zip(data,sensors):
            rhs += (p[:,4:] - p[:,:4]@r) @ r[:3].T
            blocks.append((g,r[:3]@r[:3].T))
        def prod(vec):
            z = vec.reshape(-1,3)
            return (z+sum((g@z)@w for g,w in blocks)).ravel()
        op = sl.LinearOperator((n*3,n*3),matvec=prod,dtype=np.float64)
        sol,info = sl.cg(op,rhs.ravel(),x0=grid.ravel(),M=pre,rtol=1e-10,atol=0.,maxiter=120)
        assert info == 0
        return sol.reshape(-1,3)

    def solve_sensor(grid):
        heads = []
        for g,p,q in data:
            a = q.copy()
            z = p.T @ grid
            a[:,:3] += z
            a[:3,:] += z.T
            a[:3,:3] += grid.T @ (g @ grid)
            reg = .005*a[3,3]
            heads.append(np.linalg.solve(a[:4,:4]+reg*np.eye(4),a[:4,4:]+reg*ident))
        return np.asarray(heads)

    r = np.stack([ident]*3)
    grid = np.zeros((n,3))
    old = np.inf
    curve = []
    for step in range(81):
        if step:
            r = solve_sensor(grid)
        grid = solvegrid(grid,r)
        value = 0.
        errors = []
        for (g,p,q),s in zip(data,r):
            rows = np.vstack([s,-np.eye(3)])
            e = np.trace(rows.T@q@rows) + 2*np.sum((p@rows)*(grid@s[:3])) + np.sum(((g@grid)@s[:3])*(grid@s[:3]))
            value += e + .005*q[3,3]*np.sum((s-ident)**2)
            errors.append(float(e/(3*q[3,3])))
        value += np.sum(grid**2)
        assert np.isfinite(value) and value <= old+1e-8
        curve.append(dict(iteration=step,objective=float(value),mse=errors))
        if step and old-value < old*1e-9:
            break
        old = value
    total = np.zeros((N,3))
    total[valid] = grid
    return r,total,curve


def calibrate(root):
    from . import capture
    root = Path(root)
    f = root/'capture.json'
    proof = read(f)
    assert proof['views_sha']==VIEWS_SHA and proof['capture']==sha(capture.__file__)
    assert tuple(proof['train'])==TRAIN and tuple(proof['cameras'])==CAMS
    assert tuple(proof['samples'])==SAMPLES and tuple(proof['pairs'])==PAIRS
    stats = [unpack(root/(c+'.npz'),i,proof) for i,c in enumerate(CAMS)]
    response,grid,curve = solve(stats)
    sensors = []
    for c,r in zip(CAMS,response):
        mat = r[:3]
        assert np.linalg.det(mat)>0 and np.linalg.cond(mat)<5
        sensors.append(dict(camera=c,condition=float(np.linalg.cond(mat)),matrix=mat.tolist(),singular=np.linalg.svd(mat,compute_uv=False).tolist(),
                            bias=(.5-np.full(3,.5)@mat+r[3]).tolist()))
    model = root/'supported.npz'
    if model.exists():
        with np.load(model,allow_pickle=False) as saved:
            assert np.array_equal(grid,saved['grid']) and np.array_equal(response,saved['response'])
    else:
        np.savez(model, grid=grid, response=response)
    result = dict(checkpoint=proof['checkpoint'],source=sha(__file__),views_sha=VIEWS_SHA,
            capture_sha=sha(f),samples=list(SAMPLES),pairs=list(PAIRS),
            training=list(TRAIN),prior=dict(grid=1.,response=.005,sky_diff=.5,offset_px=12),
            sensors={'supported':sensors},models={'supported':sha(model)},iterations=curve)
    save(root/'fit.json',result)
    return result,grid,response
