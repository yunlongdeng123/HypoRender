"""Opacity-conserving paired weights for inherited parent-depth appearance."""
import numpy as np
from scipy.sparse import csr_matrix
def bifurcate(A,B,sel):
    assert np.array_equal(A.indices,B.indices) and np.array_equal(A.indptr,B.indptr)
    n=A.shape[1]
    assert np.all((sel>=0)&(sel<n)) and len(np.unique(sel))==len(sel)
    lookup=np.full(n,-1,'i');lookup[sel]=np.arange(len(sel),dtype='i')
    children=lookup[A.indices]
    take=children>=0
    loc=np.flatnonzero(take)
    right=(A.data[take]+B.data[take])*.5
    left=A.data[take]-right
    assert np.all(left>=-1.e-7) and np.all(right>=-1.e-7)
    err=float(np.max(np.abs(left+right-A.data[take]),initial=0.))
    assert err<1e-7
    # Rows retain each unselected column and replace selected ones in place.
    cum=np.empty(A.nnz+1,'i')
    cum[0]=0
    np.cumsum(take,dtype='i',out=cum[1:])
    pos=np.arange(A.nnz,dtype='i')+cum[:-1]
    data=np.empty(A.nnz+len(loc),'f');indices=np.empty(len(data),'i')
    indices[pos]=A.indices;data[pos]=A.data
    data[pos[take]]=left;data[pos[take]+1]=right
    indices[pos[take]+1]=n+children[take]
    C=csr_matrix((data,indices,A.indptr+cum[A.indptr]),shape=(A.shape[0],n+len(sel)))
    return C,err
def share(A,sel):
    n=A.shape[1]
    scale=np.ones(n,'f');scale[sel]=.5
    from scipy.sparse import hstack
    left=A.copy();left.data*=scale[A.indices]
    return hstack([left,left[:,sel]],format='csr')
