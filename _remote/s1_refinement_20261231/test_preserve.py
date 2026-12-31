import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.sparse import csr_matrix
from preserve import bifurcate,share

class Preserve(unittest.TestCase):
    def test_mass_and_identity(self):
        rng=np.random.default_rng(89)
        for size in [1,7,31]:
            A=csr_matrix((rng.random((32,size))*(rng.random((32,size))>.7)).astype('f'))
            B=A.copy();B.data*=rng.uniform(-1,1,len(B.data))
            ids=rng.choice(size,max(1,size//3),replace=False)
            C,e=bifurcate(A,B,ids)
            assert e<1e-7
            W=share(A,ids)
            col=rng.random((size,3)).astype('f')
            for M in [C,W]:
                np.testing.assert_allclose(M@np.vstack([col,col[ids]]),A@col,rtol=2e-6,atol=1e-6)
                self.assertEqual(M.shape,(32,size+len(ids)))
            np.testing.assert_allclose(C[:,size:].toarray()-C[:,ids].toarray(),B[:,ids].toarray(),atol=1.e-7)
    def test_sign(self):
        a=csr_matrix(np.eye(4,dtype='f'))
        for sign in [-1,1]:
            m,_=bifurcate(a,a*sign,np.arange(4))
            self.assertEqual(m[:,4:].sum(),4 if sign==1 else 0)
    def test_duplicate(self):
        a=csr_matrix(np.eye(4,dtype='f'))
        with self.assertRaises(AssertionError):bifurcate(a,a,np.array([1,1]))
if __name__=='__main__':unittest.main()
