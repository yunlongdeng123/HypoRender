import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from optics import *
from scipy.sparse import csr_matrix
import unittest

class Optics(unittest.TestCase):
    def test_front(self):
        size,(dx,dy,var),m=shape_stats(np.array([[0.,0.,10.]]),np.diag([.05,.1,.2])[None],np.diag([100,100,1]))
        np.testing.assert_allclose(size[0,:2],[.55,1.3])
        np.testing.assert_allclose([dx[0],dy[0],var[0]],[0.,0.,.04])
        np.testing.assert_allclose([m['short_cm'][0],m['ratio'][0]],[5.,.25])
    def test_conditional(self):
        L=np.array([[.3,.1,.08],[-.2,0.,.2],[.15,.2,.5]])
        J=np.array([[25.,0.,-2.5],[0.,32.,6.4],[0.,0.,1.]])
        C=J@L@L.T@J.T+np.diag([.3,.3,0])
        S=C[2,:2]@np.linalg.inv(C[:2,:2])
        _,(x,y,v),_=shape_stats(np.array([[10.,-25.6,4.]]),L[None],np.diag([100.,128.,1.]))
        np.testing.assert_allclose([x[0],y[0],v[0]],[*S,C[2,2]-S@C[:2,2]])
    def test_two_layers(self):
        cloud=np.array([[0.,0.,4.],[1.,0.,6.]])
        A=csr_matrix([[.4,.4],[.7,0.]])
        cond=np.zeros((3,2));cond[2]=.04
        out,mu=rays(A,cloud,np.ones((1,2),bool),cond,{})
        np.testing.assert_allclose(mu,[5.,4.])
        np.testing.assert_allclose(out['neff'],[2.,1.])
        np.testing.assert_allclose(out['peak'],[.5,1.])
        np.testing.assert_allclose(out['depth_cm']**2,[10400,400])
    def test_arms(self):
        L=np.diag([2.,1.,3.])[None]
        np.testing.assert_allclose(tighten(L,'thinner'),np.diag([2.,.5,3.])[None])
        np.testing.assert_allclose(tighten(L,'smaller'),.8*L)
        A=csr_matrix([[.2,.6],[0.,0.]])
        np.testing.assert_allclose(concentrate(A,np.eye(2)),[[.08,.72],[0.,0.]])
        np.testing.assert_allclose(concentrate(A,np.ones((2,3))),[[.8]*3,[0.]*3])
if __name__=='__main__':unittest.main()
