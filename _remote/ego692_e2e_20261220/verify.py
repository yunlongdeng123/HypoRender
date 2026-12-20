"""Analytic controls, data contract and replay check. No neural imports."""
from batch import *
from score import track,rollout,PHYS,T
import tempfile
def main():
    assert not __debug__ is False
    v=4.
    a=rollout(v,np.zeros(12))
    np.testing.assert_allclose(a[:,0],v*T,atol=1e-9)
    np.testing.assert_allclose(track(v,a[50::50,:2])[0],a,atol=1e-9)
    stop=rollout(6.,np.tile([-6.,0.],6))
    np.testing.assert_allclose(stop[100:,0],3.,atol=1e-9)
    assert stop[:,3].min()>=0 and stop[-1,3]==0
    accel=rollout(v,np.tile([3.,0.],6),3)
    assert abs(accel[-1,0]-(3*v+1.5*2.97**2))<1e-6
    assert rollout(v,np.tile([0.,.1],6))[-1,1] > 0
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'raw070.json'
        x=json.loads((BASE/'full/raw070.json').read_bytes())
        x['state']['pedestrian']=True
        p.write_text(json.dumps(x))
        try: load(70,Path(td))
        except ValueError as err: assert str(err)=='sensor schema'
        else: raise RuntimeError('labels were exposed')
    # Same clock, different kinematics. This assertion tests the encounter,
    # not that any neural model passes the task.
    checks=scores([BASE/'cpu/stp3/70.json'])
    obs=checks['samples'][0]
    assert obs['log']['contact_s'] is None and 2.6<obs['coast']['contact_s']<2.9
    repeat=plan_diff(read(BASE/'cpu/stp3/70.json'),read(BASE/'cpu/stp3/70_replay.json'))
    assert repeat<1e-4
    bad=dict(results=[dict(raw=k,bounded=dict(first_error=.6,tracking_error=.2)) for k in ANCHORS])
    assert len(gate(bad,0.))==4 and len(gate(bad,.06))==5
    dump(BASE/'cpu/tests.json',dict(constant_speed=True,stop_distance_m=round(stop[-1,0],5),
        left_turn=True,acceleration=True,labels_rejected=True,log_gap_m=obs['log']['min_gap'],
        coast_contact_s=obs['coast']['contact_s'],stp3_cold_max_delta_m=repeat,failed_gate_rejected=True))
if __name__=='__main__':main()
