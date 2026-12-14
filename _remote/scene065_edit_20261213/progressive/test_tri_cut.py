import unittest
from copy import deepcopy
from tri_cut import eligible, valid, allowed


class WindowChoice(unittest.TestCase):
    def setUp(self):
        self.raw=dict(sync_pass=False, limits={"lag":1},timestamp_us=list(range(199)),
                      cameras=["front_left","front","front_right"],
                      sync_failures=[dict(raw=i,camera="front_right",issue="motion_matches_shifted_input",lag=1)
                                     for i in (99,102,103)])
        self.alt=dict(sync_pass=True,sync_failures=[],limits={"lag":1},timestamp_us=list(range(199)),
            first_of_second=111,stream_stats={c:dict(pts_checked=199,timing=dict(suspects=0)) for c in self.raw["cameras"]},
            handover=dict(raw_alerts=deepcopy(self.raw["sync_failures"]),
                joint_mae={str(k):5.+abs(k-111)*.3 for k in range(104,116)}))

    def test_common_cut(self):
        self.assertTrue(eligible(self.raw))
        self.assertEqual(allowed(self.raw),list(range(104,116)))
        self.assertTrue(valid(self.raw,self.alt))

    def test_no_time_or_limit_change(self):
        for key,val in (("sync_pass",False),("first_of_second",99),("limits",{}),("timestamp_us",[])):
            self.assertFalse(valid(self.raw,dict(self.alt,**{key:val})))

    def test_reject_unrelated_or_partial_fix(self):
        self.raw["sync_failures"][0]["issue"]="duplicate_rgb"
        self.assertFalse(eligible(self.raw))
        self.assertFalse(valid(self.raw,self.alt))
        self.raw["sync_failures"][0]["issue"]="motion_matches_shifted_input"
        self.alt["stream_stats"]["front_left"]["timing"]["suspects"]=1
        self.assertFalse(valid(self.raw,self.alt))

    def test_no_single_cut(self):
        self.raw["sync_failures"][0]["raw"]=80
        self.assertFalse(valid(self.raw,self.alt))
        self.assertEqual(allowed(self.raw),[])
        self.raw["sync_failures"][0]["raw"]=65
        self.assertFalse(eligible(self.raw))
