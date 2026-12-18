"""CPU regression checks for the scene-065 identity triage."""
import json
import unittest

from priority import HERE, generate, group


class TestPriority(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result=generate()

    def test_partition_and_replay(self):
        self.assertEqual(json.loads((HERE/"priority.json").read_bytes()),self.result)
        names=[n for members in self.result["groups"].values() for n in members]
        self.assertEqual(len(names),34)
        self.assertEqual(len(set(names)),34)
        self.assertEqual(self.result["summary"]["with_bank"],16)

    def test_selective_recovery(self):
        g=self.result["groups"]
        self.assertEqual(g["recover"],["pedestrian_31","a27"])
        self.assertEqual(g["occlusion_review"],["a8","a14","a21"])
        self.assertNotEqual(group(0,True,True,False,True,False,False),"recover")
        self.assertNotEqual(group(7,True,True,False,True,True,False),"recover")
        for name in g["recover"]:
            item=self.result["targets"][name]
            self.assertEqual(item["gaussians"],0)
            plan=item["plan"]
            self.assertTrue(set(plan["observed"])<=set(plan["four"]))
            self.assertEqual(len(plan["four"]),4)
            self.assertTrue(all(b-a>=2 for a,b in zip(plan["four"],plan["four"][1:])))
            self.assertEqual(plan["clip"][1]-plan["clip"][0]+1,17)

    def test_shift_and_occlusion(self):
        d=self.result["targets"]
        self.assertEqual(d["pedestrian_31"]["right10"]["unblocked_during_shift"],75)
        self.assertEqual(d["a27"]["right10"]["labelled_during_shift"],0)
        self.assertEqual(d["a27"]["plan"]["blocked_centres_in_clip"],[193,194,195])
        self.assertEqual(d["a18"]["blocked_by"]["197"]["front"],["a22"])
        self.assertEqual(d["a23"]["right10"]["unblocked_without_owner"],[[38,51]])
        rays=d["a23"]["log_rays_over_target_owner_gaps"]
        self.assertEqual(rays["foreground"],rays["total"])


if __name__=="__main__":
    unittest.main()
