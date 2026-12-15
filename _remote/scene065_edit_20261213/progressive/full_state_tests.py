"""CPU regression tests for the original-time transaction and recovery path.

Run with: python -B -m unittest full_state_tests
To also emit a compact receipt: python -B full_state_tests.py FILE.json
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import unittest
import numpy as np

import full_state as f


class ReplayTests(unittest.TestCase):
    facts = {}

    @classmethod
    def setUpClass(cls):
        cls.s = f.Scene()
        cls.facts.update(scene=cls.s.pin,scene_sha256=cls.s.identity,
                         code={p.name:f.sha(p) for p in (Path(f.__file__),Path(__file__))})

    def test_log_and_exposure_binding(self):
        s=self.s
        g=f.na.g.source()
        poses=np.asarray([[v[c]["T_map_camera"] for c in f.CAM] for v in s.camera])
        K=np.asarray([[v[c]["K"] for c in f.CAM] for v in s.camera])
        np.testing.assert_array_equal(poses,g["poses"])
        np.testing.assert_array_equal(K,g["K"])
        self.assertEqual(s.stamps,g["stamps"])
        rows=0
        for i in range(199):
            x=s.compile(s.request(i)).read()
            self.assertFalse(x["deleted"] or x["anchor_edits"])
            self.assertEqual(x["views"],s.camera[i])
            self.assertEqual("a20" in x["unknown"],i==0)
            self.assertEqual(set(x["actors"]),set(s.base[i]))
            self.assertFalse(set(x["actors"]) & set(x["unknown"]))
            for j,name in enumerate(g["names"]):
                box=g["boxes"][i,j]
                if np.isnan(box[0]):
                    self.assertIn(name,x["unknown"])
                    continue
                a=x["actors"][name]
                T=np.asarray(a["pose"])
                np.testing.assert_allclose(np.r_[T[:2,3],T[:2,0],a["dims"][:2]],
                                           np.r_[box[:2],np.cos(box[2]),np.sin(box[2]),box[3:]],
                                           atol=1e-10,rtol=0)
                rows+=1
        self.facts["binding"]=dict(poses=597,intrinsics=597,timestamps=199,
            non_ego_observations=rows,physical_aliases=len(s.ids),timing_us=[int(j) for j in
            [np.min(np.diff(s.stamps)),np.max(np.diff(s.stamps))]],a20_unknown=[0])

    def test_rollback_and_retry(self):
        s=self.s
        e=f.Episode(s)
        for _ in range(70):e.step()
        prior=e.snapshot()
        baseline=f.Episode.restore(s,prior)
        expected=baseline.step()
        invalid={
            "missing_pose":lambda r:r["actors"]["a20"].pop("pose"),
            "non_numeric":lambda r:r["actors"]["a3"]["pose"][1].__setitem__(1,True),
            "nan":lambda r:r["actors"]["a9"]["pose"][0].__setitem__(3,np.nan),
            "rotation":lambda r:r["actors"]["ego"]["pose"][0].__setitem__(0,3.),
            "inactive_with_pose":lambda r:r["actors"]["a9"].update(active=False),
            "active_not_boolean":lambda r:r["actors"]["a7"].update(active=1),
            "two_sources":lambda r:r["actors"]["a9"].update(log_pose=s.base[70]["a9"]),
            "conflicting_log":lambda r:r["actors"]["a20"].update(source="log"),
            "extra_alias":lambda r:r["actors"].update(A20=f.removed()),
            "wrong_alias":lambda r:r["actors"].update(a999=f.removed()),
            "missing_passive":lambda r:r["actors"].pop("a0"),
            "no_asset":lambda r:r["actors"]["a0"].update(source="controlled"),
            "delete_ego":lambda r:r["actors"].update(ego=f.removed()),
            "wrong_timestamp":lambda r:r.update(timestamp_us=r["timestamp_us"]+1),
            "wrong_raw":lambda r:r.update(raw=69),
            "wrong_scene":lambda r:r.update(scene_sha256="f"*64),
            "wrong_clock_type":lambda r:r.update(timestamp_us=float(r["timestamp_us"])),
            "overridden_camera":lambda r:r.update(views=s.camera[70])}
        rejected={}
        for name,mutate in invalid.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as err:e.step(mutate=mutate)
                rejected[name]=str(err.exception)
                self.assertEqual(e.snapshot(),prior)
                retry=f.Episode.restore(s,e.snapshot())
                self.assertEqual(retry.step(),expected)
                self.assertEqual(retry.snapshot(),baseline.snapshot())
        self.assertEqual(e.step(),expected)
        self.assertEqual(e.snapshot(),baseline.snapshot())
        self.facts["rejected_and_exact_retry"]=rejected

    def test_snapshot_damage(self):
        e=f.Episode(self.s)
        for _ in range(71):e.step()
        old=e.snapshot()
        for key in ["world","controller","rng","tracks","scene"]:
            obj=json.loads(old)
            obj["content"][key]=None
            with self.assertRaises(ValueError):f.Episode.restore(self.s,f.pack(obj))
        for key in ["scene","views"]:
            obj=json.loads(old)
            b=obj["content"]
            if key=="views":b["world"]["views"]["front"]["K"][0][0]+=1
            else:b["scene"]="0"*64
            obj["sha256"]=f.digest(b)
            with self.assertRaises(ValueError):f.Episode.restore(self.s,f.pack(obj))
        self.assertEqual(old,e.snapshot())
        self.facts["corrupt_snapshots_rejected"]=7

    def test_order_recovery_and_repeatability(self):
        s=self.s
        evidence={}
        for branch in ("combined","log"):
            direct=f.Episode(s,branch)
            rev=f.Episode(s,branch)
            other=f.Episode(s,branch,seed=43)
            history=[]
            changes=[]
            checkpoints={0:direct.snapshot()}
            for i in range(199):
                c,actions=direct.step()
                self.assertEqual((c,actions),rev.step(reverse=True))
                self.assertEqual(direct.snapshot(),rev.snapshot())
                if other.step()[0]!=c:changes.append(i)
                state=c.read()
                state["actors"].clear()
                self.assertTrue(c.read()["actors"])
                record=[c.sha256,f.digest(actions),f.digest(direct.snapshot())]
                history.append(record)
                if i in (0,57,99,197,198):checkpoints[i+1]=direct.snapshot()
            restored=0
            for start,data in checkpoints.items():
                e=f.Episode.restore(s,data)
                for row in history[start:]:
                    c,a=e.step()
                    self.assertEqual([c.sha256,f.digest(a),f.digest(e.snapshot())],row)
                    restored+=1
                self.assertEqual(e.snapshot(),direct.snapshot())
                with self.assertRaises(ValueError):e.step()
                self.assertEqual(e.snapshot(),direct.snapshot())
            self.assertEqual(bool(changes),branch=="combined")
            evidence[branch]=dict(history=f.digest(history),first_difference=None,
                start_raw=list(checkpoints),recovered_steps=restored,reversed_steps=len(history),
                distinct_seed_changed=len(changes),states=f.digest([x[0] for x in history]),
                actions=f.digest([x[1] for x in history]),snapshot_next100=f.digest(checkpoints[100]))
        self.facts["recovery"]=evidence

    def test_concurrent_publication(self):
        s=self.s
        episode=f.Episode(s)
        def read_or_advance(i):
            if i%2:
                blob=episode.snapshot()
                return "snapshot",json.loads(blob)["content"]["next"],f.digest(blob)
            c,_=episode.step(reverse=bool(i%4))
            return "commit",c.read()["raw"],c.sha256
        with ThreadPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(read_or_advance,range(398)))
        ref=f.Episode(s)
        expected={("snapshot",0):f.digest(ref.snapshot())}
        for i in range(199):
            expected["commit",i]=ref.step()[0].sha256
            expected["snapshot",i+1]=f.digest(ref.snapshot())
        self.assertEqual(sorted(i for kind,i,_ in results if kind=="commit"),list(range(199)))
        for kind,i,h in results:self.assertEqual(h,expected[kind,i])
        self.assertEqual(episode.snapshot(),ref.snapshot())
        self.facts["concurrency"]=dict(workers=6,commits=199,snapshots=199,partial_reads=0)


if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("usage: full_state_tests.py FILE.json")
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ReplayTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
    path=Path(sys.argv[1])
    path.write_bytes(f.pack(dict(schema="scene065.full_state_tests.v1",verified=True,
                                 cpu_only=True,tests=result.testsRun,**ReplayTests.facts)))
