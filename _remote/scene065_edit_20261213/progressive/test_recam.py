"""CPU contract tests with synthetic control receipts. No model, CUDA or job queue."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recam_stage as st
from recam_stage import save, read, sha, sampler


class MockRun:
    """Simulate only the manifest and selection logic under a temporary directory."""
    def __init__(self, root, name, seconds=305.):
        self.root = root
        self.seconds = seconds
        self.jobs = []
        self.pin = dict(case=name, hardware={"fixture":True}, front="a"*64,
                        dependencies={"fixture":True}, code=st.code())
        save(root/"recam_binding.json", self.pin)

    def sample(self, mode, start, repeat):
        self.jobs.append((mode, start, repeat))
        case = self.pin["case"]
        folder = st.work(self.root, case, start)
        pair = folder/"inputs/pair.json"
        phase, steps = st.policy(mode)
        frame = self.root / f"fixture_{start}.png"
        if not frame.exists():
            Image.new("RGB", (2,2), (start,start,start)).save(frame)
        digest = sha(frame)
        rows = [dict(step=i, raw=start+i, key=f"raw{start+i:03d}", timestamp_s=(start+i)/10,
                     source={"sha256":digest}, condition={"sha256":digest}) for i in range(121)]
        st.immutable(pair, dict(root=str(self.root), route=st.ROUTE, case=case, camera="front", method="native",
                                raw_start=start, code=st.code(), lateral_offset_m=0., rows=rows, fps=10,
                                checkpoint_sha256=st.MODEL, input_sha=self.pin["front"],
                                raw_capture_sha=self.pin["front"]))
        elapsed = self.seconds/steps
        ident = dict(pair_sha256=sha(pair), case=case, route=st.ROUTE, camera="front", method="native",
                     raw_start=start, dependencies=self.pin["dependencies"], code=st.code(),
                     checkpoint_sha256=st.MODEL, offset_m=0, seed=0, steps=steps)
        proof = dict(phase=phase, identity=ident, status="DYNAMIC_RECAM_WINDOW_COMPLETE",
                     hardware=self.pin["hardware"], pair_path=str(pair), finite_model_outputs=steps,
                     peak_reserved_bytes=1, optimizer_updates=0, video={"frames":121},
                     calls=[dict(cuda_seconds=elapsed) for _ in range(steps)],
                     real_cuda_sampling_seconds=sum([elapsed]*steps),
                     frames=[dict(key=x["key"], path=str(frame), sha256=digest, rgb_sha256=digest) for x in rows])
        if mode == "restore":
            prior = st.location(folder, "smoke", repeat)/"complete.json"
            proof.update(cold_restore_all_frame_hashes_equal=True, cold_restore_receipt_sha256=sha(prior))
        save(st.location(folder, mode, repeat)/"complete.json", proof)
        return st.receipt(self.root, self.pin, mode, start, repeat)

    def run(self, phase):
        st.review(self.root, self.pin, phase, True)
        st.execute(self.root, phase, self.pin, self.sample)


class StageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig = (sampler.ROUTE, sampler.CASES, sampler.code)
        st.configure()

    @classmethod
    def tearDownClass(cls):
        sampler.ROUTE, sampler.CASES, sampler.code = cls.orig

    def test_cases(self):
        self.assertEqual(set(st.CASES), set(st.schedule.load())-{"delete_a3"})
        for k in ("delete_a3","log","a7_delete","ego_right_1"):
            with self.assertRaises(ValueError):
                st.order(k)
        a,b = st.parent.windows()
        self.assertEqual(len(set(a) & set(b)), 43)
        self.assertEqual(set(a+b), set(range(199)))

    def test_capture_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            prep, ready = root/"preprocessing.json", root/"ready.json"
            plans = st.schedule.load()
            case = "right05"
            save(prep, dict(verified=True, checkpoint=st.MODEL, cases=list(st.CASES),
                            source_is_condition=True, vendor_lateral_offset_m=0., dependencies={}, code=st.code(),
                            evidence={"fixture":True}))
            save(ready, dict(verified=True, preprocessing=sha(prep)))
            save(root/"binding.json", dict(case=case, ready=sha(ready), hardware={}, container="fixture",
                                          probe=False, previous="b"*64))
            pins = sha(root/"binding.json")
            refs = {}
            for cam in st.schedule.CAM:
                marker = root/"native"/case/cam/"complete.json"
                info = dict(pins=pins, case=case, camera=cam, checkpoint=st.MODEL, probe=False,
                            rows=[dict(raw=i, edit=st.schedule.edit(plans, case, i), gold_error=0,
                                       files={"native.png":"a"*64}) for i in range(199)])
                save(marker, info)
                refs[cam] = sha(marker)
            done = dict(verified=True, probe=False, case=case, binding=pins, checkpoint=st.MODEL,
                        images=597, training=0, receipts=refs)
            save(root/"complete.json", done)
            def fixture_sha(path):
                return "a"*64 if Path(path).name == "native.png" else sha(path)
            with patch.object(st,"PREP",prep), patch.object(st,"READY",ready), \
                    patch.object(st,"sha",fixture_sha), patch.object(st,"evidence",return_value={"fixture":True}):
                pin = st.binding(root)
                series, original, h, base = sampler.source(root,case,"front","native")
                self.assertEqual((len(series),original,h,base), (199,{},pin["front"],pin["front"]))
                save(root/"complete.json", dict(done, probe=True))
                with self.assertRaises(ValueError):
                    st.binding(root)
                save(root/"complete.json", done)
                info["rows"][58]["edit"]["ego_delta"] = [0.,0.,0.]
                save(marker, info)
                refs[cam] = sha(marker)
                save(root/"complete.json", done)
                with self.assertRaises(ValueError):
                    st.binding(root)

    def test_controller(self):
        for case, starts in (("creep05",(78,0)), ("left05",(0,78))):
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                run = MockRun(root,case)
                for phase in ("smoke","first","finish"):
                    with self.assertRaises(ValueError):
                        st.review(root,run.pin,phase,False)
                    run.run(phase)
                self.assertEqual(run.jobs, [("smoke", starts[0], 0), ("restore", starts[0], 0),
                                            ("entry", starts[1], 0), ("formal", starts[0], 0),
                                            ("formal", starts[1], 0)])
                joined = read(root/"outputs"/case/"front.json")
                self.assertEqual(len(joined["rows"]),199)
                self.assertEqual(joined["cut_mae"],78.)
                self.assertEqual(joined["overlap_mae"],[78.]*43)
                self.assertIn("fixture_0.png",joined["rows"][98]["path"])
                self.assertIn("fixture_78.png",joined["rows"][99]["path"])
                self.assertEqual(read(root/"gate.json")["engineering_steps"],25)
                self.assertEqual(read(root/"recam_complete.json")["formal_steps"],100)

    def test_duration_and_extension(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = MockRun(root,"stop_back10",110.)
            run.run("smoke")
            self.assertEqual([x["repeat"] for x in read(root/"gate.json")["pairs"]],[0,0,1])
            self.assertEqual(read(root/"gate.json")["engineering_steps"],73)
            self.assertFalse(any(x[0]=="formal" for x in run.jobs))
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = MockRun(root,"creep10",50.)
            with self.assertRaisesRegex(ValueError,"Insufficient"):
                run.run("smoke")
            self.assertFalse((root/"gate.json").exists())

    def test_replay_and_finish_guards(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = MockRun(root,"right025")
            run.run("smoke")
            with self.assertRaisesRegex(FileNotFoundError,"recam_review_first.json"):
                run.run("finish")
            save(root/"recam_review_first.json", dict(previous="wrong", reviewed=True))
            with self.assertRaisesRegex(ValueError,"Missing smoke review"):
                run.run("finish")
            path = st.work(root,"right025",0)/"restore/complete.json"
            proof = read(path)
            proof["frames"][56]["rgb_sha256"] = "d"*64
            save(path, proof)
            with self.assertRaisesRegex(ValueError,"Cold replay mismatch"):
                run.run("first")
            self.assertFalse((root/"recam_first.json").exists())

    def test_native_offset_and_clock(self):
        with TemporaryDirectory() as tmp:
            run = MockRun(Path(tmp).resolve(),"right05")
            proof,_ = run.sample("smoke",0,0)
            for k,v in (("offset_m",.5), ("seed",1), ("raw_start",78), ("steps",50)):
                bad = dict(proof, identity=dict(proof["identity"], **{k:v}))
                with self.subTest(k=k), self.assertRaises(ValueError):
                    st.inspect(run.root,bad,run.pin,"smoke",0)
            for value in (float("inf"),float("nan"),0.):
                with self.assertRaises(ValueError):
                    st.inspect(run.root,dict(proof,real_cuda_sampling_seconds=value),run.pin,"smoke",0)


if __name__ == "__main__":
    unittest.main()
