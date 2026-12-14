"""CPU contract tests with synthetic camera rasters. No GPU gate is produced."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import tri_a3 as flow
import tri_a3_handoff as handoff
from tri_a3 import ref, s, c, q, capture, read, save, sha, surface
from test_a3_reference import FakeScene, fake_launch


class PairedTest(unittest.TestCase):
    def setUp(self):
        drive = Path("D:/worldsim_artifacts")
        temp = tempfile.TemporaryDirectory(dir=drive if drive.is_dir() else None)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.work = self.root/"tri_a3_01"
        self.scene = FakeScene()
        self.source = self.root/"fixed.png"
        q.png(self.source,np.zeros((4,4,3),np.uint8))
        prior = dict(seed=42,num_inference_steps=40,sampling={},model_recipe=dict(runtime={}),
                     jobs=[dict(group="C",layer="static",raw=i,bypass=None,prompt="test") for i in range(199)])
        self.prior = prior
        self.calls = []

        def launch(out,count,rehash):
            self.calls.append((out.name,count))
            fake_launch(out,count,rehash)
            for file in out.glob("predictions/*/static.json"):
                data = read(file)
                data.update(seconds=103.,peak_reserved_gib=19.)
                save(file,data)
            save(out/"hardware/fake.json",dict(gpu="simulated"))

        for obj, key, value in (
                (q,"FIXED",sha(self.source)),(q,"verify_model",lambda b:dict(contents_rehashed=b)),
                (q,"recipe",lambda:(deepcopy(prior),None,self.source)),
                (ref,"_launch",launch),(flow,"hardware",lambda:dict(gpu=dict(gpu="simulated"))),
                (flow.check,"measure",lambda *args,**kwargs:np.zeros((320,480),bool))):
            mock = patch.object(obj,key,value)
            mock.start()
            self.addCleanup(mock.stop)
        self.audit = dict(verified=True,native_sha256="fake",results=[],counts={})
        self.table = {}
        for cam in flow.CAMERAS:
            folder = self.root/"native"/flow.CASE/cam
            rows = {}
            for i in (60,70,76,90):
                row = capture.frame(self.scene,flow.CASE,i,s.CAM.index(cam),
                                     s.edit(s.load(),flow.CASE,i),folder/c.key(i))
                rows[i] = row
                if i==76:
                    dest = self.work/"layers"/cam/c.key(i)
                    flow.supplement(self.scene,folder/c.key(i),dest,row,cam)
                    self.assertNotIn("layers.npz",row["files"])
                    self.assertFalse((folder/c.key(i)/"layers.npz").exists())
            self.table[cam] = rows
            self.audit["counts"][cam] = dict(qwen=3,native=1,supplement=1)
            save(folder/"complete.json",dict(rows=list(rows.values())))

    def prepare(self):
        return flow.prepare(self.work,{cam:list(rows.values()) for cam,rows in self.table.items()},self.audit,True)

    def test_separate_cameras_smoke_resume_and_integrity(self):
        self.prepare()
        gate = flow.smoke(self.work,self.table,self.audit,True)
        self.assertEqual((gate["calls"],gate["cold_matches"],gate["seconds"]),(6,2,618.))
        self.assertEqual(flow.smoke(self.work,self.table,self.audit),gate)
        with patch.object(flow,"MIN_SECONDS",619),self.assertRaisesRegex(ValueError,"600"):
            flow.smoke(self.work,self.table,self.audit)
        self.assertEqual(flow.infer(self.work,1)["front"]["completed"],1)
        out = self.work/"formal/front"
        stage = out/"predictions/raw076/static.png"
        stage.parent.mkdir(parents=True)
        stage.write_bytes(b"interrupted")
        report = flow.infer(self.work,None)
        self.assertEqual([d["new_calls"] for d in report.values()],[2,3])
        self.assertEqual(len(list(out.glob("interrupted/*/raw076/static.png"))),1)
        self.assertEqual(sum(v["new_calls"] for v in flow.infer(self.work,None).values()),0)
        self.assertNotEqual(sha(self.work/"formal/front/assets/raw070/static_model.png"),
                            sha(self.work/"formal/front_right/assets/raw070/static_model.png"))
        row = self.table["front"][60]
        image,info = flow.render_one(self.work,"front",row,out,None,self.audit)
        self.assertEqual(info["route"],"native_no_dominant_a3")
        self.assertEqual(q.pixel_sha(image),row["rgb"])
        stage.with_suffix(".json").write_text("{}")
        with self.assertRaises((KeyError,ValueError)):
            flow.infer(self.work,None)

    def test_layer_drift_and_invalid_job(self):
        self.prior["jobs"][70]["bypass"] = True
        with self.assertRaisesRegex(ValueError,"original"):
            self.prepare()
        self.prior["jobs"][70]["bypass"] = None
        self.prepare()
        path = self.work/"layers/front/raw076/receipt.json"
        row = read(path)
        row["raw"] = 75
        save(path,row)
        with self.assertRaisesRegex(ValueError,"supplementary"):
            self.prepare()

    def test_zero_owner_border_supplement(self):
        class EdgeScene(FakeScene):
            def render(self,raw,cam,**kwargs):
                frame = super().render(raw,cam,**kwargs)
                if not kwargs.get("delete"):
                    frame["owner"] = np.zeros_like(frame["owner"])
                return frame
        scene = EdgeScene()
        for cam,raw in (("front_right",64),("front",112)):
            native = self.root/"native"/flow.CASE/cam/c.key(raw)
            k = s.CAM.index(cam)
            row = capture.frame(scene,flow.CASE,raw,k,s.edit(s.load(),flow.CASE,raw),native)
            self.assertTrue(row["changed"])
            self.assertEqual(row["source"]["4"]["n"],0)
            self.assertTrue(flow.edge.requested(cam,row))
            actual = self.work/"layers"/cam/c.key(raw)
            flow.supplement(scene,native,actual,row,cam)
            out = self.work/"edge-test"/cam
            entry,supp = flow.source_entry(self.work,cam,row)
            job = flow.primary(out,cam,entry,supp,self.prior["jobs"][raw],True)
            q.png(out/job["output"],q.rgb(out/job["primary"]))
            image,info = flow.render_one(self.work,cam,row,out,job,self.audit)
            self.assertTrue(info["edge"])
            self.assertEqual(info["visible_a3_before"],0)
            self.assertEqual(info["target_a3_pixels"],0)
            self.assertLess(info["confidence"],1.)
            self.assertGreater(info["confidence"],0.)
            self.assertEqual(q.pixel_sha(image),row["rgb"])


class CoverageTest(unittest.TestCase):
    def test_both_cameras_and_native_passthrough(self):
        pairs = [dict(raw=i,timestamp_us=i*100000,a3_active=False,front_left=dict(changed=0),
                      front=dict(before=int(i<=101),after=0,offset_ms=55,changed=1),
                      front_right=dict(before=int(i>=66),after=0,offset_ms=65,changed=int(i>=64))) for i in range(199)]
        sequence = dict(pairs=pairs,paired_frames=199)
        outputs = {cam:dict(rows=[dict(raw=r["raw"],timestamp_us=r["timestamp_us"],sha256="x",
                        rgb_sha256="x",native_rgb="x",route="static_c_visible_road" if
                        r[cam]["before"] or flow.edge.edge_support(cam,r["raw"])
                        else "native_no_dominant_a3") for r in pairs]) for cam in flow.CAMERAS}
        self.assertEqual(len(flow.paired_rows(sequence,outputs)),199)
        outputs["front"]["rows"][116]["rgb_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError,"paired"):
            flow.paired_rows(sequence,outputs)
        outputs["front_right"]["rows"].pop()
        with self.assertRaisesRegex(ValueError,"199"):
            flow.paired_rows(sequence,outputs)

    def test_preserve_peer_paint_and_hidden(self):
        native = np.full((320,480,3),90,np.uint8)
        native[220:280,280:340] = 25
        base = native.copy()
        base[220:280,280:340] = 60
        native[235,280:340] = 220
        proposal = np.full_like(native,95)
        proposal[:,90:115] = 190
        protected = np.zeros((320,480),bool)
        protected[220:229,280:340] = True
        dynamic = protected.copy()
        dynamic[260:280,280:340] = True
        image,stats = surface.refine(base,native,proposal,protected,48,dynamic=dynamic)
        self.assertLess(stats["dark_refined"],stats["dark_native"])
        self.assertEqual(stats["added_bright_pixels"]+stats["protected_changed"]+stats["beyond_envelope"],0)
        self.assertTrue(np.array_equal(image[dynamic],native[dynamic]))
        self.assertTrue(np.array_equal(image[235],native[235]))
        self.assertEqual(handoff.temporal((base,base),native,native)["changed_ge16"],0)
        self.assertGreater(handoff.temporal((native,native),native,image)["increased_ge16"],0)

    def test_handoff_selection(self):
        table = {}
        for cam in flow.CAMERAS:
            table[cam] = [dict(raw=i,source={"4":dict(n=int(i<=101 if cam=="front" else i>=66))},
                          changed=int(cam=="front" or i>=64),
                          files={"layers.npz":"synthetic"} if i in ref.RAWS else {}) for i in range(199)]
        counts = flow.edge.counts(table)
        self.assertEqual(sum(r["supplement"] for r in counts.values()),242)
        self.assertEqual((counts["front"]["qwen"],counts["front_right"]["qwen"]),(116,135))
        self.assertEqual(sum(r["edge_calls"] for r in counts.values()),16)
        self.assertEqual(sum(r["native"] for r in counts.values()),147)
        self.assertFalse(flow.edge.requested("front_right",table["front_right"][63]))
        self.assertFalse(flow.edge.requested("front",table["front"][116]))
        self.assertEqual([round(flow.edge.ramp("front",i),3) for i in range(111,117)],
                         [1.,.896,.648,.352,.104,0.])

    @unittest.skipUnless((s.CHECKS.parent/"gpu/checks/a3_pair.json").is_file() and
                         (s.CHECKS.parent/"gpu/media/delete_a3_front_070_qwen.png").is_file(),
                         "Requires local probe PNGs")
    def test_local_six_png(self):
        data = surface.preview(None)
        self.assertEqual(len(data["results"]),6)
        row = data["results"][-1]
        self.assertEqual((row["original_white_band"],row["retained_white_band"]),(1569,0))
        self.assertLess(row["dark_refined"],row["dark_native"])


if __name__=="__main__":
    unittest.main()

