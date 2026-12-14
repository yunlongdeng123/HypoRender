"""Local CPU checks with real calibration and synthetic side-view files."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from test_tri_audit import native_row
import tri_reuse as job
from tri_reuse import audit, run
from tri_observation import CHECKS, MODEL, Scene, digest, proof, read, sha


def row(scene, cam, i):
    item=native_row(scene,cam,i)
    return dict(item,camera=item["camera"].tolist(),K=item["K"].tolist(),changed=0,
                rgb="original",base="original",source={},target={"4":dict(n=0)},
                files={"native.png":"native","owner.png":"owners"})


class Reuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=Scene("creep05")
        cls.creep=Scene("creep10")
        cls.removed=Scene("delete_a3")

    def test_allowlist_and_all_clocks(self):
        self.assertEqual(audit.REUSABLE,dict(creep10=("front_left","front_right"),delete_a3=("front_left",)))
        for scene in (self.creep,self.removed):
            for cam in audit.REUSABLE[scene.case]:
                for i in range(199):
                    audit.equivalent_row(scene,self.original,cam,i,row(scene,cam,i),row(self.original,cam,i))
        for case,cam in (("creep05","front_left"),("delete_a3","front_right"),
                         ("creep10","front"),("right05","front_left")):
            with self.assertRaises(ValueError):
                audit.donor_camera(Path(case+"_full01"),case,cam)

    def test_require_exact_camera_inputs_and_preserve_local_edits(self):
        scene=self.removed
        cam="front_left"
        target=row(scene,cam,170)
        origin=row(self.original,cam,170)
        for changed in (dict(raw=169),dict(exposure=target["exposure"]+.001),dict(camera=origin["K"]),
                        dict(rgb="other"),dict(changed=1),dict(edit=origin["edit"]),dict(source={"x":0}),
                        dict(files={**target["files"],"owner.png":"new_owner"}),
                        dict(files={**target["files"],"native.png":"new_rgb"})):
            with self.assertRaises(ValueError):
                audit.equivalent_row(scene,self.original,cam,170,dict(target,**changed),origin)
        self.assertIn("a3",self.original.state(170)["actors"])
        self.assertNotIn("a3",scene.state(170)["actors"])

    def test_matrix_gate_delegates_only_explicit_request(self):
        module=SimpleNamespace(audit_gate=Mock())
        with patch.dict(sys.modules,tri_fast=module):
            stream=dict(matrix_gate={"proof":"test"})
            audit.check_gate("root","base",stream)
            module.audit_gate.assert_called_once_with("root","base",stream)

    def test_synthetic_package_and_reaudit(self):
        # Mock the upstream renderer and full donor sampler only. Use the real
        # target PNG loader, joined-window checks, video encoder and PTS decode.
        if not (run.CLIPS["recam"].REMOTE_FFMPEG.is_file() or run.shutil.which("ffmpeg")):
            self.skipTest("Integration test requires FFmpeg")
        with TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            cam="front_left"
            scene=self.removed
            root=base/"gpu_runs"/(scene.case+"_full01")
            source=root.parent/"creep05_full01"
            blob={}
            for k,size,value,mode in (("native.png",(480,320),20,"RGB"),("owner.png",(480,320),0,"L"),
                                      ("input.png",(832,480),20,"RGB"),("render.png",(832,480),30,"RGB")):
                image=Image.new(mode,size,value if mode=="L" else (value,)*3)
                image.save(base/k)
                blob[k]=dict(path=str(base/k),sha256=sha(base/k),rgb_sha256=digest(image.tobytes()),
                             width=size[0],height=size[1])
            for run_root,world in ((source,self.original),(root,scene)):
                folder=run_root/"native"/world.case/cam
                rows=[]
                for i in range(199):
                    r=row(world,cam,i)
                    r["rgb"]=r["base"]=blob["native.png"]["rgb_sha256"]
                    for filename in r["files"]:
                        r["files"][filename]=blob[filename]["sha256"]
                    d=folder/f"raw{i:03d}"
                    run.save(d/"receipt.json",r)
                    for filename in r["files"]:
                        (d/filename).write_bytes((base/filename).read_bytes())
                    rows.append(r)
                if run_root==source:
                    source_rows=rows
                run.save(folder/"complete.json",dict(case=world.case,camera=cam,rows=rows,training=0,
                                                     pins="physical",probe=False,checkpoint=MODEL))
            h=sha(folder/"complete.json")
            done=dict(receipts={cam:h},binding="physical")
            run.save(root/"complete.json",done)
            pin=dict(case=scene.case,camera=cam,method="native",root=str(root),checkpoint=MODEL,
                     native_sha256=h,source_sha256=h,capture_sha256=sha(root/"complete.json"))
            gate=source/"tri"/cam/"gate.json"
            run.save(gate,dict(synthetic=True))
            windows={}
            for start in (0,78):
                inputs,frames=[],[]
                for j in range(121):
                    i=start+j
                    key=f"raw{i:03d}"
                    inputs.append(dict(key=key,raw=i,camera=cam,step=j,timestamp_s=i/10,
                                       source=blob["input.png"],condition=blob["input.png"],
                                       input_sha256=blob["native.png"]["sha256"]))
                    frames.append(dict(blob["render.png"],key=key))
                windows[start]=inputs,frames
            stream=dict(windows=[dict(start=s,receipt_sha256="synthetic") for s in windows],
                        gate=str(gate),gate_sha256=sha(gate),hardware={},container="test",code=run.code(),
                        dependencies=read(CHECKS/"preprocessing.json")["dependencies"],
                        smoke_seconds=700,formal_steps=100,legacy=False,native_sha256="origin")
            run.save(gate.parent/"stream.json",stream)
            raw_hash=hashlib.sha256()
            for _ in range(199):
                raw_hash.update(bytes([30])*(832*480*3))
            donor=SimpleNamespace(cam=cam,folder=source/"native"/"creep05"/cam,native=source_rows,
                                  scene=self.original,root=source,base=source,windows=windows,stream=stream,
                                  digest=sha(gate.parent/"stream.json"),frame=Mock(),
                                  finish=lambda:dict(input_rgb_sha256=raw_hash.hexdigest()))
            donor.join=run.combine(dict(pin,case="creep05"),[y for _,y in windows.values()],gate)
            with patch.object(job,"HERE",base),patch.object(audit,"checks",return_value=(done,scene)), \
                 patch.object(run,"native_check",return_value=pin),patch.object(audit,"donor_camera",return_value=donor):
                video=job.package(root,cam)
                self.assertEqual(donor.frame.call_count,199)
                report=audit.single(root,cam)["report"]
                self.assertEqual(report["reuse"],video["reuse"])
                self.assertEqual(report["reuse"]["window_frames"],242)
                self.assertEqual(report["reuse"]["target_states_sha256"],proof(scene.state_sha))
                self.assertNotEqual(report["reuse"]["target_states_sha256"],report["reuse"]["states_sha256"])
                self.assertEqual(report["pts_checked"],199)
                bad=windows[78][0][0]
                bad["timestamp_s"]+=.1
                with self.assertRaises(ValueError):
                    audit.Camera(root,scene,cam,done)
                bad["timestamp_s"]=7.8
                path=root/"tri"/cam/"stream.json"
                altered=read(path)
                altered["reuse"]["stream_sha256"]="other"
                run.save(path,altered)
                with self.assertRaises(ValueError):
                    audit.Camera(root,scene,cam,done)


if __name__=="__main__":
    unittest.main()
