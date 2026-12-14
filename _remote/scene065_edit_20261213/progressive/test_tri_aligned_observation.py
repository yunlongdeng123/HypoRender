"""Synthetic PNGs with scene-065 poses. Never modifies a real release."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from test_tri_audit import native_row
from tri_aligned_observation import AlignedObservations
from tri_observation import CAM, COUNT, MODEL, SCHEMA, Scene, digest, proof, sha


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))
    return sha(path)


class CorrectedReadback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=root=Path(cls.tmp.name).resolve()/"delete_a3_full01"
        root.mkdir()
        cls.scene=s=Scene("delete_a3")
        cls.original=root/"tri"/"audit.json"
        folder=root/"tri"/"align04"
        cls.audit=folder/"audit.json"
        cls.raw=dict(case=s.case,run=root.name,verified=True,schema=SCHEMA,checkpoint=MODEL,
                     offline_only=True,causal=False,cameras=list(CAM),frames=COUNT,scene_binding=s.scene,
                     states_sha256=proof(s.state_sha),streams={},sync_pass=True,cross_view_pass=False)
        cls.manifests={}
        cls.indices={}
        cls.images=[]
        owner=root/"mask.png"
        Image.new("L",(480,320),0).save(owner)
        for j,cam in enumerate(CAM):
            native=root/"native"/s.case/cam
            rgb=folder/cam/"color.png"
            rgb.parent.mkdir(parents=True)
            image=Image.new("RGB",(832,480),(33+j,46,99))
            image.save(rgb)
            cls.images.append(digest(image.tobytes()))
            source,aligned=[],[]
            index=rgb.parent/"frames.json"
            for i in range(COUNT):
                r=native_row(s,cam,i)
                source.append(dict(r,camera=r["camera"].tolist(),K=r["K"].tolist(),files={"owner.png":sha(owner)}))
                target=native/f"raw{i:03d}"/"owner.png"
                target.parent.mkdir(parents=True)
                os.link(owner,target)
                target=rgb.parent/f"raw{i:03d}.png"
                os.link(rgb,target)
                aligned.append(dict(raw=i,path=str(target),sha256=sha(rgb)))
            h=write(native/"complete.json",dict(rows=source))
            # No readable raw RGB fallback is available.
            joined=write(root/"outputs"/s.case/(cam+".json"),dict(rows=[{} for _ in source]))
            cls.raw["streams"][cam]=write(root/"tri"/cam/"stream.json",
                    dict(case=s.case,camera=cam,checkpoint=MODEL,verified=True,native_sha256=h,joined_sha256=joined))
            cls.manifests[cam]=dict(case=s.case,camera=cam,rows=aligned)
            cls.indices[cam]=write(index,cls.manifests[cam])
        cls.doc=dict(cls.raw,cross_view_pass=True,accepted=True,raw_audit_sha256=write(cls.original,cls.raw),
                     aligned=cls.indices)

    def setUp(self):
        write(self.original,self.raw)
        for cam in CAM:
            write(self.audit.parent/cam/"frames.json",self.manifests[cam])
        write(self.audit,self.doc)

    def test_full_cli(self):
        cmd=[sys.executable,"-B",Path(__file__).with_name("tri_aligned_observation.py"),self.root,self.audit]
        result=json.loads(subprocess.check_output(cmd))
        s=self.scene
        rows=[[i,s.timestamps[i],s.state_sha[i],*self.images] for i in range(COUNT)]
        self.assertEqual(result,dict(case=s.case,offline_only=True,count=COUNT,audit_pass=True,
                                    frames_sha256=proof(rows),audit_sha256=sha(self.audit)))
        frame=AlignedObservations(self.root,self.audit)[145]
        self.assertNotIn("a3",frame["world_state"]["actors"])
        self.assertEqual(list(frame["views"]),list(CAM))
        self.assertFalse(frame["causal"])

    def test_flags_and_binding(self):
        for invalid in (dict(sync_pass=False),dict(cross_view_pass=False),dict(raw_audit_sha256=None),
                        dict(streams=dict(self.raw["streams"],front="0"*64)),dict(causal=True)):
            write(self.audit,dict(self.doc,**invalid))
            with self.assertRaises(ValueError):
                AlignedObservations(self.root,self.audit)
        changed=write(self.original,dict(self.raw,sync_pass=False))
        write(self.audit,dict(self.doc,raw_audit_sha256=changed))
        with self.assertRaises(ValueError):
            AlignedObservations(self.root,self.audit)

    def test_frame_binding_and_png(self):
        path=self.audit.parent/"front"/"frames.json"
        for problem in (dict(raw=146),dict(path=self.manifests["front_left"]["rows"][145]["path"]),
                        dict(sha256="0"*64)):
            manifest=deepcopy(self.manifests["front"])
            manifest["rows"][145].update(problem)
            receipt=dict(self.doc,aligned=dict(self.indices,front=write(path,manifest)))
            write(self.audit,receipt)
            with self.assertRaises(ValueError):
                AlignedObservations(self.root,self.audit)[145]


if __name__=="__main__":
    unittest.main()
