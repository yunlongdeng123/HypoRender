"""CPU regression checks. No SSH, network, CUDA, weights or released artifacts are modified."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json

import numpy as np
from PIL import Image

from schedule import CAM, edit, sha
from tri_audit import Scene, processed, verify_clock, visual
from tri_observation import png, proof, recam_K, Observations, SCHEMA, MODEL


def native_row(scene, cam, i):
    v=scene.photos[i,cam]
    T=np.array(v["T_source_world_from_camera"])
    T[:3,3]+=scene.origins[i]+scene.plan[i]["ego_delta_map_m"]
    K=np.array(v["K"])
    K[:2,2]-=.5
    op=edit(scene.plans,scene.case,i)
    return dict(raw=i,exposure=v["model_timestamp"],camera=T,K=K,gold_error=0,
                edit=dict(actor="a3",remove=True) if op["delete"] else op)


class Triplet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.removed=Scene("delete_a3")
        cls.ego=Scene("right05")
        cls.leading=Scene("creep05")

    def test_raw_binding(self):
        for scene in (self.removed,self.ego,self.leading):
            for i in range(199):
                state=scene.state(i)
                self.assertEqual(proof(state),scene.state_sha[i])
                self.assertEqual("a3" in state["actors"],scene is not self.removed)
                self.assertEqual("a0" in state["actors"],i>=50)
                delta=state["edit"]["a9_delta"]
                xyz=state["actors"]["a9"]["xyz_map_m"]
                expected=self.removed.state(i)["actors"]["a9"]["xyz_map_m"]
                np.testing.assert_allclose(xyz,np.add(expected,delta),atol=1e-9,rtol=0)
                for cam in CAM:
                    row=native_row(scene,cam,i)
                    view=scene.calibration(i,cam,row)
                    self.assertEqual(view["model_timestamp"], row["exposure"])

    def test_wrong_cam_pose_or_time(self):
        for cam in CAM:
            row=native_row(self.ego,cam,99)
            for problem in (dict(raw=98),dict(exposure=row["exposure"]+.01),
                            dict(camera=row["camera"]+.05),dict(K=row["K"]+1),
                            dict(edit=dict(actor="a3",remove=True))):
                with self.assertRaises(ValueError):
                    self.ego.calibration(99,cam,dict(row,**problem))
            with self.assertRaises(ValueError):
                self.ego.calibration(99,CAM[(CAM.index(cam)+1)%3],row)

    def test_rectification(self):
        K=np.array([[500,0,249.5],[0,520,159.5],[0,0,1.]])
        rgb=np.random.default_rng(65).integers(0,256,(320,480,3),dtype=np.uint8)
        from recam_stage import sampler
        np.testing.assert_array_equal(processed(rgb),np.asarray(sampler.prep.processed(Image.fromarray(rgb))))
        np.testing.assert_allclose(recam_K(K)[:2,2],[250*832/480-.5,160*555/320-.5-38])
        with TemporaryDirectory() as folder:
            p=Path(folder)/"raw099.png"
            Image.fromarray(processed(rgb)).save(p)
            h=sha(p)
            self.assertFalse(png(p,h).flags.writeable)
            Image.new("RGB",(832,480),"red").save(p)
            with self.assertRaises(ValueError):
                png(p,h)

    def test_join_camera_mismatch(self):
        for start in (0,78):
            for j in range(121):
                raw=start+j
                item=dict(width=832,height=480)
                row=dict(camera="front",source=item,condition=item,input_sha256="A",
                         key=f"raw{raw:03d}",raw=raw,timestamp_s=raw/10,step=j)
                verify_clock(row,start,j,"front","A")
                for problem in (dict(camera="front_right"),dict(raw=raw+1),dict(step=j+1),
                                dict(key="raw999"),dict(timestamp_s=raw/10+.1),
                                dict(input_sha256="B"),dict(condition=dict(width=800,height=480))):
                    with self.assertRaises(ValueError):
                        verify_clock(dict(row,**problem),start,j,"front","A")

    def test_lag_and_id(self):
        rng=np.random.default_rng(65)
        native=rng.uniform(20,220,(120,208,3)).astype("f")
        frames=[np.roll(native,i*4,axis=1) for i in range(5)]
        for i in range(5):
            item=visual.lag_score(frames,frames[i]+3.,2)
            self.assertEqual(item["mismatch"],i!=2)
            if i!=2:
                self.assertEqual(item["lag"],i-2)
        self.assertIsNone(visual.lag_score([native]*5,native,2))
        current=dict(zip(CAM,frames))
        self.assertFalse(visual.camera_score("front",current,frames[1])[1])
        self.assertIn("possible_camera_swap_front_right",visual.camera_score("front",current,frames[2])[1])

    def test_observation_requires_pass_and_preserves_physics(self):
        # Sparse mock read for the approved index only. Real release checks
        # all 597 PNGs and MP4s in tri_audit before publishing the receipt.
        scene=self.removed
        def save(path,obj):
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(json.dumps(obj))
            return sha(path)
        with TemporaryDirectory() as tmp,patch("tri_observation.Scene",return_value=scene):
            root=Path(tmp).resolve()
            audit=dict(run=root.name,schema=SCHEMA,checkpoint=MODEL,cameras=list(CAM),verified=True,
                       frames=199,offline_only=True,sync_pass=True,cross_view_pass=False,
                       case=scene.case,scene_binding=scene.scene,states_sha256=proof(scene.state_sha),streams={})
            receipt=root/"audit.json"
            save(receipt,audit)
            with self.assertRaises(ValueError):
                Observations(root,receipt)
            for j,cam in enumerate(CAM):
                folder=root/"native"/scene.case/cam
                owner=folder/"raw080"/"owner.png"
                owner.parent.mkdir(exist_ok=True,parents=True)
                Image.new("L",(480,320),0).save(owner)
                rgb=root/(cam+".png")
                Image.new("RGB",(832,480),(30+j,30,30)).save(rgb)
                row=native_row(scene,cam,80)
                row.update(camera=row["camera"].tolist(),K=row["K"].tolist(),files={"owner.png":sha(owner)})
                native=save(folder/"complete.json",dict(rows=[None]*80+[row]))
                joined=save(root/"outputs"/scene.case/(cam+".json"),
                            dict(rows=[None]*80+[dict(raw=80,path=str(rgb),sha256=sha(rgb))]))
                stream=dict(case=scene.case,camera=cam,checkpoint=MODEL,verified=True,
                            native_sha256=native,joined_sha256=joined)
                audit["streams"][cam]=save(root/"tri"/cam/"stream.json",stream)
            save(receipt,audit)
            data=Observations(root,receipt,review_only=True)
            self.assertFalse(data[80]["audit_pass"])
            audit["cross_view_pass"]=True
            save(receipt,audit)
            data=Observations(root,receipt)
            frame=data[80]
            self.assertTrue(frame["audit_pass"] and frame["offline_only"])
            self.assertFalse(frame["causal"])
            self.assertNotIn("a3",frame["world_state"]["actors"])
            for j,cam in enumerate(CAM):
                self.assertEqual(frame["views"][cam]["rgb"][0,0,0],30+j)
                self.assertFalse(frame["views"][cam]["rgb"].flags.writeable)
            for bad in (-1,199,True,80.0):
                with self.assertRaises(IndexError):
                    data[bad]
            Image.new("RGB",(832,480),"red").save(rgb)
            with self.assertRaises(ValueError):
                data[80]

    def test_corrupt_overlap(self):
        # An analytic far-field radiance function on the true camera rays.
        for side in visual.SIDES:
            d={}
            for cam in CAM:
                calib=self.ego.calibration(58,cam,native_row(self.ego,cam,58))
                x,y=np.meshgrid(np.arange(416),np.arange(240))
                rays=np.stack([x,y,np.ones_like(x)],axis=-1)@np.linalg.inv(visual.grid(calib["K"])).T
                rays=rays@calib["T_map_camera"][:3,:3].T
                unit=rays/np.linalg.norm(rays,axis=2,keepdims=True)
                pattern=np.asarray(110+50*np.sin(unit*np.array([31,65,80])),np.float32)
                d[cam]=dict(**calib,owner=np.zeros_like(x),native=pattern,source=pattern,output=pattern)
            other=d[visual.SIDES[1-visual.SIDES.index(side)]]
            clean,errors=visual.pair_score(d["front"],d[side],side,other)
            self.assertFalse(errors)
            self.assertGreater(clean["matches"],200)
            bad=dict(d[side],output=d[side]["output"]+50)
            faulty,errors=visual.pair_score(d["front"],bad,side,other)
            self.assertEqual(faulty["matches"],clean["matches"])
            self.assertIn("static_overlap",errors)
            unsupported=dict(d[side],owner=np.full_like(x,10))
            self.assertEqual(visual.pair_score(d["front"],unsupported,side,other)[1],["no_native_overlap"])


if __name__=="__main__":
    unittest.main()
