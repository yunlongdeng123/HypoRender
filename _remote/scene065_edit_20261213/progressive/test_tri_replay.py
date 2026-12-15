"""Mask boundary, receipt routing and timing integrity. No GPU/SSH required."""
import unittest
import numpy as np
from copy import deepcopy
import tri_a3_replay as replay
from tri_receive import folder


class Replay(unittest.TestCase):
    def test_delta(self):
        n=np.full((60,90,3),48,np.uint8)
        b=n.copy()
        b[36:48,25:65]=100
        b[4,1]+=1
        t=np.full_like(b,125)
        w=np.zeros(n.shape[:2],bool)
        w[29,68]=True
        out=replay.tight(n,b,w,t)
        np.testing.assert_array_equal(out[36:48,25:65],t[36:48,25:65])
        np.testing.assert_array_equal(out[4,1],t[4,1])
        np.testing.assert_array_equal(out[29,68],t[29,68])
        np.testing.assert_array_equal(out[15:18,:],n[15:18,:])
        self.assertTrue((out[30,40]>n[30,40]).all() and (out[30,40]<t[30,40]).all())
        t[34:36,35:51]=n[34:36,35:51]
        out=replay.tight(n,b,w,t)
        self.assertFalse(np.any((out!=n)&(t==n)))

    def test_empty(self):
        x=np.zeros((70,90,3),np.uint8)
        np.testing.assert_array_equal(replay.tight(x,x,x[:,:,0]>0,x+99),x)

    def test_stream_roots(self):
        self.assertTrue(folder("delete_a3","front_right").endswith("full02"))
        self.assertTrue(folder("delete_a3").endswith("full02"))
        for cam in ("front","front_left"):
            self.assertTrue(folder("delete_a3",cam).endswith("full01"))
        self.assertTrue(folder("stop_back10","front").endswith("full02"))
        self.assertTrue(folder("left05","front").endswith("full01"))

    def test_window_provenance(self):
        from tri_report import verified_costs
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        from schedule import sha
        with tempfile.TemporaryDirectory() as d,patch("tri_report.META",Path(d)):
            w=dict(start=78,steps=50,mode="formal",cuda_s=1272.,peak_bytes=123,
                   execution=dict(mode="window_local_attention",hits=1470,vae_hits=1))
            path=Path(d)/"proof.json"
            path.write_text(json.dumps(dict(container="x",verified=True,formal_steps=100,windows=[w])))
            s=dict(camera="front",case="left05",stream_sha256=sha(path),**w)
            speed=dict(hardware=dict(container="x"),recam_windows=[s])
            release=dict(cases=dict(left05=dict(streams=dict(front=dict(receipt=path.name,stream_sha256=sha(path))))))
            self.assertEqual(verified_costs(speed,release),([],[s]))
            for k,v in (("stream_sha256","unrelated"),("start",0),("cuda_s",0)):
                forged=deepcopy(speed)
                forged["recam_windows"][0][k]=v
                with self.assertRaises((RuntimeError,ValueError,AssertionError)):
                    verified_costs(forged,release)
