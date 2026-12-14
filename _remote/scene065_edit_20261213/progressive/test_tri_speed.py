"""No CUDA or model loading. Guard input identity, timing gates and rollback."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch

from tri_gpu_cache import identical, cached_attention
from tri_qwen_resident import FixedVAE
import tri_qwen_speed as qspeed


class TestMemory(unittest.TestCase):
    def test_fixed_patch_projection(self):
        import tri_qwen_kernel as k
        class Vision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed=torch.nn.Module()
                self.patch_embed.proj=torch.nn.Conv3d(3,1152,(2,16,16),stride=(2,16,16)).bfloat16()

            def forward(self,x,grid_thw):
                return self.patch_embed.proj(x)

        torch.manual_seed(42)
        vision=Vision()
        pipe=SimpleNamespace(text_encoder=SimpleNamespace(model=SimpleNamespace(visual=vision)))
        obj=k.Projection()
        stats={}
        obj.frame=SimpleNamespace(stats=stats)
        x=torch.randn((6,3,2,16,16),dtype=torch.bfloat16)
        grid=torch.tensor([[1,1,2],[1,1,4]])
        def different(x,w,b=None):
            return torch.zeros((len(x),len(w)),dtype=torch.bfloat16)
        with torch.inference_mode(),patch.object(k.base.Resident,"attach"),patch("torch.cuda.synchronize"), \
             patch("torch.nn.functional.linear",different):
            try:
                obj.attach(pipe,"cuda",torch)
                first=vision(x,grid)
                self.assertEqual(obj.strategy,"half")
                other=x.clone()
                other[0].fill_(7)
                next_output=vision(other,grid)
                self.assertEqual(stats["identical_patches"],4)
                self.assertTrue(torch.equal(first[2:],next_output[2:]))
                self.assertFalse(torch.equal(first[0],next_output[0]))
                other[2,0,0,0,0]+=10
                with self.assertRaisesRegex(ValueError,"Fixed image patches"):
                    vision(other,grid)
            finally:
                obj.frame=None
                obj.close()
            self.assertNotIn("_conv_forward",vars(vision.patch_embed.proj))

    def test_tensor_bits(self):
        for dt in (torch.float32,torch.bfloat16,torch.complex64,torch.complex128):
            a=torch.tensor([0.,1.],dtype=dt)
            self.assertTrue(identical(torch,a,a.clone()))
            self.assertFalse(identical(torch,a,torch.tensor([-0.,1.],dtype=dt)))
            self.assertFalse(identical(torch,a,a.reshape(1,2)))
        self.assertFalse(identical(torch,a,a.real))

    def test_fixed_reference(self):
        inputs=torch.zeros((1,4,1,8,16),dtype=torch.bfloat16)
        g=torch.Generator().manual_seed(42)
        value=FixedVAE(torch)
        key=("static","fixed_road.png","same")
        raw=lambda x,g: x+1
        first,hit=value.encode(key,inputs,g,raw)
        self.assertFalse(hit)
        first.fill_(7)
        second,hit=value.encode(key,inputs.clone(),g,raw)
        self.assertTrue(hit)
        self.assertTrue(torch.equal(second,torch.ones_like(inputs)))
        inputs[:,3,0,2,1]=-0.
        self.assertFalse(value.encode(key,inputs,g,raw)[1])
        self.assertFalse(value.encode(("new",),inputs,g,raw)[1])
        self.assertIsNone(value.encode(None,inputs,g,raw)[1])
        def stochastic(x,gen):
            torch.rand(1,generator=gen)
            return x
        with self.assertRaisesRegex(RuntimeError,"generator"):
            value.encode(("different",),inputs,g,stochastic)

    def test_one_window(self):
        class Tiny:
            dtype=torch.bfloat16
            is_cuda=True
            shape=(1,48360,1536)
            def __init__(self,n):self.n=n
            def numel(self):return 3
            def element_size(self):return 2
            def clone(self):return Tiny(self.n)
        class Attention:
            calls=0
            def forward(self,x,rope):
                self.calls+=1
                return Tiny(x.n+1)
        model=SimpleNamespace(training=False,blocks=[SimpleNamespace(rendering_attention=Attention())
                                                      for _ in range(30)])
        def same(_,a,b):return a.n==b.n
        with torch.inference_mode(),patch("tri_gpu_cache.identical",same):
            for key in (100,300):
                stats=dict(hits=0,misses=0,cache_bytes=0)
                with cached_attention(model,torch,stats,50):
                    for _ in range(50):
                        for i,b in enumerate(model.blocks):
                            out=b.rendering_attention.forward(Tiny(key+i),Tiny(1))
                            self.assertEqual(out.n,key+i+1)
                self.assertEqual((stats["hits"],stats["misses"]),(1470,30))
                self.assertTrue(all("forward" not in vars(b.rendering_attention) for b in model.blocks))
            for key,rope in [(1,0),(0,1)]:
                with self.assertRaisesRegex(RuntimeError,"condition changed"),cached_attention(model,torch,stats,50):
                    a=model.blocks[0].rendering_attention
                    a.forward(Tiny(0),Tiny(0))
                    a.forward(Tiny(key),Tiny(rope))
                self.assertNotIn("forward",vars(a))

    def test_qwen_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"smoke/front/residency.json"
            self.assertFalse(qspeed.allowed(root,"front"))
            qspeed.save(path,dict(ok=True,driver_sha256=qspeed.sha(qspeed.DRIVER),rgb={"70":"abc"},warm_seconds=122))
            rec=dict(camera="front",raw=70,prediction=dict(rgb_sha256="abc",seconds=130))
            gate=dict(verified=True,cold_matches=2,seconds=770,calls=[dict(rec,stage=k) for k in ("smoke","cold")])
            qspeed.save(root/"gate.json",gate)
            self.assertTrue(qspeed.allowed(root,"front"))
            gate["calls"][1]["prediction"]=dict(rgb_sha256="def",seconds=130)
            qspeed.save(root/"gate.json",gate)
            self.assertFalse(qspeed.allowed(root,"front"))
            gate["calls"][1]["prediction"]=dict(rgb_sha256="abc",seconds=119)
            qspeed.save(root/"gate.json",gate)
            self.assertFalse(qspeed.allowed(root,"front"))

    def test_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"smoke/front"
            asset="predictions/raw070/static.png"
            manifest=dict(jobs=[dict(window="raw070",output=asset)])
            queue=root/"queue"
            queue.mkdir()
            (queue/"gpu.lock").touch()
            def rejected(dest,count,session):
                (dest/asset).parent.mkdir(parents=True)
                (dest/asset).write_bytes(b"failed-test")
                raise RuntimeError("test only")
            with patch.object(qspeed.q,"R",root),patch.object(qspeed,"invoke",rejected), \
                 patch.object(qspeed.gpu_queue,"lock"),patch.object(qspeed.gpu_queue,"device",return_value={}), \
                 patch.object(qspeed.c,"inventory",return_value={}),patch.object(qspeed.c,"launch") as fallback:
                qspeed.launch(out,1,{},manifest,{})
                fallback.assert_called_once_with(out,1,False)
                self.assertFalse(qspeed.read(out/"residency.json")["ok"])
                self.assertFalse((out/asset).exists())
                self.assertEqual(len(list(out.glob("sessions/*/unaccepted/"+asset))),1)


if __name__=="__main__":
    unittest.main()
