"""Test the actual scene-065 RGB grid using a synthetic CPU renderer only."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

os.environ["CUDA_VISIBLE_DEVICES"]=""
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
for v in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[v]="1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import all_rgb as a
import torch

torch.set_num_threads(1)
R=a.W/"s1_h35_20261227/coord/D/runtime"
sys.path[:0]=[str(p) for p in (R/"code",R/"base_code",R/"engine",a.H,a.E)]
import native_rgb,dual,early_rgb


class Render:
    handoff=None
    shadow_start=2001
    def __init__(self,i):
        self.step=i
        self.arm=self.method="SH" if i>2000 else "R"
        self.shadow_enabled=i>=2001

    def render(self,cam,time_shift,training):
        assert training
        self._pass(cam,None)
        self._pass(cam,None)
        self._pass(cam,None)
        shape=(3,cam.image_height,cam.image_width)
        return dict(render=torch.zeros(shape),depth=torch.zeros(1,320,480),viewspace_points=torch.zeros(3,3))

    def _pass(self,c,state):
        z=torch.zeros(3,c.image_height,c.image_width)
        return z,None,None,1,torch.zeros(3,3)

    def env(self,v):
        return v


def exercise():
    try:
        a.install(NS())
    except RuntimeError as e:
        assert "early_rgb.install" in str(e)
    else:
        raise AssertionError("missing grid")
    grid=early_rgb.Grid("B6",dual)
    tr=NS(dual=grid,_timing_rgb=grid)
    physical=native_rgb.get_physical_rgb
    legacy=native_rgb.get_rgb
    info=a.install(tr)
    assert a.install(tr)==info and physical is native_rgb.get_physical_rgb
    assert grid.base.get_rgb is dual.get_rgb is native_rgb.get_rgb is a.get_rgb
    paths=0
    for c in a.CAMS:
        for i in (0,4,79,194,198):
            rgb=a.get_rgb(i,c)
            if i%5!=4:
                assert torch.equal(legacy(i,c),rgb)
            elif c!=a.CAMS[0]:
                assert torch.equal(rgb,physical(i,c))
            else:
                assert not torch.equal(rgb,physical(i,c))
            assert rgb.shape==(3,640,960)
        for step in (499,500,2000,2001):
            b=Render(step)
            cam=NS(raw=79,camera_name=c,image_width=480,image_height=320,
                   legacy_front=c==a.CAMS[0],grid=torch.zeros(2),fx=520.,fy=520.,cx=238.,cy=164.,
                   timestamp=0.,full_proj_transform=None,get_world_directions=lambda _:torch.zeros(3,640,960))
            lo,hi=grid.paired(b,cam,None)
            assert (hi is None)==(step<500)
            paths+=1
    for bad in (-1,199,True):
        try:
            a.get_rgb(bad,a.CAMS[0])
        except ValueError:
            continue
        raise AssertionError("invalid raw")
    assert not torch.cuda.is_initialized()
    print("RGB_GRID_CPU_PASS",paths,info)


if __name__=="__main__":
    exercise()
