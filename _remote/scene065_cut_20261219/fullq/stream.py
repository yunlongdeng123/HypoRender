"""Unchanged frozen solver, weights, pixels and steps. Stream DiT blocks during a shared GPU probe."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scene065_edit_20261213/metric/progressive'))
from motion_proj.worldsim_v9 import reference_inference as official
from tri_qwen_kernel import Projection
import accelerate

class Streaming(Projection):
    def attach(self,pipe,cuda,torch):
        # Same model precision. The original text encoder already streams modules.
        # Keep the hook from moving the entire DiT before the first denoising pass.
        transformer=pipe.transformer
        accelerate.cpu_offload(transformer,execution_device=cuda,offload_buffers=True)
        def keep_offloaded(device):
            assert device==cuda
            return transformer
        transformer.to=keep_offloaded
        try:
            super().attach(pipe,cuda,torch)
        finally:
            del transformer.to
        print('DiT CPU streaming active',flush=True)

if __name__=='__main__':
    runner=Streaming()
    old=official.denoise_residency
    official.denoise_residency=runner.denoise_residency
    try:
        rc=official.main()
    finally:
        official.denoise_residency=old
        runner.close()
    raise SystemExit(rc)

