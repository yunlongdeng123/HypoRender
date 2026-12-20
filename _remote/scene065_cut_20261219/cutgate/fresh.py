"""A target-specific appearance guide must not inherit any visual caches from another frame."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fullq'))
from stream import Projection,Streaming,official
Base=Projection if '--cap-gib' in sys.argv and float(sys.argv[sys.argv.index('--cap-gib')+1])>=20 else Streaming
class Fresh(Base):
    def attach(self,pipe,cuda,torch):
        super().attach(pipe,cuda,torch)
        def clear(module,inputs):
            self.previous=None
            self.strategy=None
        self.hooks.append(pipe.text_encoder.register_forward_pre_hook(clear))
if __name__=='__main__':
    runner=Fresh()
    old=official.denoise_residency
    official.denoise_residency=runner.denoise_residency
    try:
        rc=official.main()
    finally:
        official.denoise_residency=old
        runner.close()
    raise SystemExit(rc)
