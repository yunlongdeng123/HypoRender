"""Force a new kernel check whenever the reference switches to a visible-only crop."""
from stream import Streaming,official

class Switch(Streaming):
    def attach(self,pipe,cuda,torch):
        super().attach(pipe,cuda,torch)
        def before(module,inputs):
            if self.frame.stats['layer']=='a17_upper':
                self.previous=None
                self.strategy=None
        self.hooks.append(pipe.text_encoder.register_forward_pre_hook(before))

if __name__=='__main__':
    runner=Switch()
    old=official.denoise_residency
    official.denoise_residency=runner.denoise_residency
    try:
        rc=official.main()
    finally:
        official.denoise_residency=old
        runner.close()
    raise SystemExit(rc)

