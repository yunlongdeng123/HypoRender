"""Isolate lateral actuation, keeping visual longitudinal control closed and collision geometry fixed."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'live'))
import loop,run
from world import h,read,write
class Straight(run.Tracker):
    def command(self,pose,v,elapsed,dt):
        result=super().command(pose,v,elapsed,dt)
        predicted=result['steer']
        self.steer=0.
        return dict(result,requested_steer=predicted,steer=0.)
def main():
    assert __debug__
    run.Tracker=Straight
    def save(p,x):
        if p.name=='settings.json':
            x['args']['lateral_control']='fixed_zero_steer'
            x['codes']['trackerlab/gpu20/straight.py']=h(Path(__file__).read_bytes())
        write(p,x)
    loop.write=save
    if sys.argv[1]=='export':
        import export_live
        for item in sys.argv[2:]:
            name,label=item.split('/')
            meta=read(loop.J/'work'/name/'settings.json')
            assert meta['args']['lateral_control']=='fixed_zero_steer'
            assert meta['codes']['trackerlab/gpu20/straight.py']==h(Path(__file__).read_bytes())
            export_live.export(name,label)
    else:
        assert sys.argv[1].startswith('sd_straight')
        loop.main()
if __name__=='__main__':main()
