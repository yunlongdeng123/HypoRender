from launch import *
from extend import compile_main
import ast
def run():
    assert not Path('/dev/nvidia0').exists()
    assert mem()>4500000000
    info=bind()
    for p in A.rglob('*.py'):ast.parse(p.read_bytes())
    assert sha(A/'geometry/mass.py')=='031600548610ccb18b45945eefa04336451c659644c0560c34437519510b8f10'
    assert sha(A/'colors/capture.py')=='c68341014f50147e5af2d7cf0a919554c340c07cd8167c26f8b018c96fdf967a'
    assert sha(BASE/'export_extra.py')=='34d2c6e58f707336c3ffe4319b72ed890a7529277cc7b8822252f6367fab3e1e'
    sys.path.insert(0,str(R/'code'))
    import train,torch
    from reset_probe import camera_sets
    import dual,native_rgb,native_eval
    assert train.ROOT==R and not torch.cuda.is_available()
    assert train.route.__globals__['ARM']=='D'
    sets=list(camera_sets());assert len(sets)==13
    assert sum(int(a[-1].sum()) for a in sets if a[0]<100 and a[1].endswith('3'))==4304
    for tag in ('smoke','15k','replay'):
        env=vars(train).copy();exec(compile_main(tag),env)
        for goal,err in [(10000,RuntimeError),(15000,RuntimeError),(15001,ValueError)]:
            sys.argv=['train.py','--phase','formal','--method','SH','--shadow-objective','domain','--until',str(goal),'--output','never']
            try:env['main']()
            except err as x:assert ('CUDA' if goal<15001 else '15K') in str(x)
            else:raise AssertionError()
    save(A/'records/preflight.json',dict(sources=files(),bind=info,boot=boot(),cloud=str(mount()),cpu_only=True,free=mem(),torch=str(torch.__version__),physical_views=len(sets),input_calendar=[10000,15000],replay=[10100,10111],control=REFERENCE))
    print(info['sha256'],boot(),mem())
if __name__=='__main__':run()
