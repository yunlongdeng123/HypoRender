"""Expose the exact same already-built static state to the extra training term."""
from fixed import *
import inspect,textwrap
def install_front(train):
    import rendering
    from front.loss import add_front
    cls=rendering.FullRenderer
    assert train.FullRenderer is cls
    src=textwrap.dedent(inspect.getsource(cls.render))
    key='if training and getattr(cam,"camera_name","")=="CAM_FRONT_RIGHT":'
    assert src.count(key)==1 and "out['_surface_state']=s" in src
    src=src.replace(key,'if training and getattr(cam,"camera_name","") in ("CAM_FRONT_RIGHT","CAM_FRONT"):')
    d={}
    exec(compile(src,str(R/'code/rendering.py'),'exec'),vars(rendering),d)
    cls.render=d['render']
    train.add_front=add_front
