from fixed import *
# Reuse the exact 5K physical camera readout, extending the checkpoint bound and output path.
src=BASE/'render.py'
assert sha(src)=='908a53da11deffa478c79ca110b14ace10b8eb84f5d79dcb140f2a6b9f38af9b'
text=src.read_text()
def change(x,y):
    global text
    assert text.count(x)==1,x
    text=text.replace(x,y)
change('from isolate import *','from fixed import *')
change('root,r=setup(name)','root,r=G/name,R\n    loaders(out)')
change("phase='replay' if smoke else 'formal'","phase='formal'")
change("counts['smoke']==smoke","not counts['smoke']")
change('from export_extra import run',"run=mod('frozen_extra',BASE/'export_extra.py').run")
change('from appearance.capture import collect',"collect=mod('scale_color',A/'colors/capture.py').collect")
change('from mass import measure',"measure=mod('scale_mass',A/'geometry/mass.py').measure")
change("    assert not b.args.neg_fov","    assert not b.args.neg_fov and b.handoff is None\n    assert step==({'10k':10000,'15k':15000}[name] if not smoke else 5111)")
change("    assert len(views)==","    assert (out/'transform.json').is_file()\n    assert len(views)==")
(A/'render.py').write_text(text)

