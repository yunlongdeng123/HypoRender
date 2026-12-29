"""Restore the Q05 actor scales unchanged. Restore the low center LR and absolute-step capacity policy."""
import hashlib,os,sys
from pathlib import Path
A=Path(__file__).resolve().parent
B=A.parent
OLD=B.parent/'s1_h35_20261227'
J13=Path('/root/autodl-tmp/_wsjob')/B.name
historical=OLD/'scale_z/train_z.py'
pin='b09d4e5c9f419e8d792966172a7f57d8dc0afdc4abbabb5df4071945ea3792eb'
assert __debug__ and hashlib.sha256(historical.read_bytes()).hexdigest()==pin
sys.path.insert(0,str(B))
def bind():
    src=historical.read_text()
    def edit(before,after):
        nonlocal src
        assert src.count(before)==1,before
        src=src.replace(before,after)
    edit("Z = HERE.parent / 'coord'","Z = OLD / 'coord'")
    edit("JOB = J / 'trials/z1/job'","JOB = J13 / 'Q05/job'")
    edit("out.is_relative_to(J.parent)","out.is_relative_to(J13/'scale_z')")
    edit("prefix='train_z_check_',dir=J.parent","prefix='knn_check_',dir=HERE")
    edit("return dict(child=sha(__file__),binding=binding",
         "return dict(child=sha(__file__),upstream=pin,staged=sha(B/'staged.py'),actor_scale=sha(B/'actor_scale.py'),position_lr=sha(B/'position_lr.py'),binding=binding")
    edit("    tr=child['install'](out,out)","""    tr=child['install'](out,out)
    import position_lr
    assert Path(position_lr.__file__).resolve()==B/'position_lr.py'
    # Native canonicalize still initializes the temporary model during setup.
    # Restored actor scales must be loaded exactly, without re-running Q05's 3NN.
    assert tr.ResearchActors.canonicalize.__module__=='editable_models'
    assert 'actor_scale' not in sys.modules
    position_lr.install(tr,out)
    import staged
    assert Path(staged.__file__).resolve()==B/'staged.py'
    staged.install(tr,out)
    assert tr.native.densify._staged""")
    edit("        probe.install(b)","""        xyz,=[g for g in b.dynamic.optimizer.param_groups if g['name']=='xyz']
        expected=math.exp(math.log(.00016)+(math.log(.0000016)-math.log(.00016))*min(1,b.step/30000))
        assert math.isclose(float(xyz['lr']),expected,rel_tol=1.e-8),(b.step,xyz['lr'],expected)
        save(out/'lr_parent.json',dict(step=b.step,lr=xyz['lr'],expected=expected,source=sha(B/'position_lr.py')))
        probe.install(b)""")
    edit("    tr.main()\n    audit(opt,info)","""    tr.main()
    audit(opt,info)
    import checkpoint
    r=read(out/'verified_z.json')
    state=checkpoint.load(Path(r['checkpoint']))
    xyz,=[g for g in state['dynamic'][14]['param_groups'] if g['name']=='xyz']
    expected=math.exp(math.log(.00016)+(math.log(.0000016)-math.log(.00016))*min(1,r['last']/30000))
    assert math.isclose(float(xyz['lr']),expected,rel_tol=1.e-8),(r['last'],xyz['lr'],expected)
    save(out/'lr_end.json',dict(step=r['last'],lr=xyz['lr'],expected=expected,source=sha(B/'position_lr.py')))""")
    ns=dict(__name__='position_extension',__file__=str(A/'child.py'),B=B,OLD=OLD,J13=J13,pin=pin)
    exec(compile(src,str(historical),'exec'),ns)
    return ns
if __name__=='__main__':bind()['main']()
