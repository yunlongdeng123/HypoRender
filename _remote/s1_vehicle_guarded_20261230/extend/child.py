"""Restore the V05 actor scales unchanged. Restore the low center LR and absolute-step capacity policy."""
import hashlib,os,sys
from pathlib import Path
A=Path(__file__).resolve().parent
B=A.parent
OLD=B.parent/'s1_h35_20261227'
J13=Path('/root/autodl-tmp/_wsjob')/B.name
historical=OLD/'scale_z/train_z.py'
pin='b09d4e5c9f419e8d792966172a7f57d8dc0afdc4abbabb5df4071945ea3792eb'
assert __debug__ and hashlib.sha256(historical.read_bytes()).hexdigest()==pin
E=B.parent/'s1_vehicle_timing_20261229'/'early'
sys.path[:0]=[str(E),str(B)]
import early_rgb
assert Path(early_rgb.__file__).resolve()==E/'early_rgb.py'
def bind():
    src=historical.read_text()
    def edit(before,after):
        nonlocal src
        assert src.count(before)==1,before
        src=src.replace(before,after)
    edit("Z = HERE.parent / 'coord'","Z = OLD / 'coord'")
    edit("JOB = J / 'trials/z1/job'","JOB = J13 / 'V05/job'")
    edit("out.is_relative_to(J.parent)","out.is_relative_to(J13/'scale_z')")
    edit("prefix='train_z_check_',dir=J.parent","prefix='knn_check_',dir=HERE")
    edit("return dict(child=sha(__file__),binding=binding",
         "return dict(child=sha(__file__),upstream=pin,growth=growth.source_pins(),early_sha=sha(E/'early_rgb.py'),lineage_sha=sha(E/'lineage.py'),prune_proxy_sha=sha(E/'prune_proxy.py'),design=sha(E.parent/'design.json'),grid_audit=sha(B/'grid_audit.py'),staged=sha(B/'staged.py'),actor_scale=sha(B/'actor_scale.py'),position_lr=sha(B/'position_lr.py'),binding=binding")
    edit("    tr=child['install'](out,out)","""    tr=child['install'](out,out)
    import position_lr
    assert Path(position_lr.__file__).resolve()==B/'position_lr.py'
    # Native canonicalize still initializes the temporary model during setup.
    # Restored actor scales must be loaded exactly, without re-running any initialization hooks.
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
    src=early_rgb.adapt_extension(src,'B6')
    # Install once in the common path so --check exercises identical bindings.
    edit("    early_rgb.install(tr,'B6',extension=True)\n","")
    edit('    tr.dual=dual',"""    tr.dual=dual
    import lineage
    assert Path(lineage.__file__).resolve()==E/'lineage.py'
    grid=early_rgb.install(tr,'B6',extension=True)
    lineage.install(tr,'B6',out)
    import growth
    growth.install(tr,out)
    assert tr.native.densify._guarded
    assert tr._timing_rgb is grid is tr.dual
    assert grid.first==500 and grid.arm=='B6' and grid.base is dual
    assert tr.native.densify._staged and tr.native.densify._uid_ledger""")
    edit("    rec=dict(status='CPU_PASS',sources=pins", """    rec=dict(status='CPU_PASS',arm='B6-guarded',first_960=500,rgb=[960,640],geometry=[480,320],lineage=True,sources=pins""")
    edit("            stats=row['stats']", """            stats=row['stats']
            assert stats['grid_arm']=='B6' and stats['rgb_phase']=='SH' and stats['rgb_first_960']==500
            assert (stats['geometry_width'],stats['geometry_height'])==(480,320)""")
    import growth
    ns=dict(growth=growth,__name__='position_extension',E=E,early_rgb=early_rgb,__file__=str(A/'child.py'),B=B,OLD=OLD,J13=J13,pin=pin)
    exec(compile(src,str(historical),'exec'),ns)
    return ns
if __name__=='__main__':bind()['main']()
