"""World-Z-only D comparison. Reuse the untouched sampler, losses, budget and restart checks."""
from assemble import J,R,old,base,I,pins,sys,os,Path,sha,read,save
import types,inspect,hashlib
A=Path(__file__).resolve().parent
G=J/'trials';PLAN=J/'D/build.json'
def compile_module(src,replacements,ns):
    for left,right in replacements:
        assert src.count(left)==1,left
        src=src.replace(left,right)
    exec(compile(src,ns['__file__'],'exec'),ns)
def inputs():
    assert read(PLAN)==pins()
    assert sha(I/'cpu.json')=='d5b6991f4aaf037419a27fbb2807c069f6f57bfa2c2e18bac4c64e45ebdc3dc7'
    cpu=read(I/'cpu.json')['pins']
    for n,h in cpu['files'].items(): assert sha(I/n)==h
    for n,h in base.UNTOUCHED.items():assert sha(base.BASE/n)==h
    return dict(source=sha(__file__),plan=sha(PLAN),base=sha(I/'cpu.json'),export=sha(base.H/'render.py'),
          fixed=sha(base.HI/'fixed.py'),readout=sha(A/'readout_coord.py'),offsets=sha(J/'scene/offsets.json'))
def configure():
    base.A=A;base.G=G;base.R=R;base.PLAN=PLAN
    base.freeze=inputs
    assert base.D==old.parent and base.BASE==old.parent/'job'
def on_source(model,receipt,contract):
    import torch,numpy as np
    cfg=read(R/'config_C.json')
    meta=read(cfg['capture_box_receipt'])
    assert not model.optimizer.state and model.surgery is None
    assert receipt['optimizer_updates']==0 and receipt['rows_before']==meta['native_seed_count']
    assert receipt['mask_sha256']==sha(cfg['capture_box_mask'])==meta['native_mask_sha256']
    assert torch.equal(model.research_uid,model._sgcm_lineage_ids)
    uid=read(A/'source_probe.json')['uid']
    hit=torch.where(model.research_uid==uid)[0]
    assert len(hit)==1
    with np.load(cfg['capture_box_mask']) as f:
        ref=f['xyz_model'][uid]
    q=model.get_xyz[hit[0]].detach().cpu().numpy()
    np.testing.assert_allclose(q,ref,atol=1.e-6,rtol=0)
    m=model._scaling[hit[0]].detach().exp().cpu().numpy()/model.bank.scale
    assert np.isfinite(m).all() and (m>0).all()
    return dict(plan_sha=contract,source='GPU_NATIVE_WORLD_Z',changed_groups=[],optimizer_updates=0,
         uid=int(uid),xyz=q.tolist(),sigma_m=m.tolist(),before_parameters=receipt['retained_parameter_sha256'])
def child():
    configure()
    ns=dict(__name__='world_z_stage',__file__=str(I/'train_stage.py'),on_source=on_source)
    text=(I/'train_stage.py').read_text()
    left=text[text.index('        plan=sigma_only.load_plan'):text.index('        return receipt')]
    compile_module(text,[
        ('    assert fx.R==R and Path(fx.__file__)==HI/\'fixed.py\'',"    assert fx.R==D/'runtime' and Path(fx.__file__)==HI/'fixed.py'\n    fx.R=R"),
        (left,"        report=on_source(model,receipt,sha_plan)\n        save(out/'init_applied.json',report)\n        hit.append(report)\n        print('COORDINATE_PROBE',report['uid'],report['sigma_m'],flush=True)\n"),
        ("assert read(out/'loaded_protocol.json')==read(BASE/'formal_R/loaded_protocol.json')",
         "expect=dict(read(BASE/'formal_R/loaded_protocol.json'),static_initial_points=456460,static_initial_body_exclusions=18617)\n        assert read(out/'loaded_protocol.json')==expect"),
        ('import sigma_only','')],ns)
    return ns
def controller():
    configure()
    ns=dict(__name__='coord_driver',__file__=str(I/'driver.py'))
    txt=(I/'driver.py').read_text()
    left=txt[txt.index("        assert m['source']=='GPU_NATIVE_STEP_0'"):txt.index("    save(out/'audit.json'")]
    compile_module(txt,[(left,"""        assert m['source']=='GPU_NATIVE_WORLD_Z' and m['plan_sha']==sha(PLAN)
        assert m['before_parameters']==read(out/'capture_box_initialization.json')['retained_parameter_sha256']
        assert m['changed_groups']==[] and m['optimizer_updates']==0
        record['seed']=m
"""),("str(A/'train_stage.py'),root.parent.name","str(A/'run_coord.py'),'child',root.parent.name"),
        ("name='D_sigma_only'","name='D_world_z'")],ns)
    return ns
def check():
    import numpy as np
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not (G/'ready.json').exists()
    G.mkdir(parents=True,exist_ok=True)
    ns=child();ctrl=controller()
    import torch
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
    out=G/'check'
    out.mkdir(exist_ok=True)
    tr=ns['install'](out,out)
    assert tr.ROOT==R and tr.route.__module__=='route'
    assert ns['R']==ctrl['R']==R and ctrl['G']==G
    cfg=read(R/'config_C.json')
    meta=read(cfg['capture_box_receipt'])
    with np.load(cfg['capture_box_mask']) as f:
        expected=np.where(~f['remove'])[0]
        assert len(expected)==meta['native_seed_count']-meta['newly_removed']
        assert hashlib.sha256(expected.astype('i8').tobytes()).hexdigest()==meta['kept_lineage_i64_sha256']
    assert not torch.cuda.is_initialized()
    ns['compiled_export']()
    for k in ('formal_R','formal_SH'):
        path=base.BASE/k
        assert ctrl['R']==R
        # The checked code reads only hashes of inputs for the NEW world and never starts training here.
        sys.argv=base.argv(out,k)
        try:tr.main()
        except RuntimeError as exc:assert 'CUDA' in str(exc),exc
        else:raise RuntimeError('no-GPU guard not reached')
    rec=dict(status='CPU_PLAN_VERIFIED',pins=inputs(),rows_after=len(expected),cfg=read(A/'changes.json'),
        control='D 480x320 at 5K with original scale initializer. One per-frame Z applied to all sources before fitting. No radius rule.',
        training_updates=0,series='World Z only. Only the earlier paired comparison used sigma rescaling.')
    save(G/'ready.json',rec);save(A/'preflight.json',rec)
    print(rec['status'],len(expected),sha(PLAN))
if __name__=='__main__':
    act,*args=sys.argv[1:]
    if act=='check':check()
    elif act=='child':child()['entry'](*args)
    elif act=='all':
        assert len(args)==1 and os.environ['S1_INIT_ACTION']=='all'
        controller()['execute'](args[0],'all')
    else:raise SystemExit('unknown entry')

