"""Controlled duration extension with unchanged D optimizer and supervision."""
import ast
from fixed import *
def compile_main(kind):
    path=R/'code/train.py'
    assert sha(path)==TRAIN
    text=path.read_text()
    def replace(x,y):
        nonlocal text
        assert text.count(x)==1,x
        text=text.replace(x,y)
    replace("cli.phase=='formal' and cli.until>10000","cli.phase=='formal' and cli.until>15000")
    replace("This revision stops at10K;20K is not in the current contract.","This extension ends at 15K.")
    replace("else [2000,5000,10000,20000]","else "+str([2000,5000,10000,15000,20000]+([10100] if kind=='smoke' else [])))
    replace("    engineering=cli.phase in", "    after_restore(b,cli)\n    engineering=cli.phase in")
    replace("        milestones=[600,", "        passive_check(b,step)\n        milestones=[600,")
    replace("p=render_pair(cam,static,dynamic,args,env,time_shift=shift,training=True) if cli.method=='C20' else b.render(cam,time_shift=shift,training=True)", "p,hi=dual.paired(b,cam,shift)")
    replace("routed,env_loss,bg=confidence_routed_rgb(p,info,args,confidence,cam)", "rgb,routed,env_loss,bg=dual.losses(hi,cam,info,args,result,confidence,stats)")
    replace("if not historical_front(cam):routed=add_road_gradient(p,cam,routed,stats)", "loss=non_rgb+rgb")
    replace("routing_backward(loss,non_rgb+routed,env_loss,b,p)", "dual.backward(loss,non_rgb+routed,env_loss,b,p,hi,stats);del hi")
    main,=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='main']
    return compile(ast.fix_missing_locations(ast.Module(body=[main],type_ignores=[])),str(path),'exec')
def args(kind,parent,out,until,minimum):
    info=verify(parent)
    assert not out.exists()
    assert (kind,info['step'],until) in [('smoke',10000,10111),('replay',10100,10111),('15k',10000,15000)]
    assert (kind=='smoke')==(minimum>0)
    if kind in ('smoke','15k'):assert Path(parent)==START and info['sha256']==PIN
    if kind=='replay':assert parent==G/'engineering/smoke/complete_010100.pt'
    return ['train.py','--method','SH','--phase','formal','--shadow-geometry','R','--shadow-objective','domain',
            '--checkpoint-only','--resume',str(parent),'--until',str(until),'--output',str(out),'--min-seconds',str(minimum)]
def after_restore(b,cli):
    import gc,ctypes
    from reset_probe import install
    assert b.handoff is None and b.shadow_enabled and b.bank.enabled_residual and b.shadow_variant=='domain'
    assert not b.args.neg_fov and b.static.active_sh_degree>=2
    cache(b.out)
    root=W/'S1_front3_vehicle_box_only_20261210/ops'
    mod0=mod('state_check',root/'run_front3.py')
    previous=sys.path[:];probe=b.out/'restore_probe_complete.pt'
    try:counts=mod0.equal_saved_state(cli.resume,probe)
    finally:sys.path[:]=previous
    assert counts['tensors']>0 and counts['arrays']>0
    gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
    save(b.out/'roundtrip.json',dict(equal=counts,parent=sha(cli.resume),restored=sha(probe),step=b.step))
    assert b.step in (10000,10100)
    save(b.out/'hires.json',dict(inputs=sha(A/'records/preflight.json'),parent=sha(cli.resume),rgb=[960,640],geometry=[480,320],arm='D'))
    assert mem()>2700000000
    install(b)
def train(kind,parent,out,until,minimum):
    sys.argv=args(kind,parent,out,until,minimum)
    sys.path.insert(0,str(R/'code'))
    import train
    from route import ARM
    from reset_probe import after
    assert ARM=='D' and train.ROOT==R
    loaders(out)
    import dual
    train.dual=dual
    train.after_restore=after_restore
    train.passive_check=after
    exec(compile_main(kind),train.__dict__)
    train.main()
if __name__=='__main__':
    kind,p,out,until,secs=sys.argv[1:]
    train(kind,Path(p),Path(out),int(until),int(secs))

