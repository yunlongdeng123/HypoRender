"""Prepare a private S1 runtime from pinned source. CPU-only. No checkpoint load."""
from pathlib import Path
import json, hashlib, shutil, os, time, ast, sys
from core.spec import BASE as B, ROOT as P, RUNTIME as R, spec, sha, seal

def change(path,edits):
    text=path.read_text()
    for before,after in edits:
        if text.count(before)!=1: raise ValueError((str(path),before,text.count(before)))
        text=text.replace(before,after)
    ast.parse(text)
    path.write_text(text)

def build():
    if any(P.glob('runs/**/active.lock')):raise RuntimeError('active training')
    prior=json.loads((B/'checks/front3_contract.json').read_bytes())
    check={k:v for k,v in prior['source_sha256'].items() if k.startswith(('code/','base_code/','engine/'))}
    for file,h in check.items():
        if sha(B/file)!=h:raise ValueError(file)
    stage=P/('stage_'+str(time.time_ns()))
    stage.mkdir()
    for k in ('base_code','code','engine','inputs'):
        shutil.copytree(B/k,stage/k,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.bak*'))
    if (stage/'inputs/transform_matrix.txt').is_symlink():raise RuntimeError('writable transform must be private')
    for k in ('tmp','evidence','coordination'): (stage/k).mkdir()
    (stage/'cache').symlink_to(B/'cache',target_is_directory=True)
    for name in ('actor_roster.json','shadow_evidence.json'):
        shutil.copyfile(B/'evidence'/name,stage/'evidence'/name)
    cfg=json.loads((B/'config_C.json').read_bytes())
    cfg.update(source_path=str(R/'inputs'),model_path=str(R/'unset'),editable_root=str(R/'evidence'),
               editable_contract=str(R/'protocol.json'))
    (stage/'config_C.json').write_text(json.dumps(cfg,indent=2))
    protocol=json.loads((B/'protocol.json').read_bytes())
    protocol.update(pedestrian=spec(),status='PREPARED_NO_GPU',scope='scene065 native S1 + pedestrian 31')
    (stage/'protocol.json').write_text(json.dumps(protocol,indent=2))
    change(stage/'engine/scene/waymo_loader2.py',[
        ("np.savetxt(os.path.join(args.source_path, 'transform_matrix.txt'), transform, fmt='%.17g')",
         "assert np.allclose(np.loadtxt(os.path.join(args.source_path, 'transform_matrix.txt')), transform, rtol=0, atol=1e-7), 'normalization drift'")])
    change(stage/'base_code/editable_models.py',[
        ("conf[raw,j]=b.get('measured_lidar_points',0)>=5","conf[raw,j]=raw%5!=4 and b.get('measured_lidar_points',0)>=5"),
        ("dims[av[:,j],j]","dims[av[:,j] & (np.arange(199)%5!=4),j]")])
    change(stage/'base_code/pair_losses.py',[
        ('    alpha=pkg[\'alpha\'];feature=',"""    if hasattr(cam,'person_guard'):
        guard=(~cam.person_guard)[None]
        valid=guard if valid is None else valid & guard
        gt=gt*guard
        md=md*guard
    alpha=pkg['alpha'];feature=""")])
    change(stage/'code/road_support.py',[
        ("visible=t['visible'];color=", "visible=t['visible'] & ~cam.person_guard[y,x];color=")])
    change(stage/'code/rendering.py',[
        ('        return s,d\n','        if hasattr(self,"person"):d=self.person.append(cam,d)\n        return s,d\n')])
    change(stage/'code/checkpoint.py',[
        ("'schema':'scratch_layers.complete.v1'", "'schema':'s1.person31.v1','human':bundle.person.capture()"),
        ("assert d['schema']=='scratch_layers.complete.v1'", "bundle.person.restore(d['human'])\n        assert d['schema']=='s1.person31.v1'")])
    change(stage/'code/train.py',[
        ('from common import *',"""from common import *
sys.path.insert(0,str(ROOT.parent))
from core import person
from core.spec import BASE, verify_launch
from initial import guard,road_color"""),
        ("    native.ROOT=ROOT;", """    guard.verify(BASE)
    native.ROOT=ROOT;"""),
        ("        bundle=FullRenderer", """            atomic(out/'person_initial.json',guard.clean_static(s,BASE))
            atomic(out/'person_road_color.json',road_color.clean_color(s,BASE))
        for c in scene.getTrainCameras():
            if c.raw%5==4:raise ValueError('holdout')
            person.protect_view(c)
        bundle=FullRenderer"""),
        ("        bundle.shadow_variant=cli.shadow_objective", """        bundle.person=person.Person(bank.transform,'cuda')
        bundle.shadow_variant=cli.shadow_objective"""),
        ("    cli=ap.parse_args()", "    cli=ap.parse_args()\n    verify_launch(cli)"),
        ("            for model in [static,dynamic]:model.abc_step=step","""            person_grads,pstats0=person.isolate(b.person,cam,p)
            stats.update(pstats0)
            for model in [static,dynamic]:model.abc_step=step"""),
        ("                color_safe=safe", "                safe=safe*(~cam.person_guard)[None]\n                color_safe=safe"),
        ("                    wl=weight*.25", "                    mask=mask*(~cam.person_guard)[None]\n                    wl=weight*.25"),
        ("                env.optimizer.step();", """                person.update(b.person,person_grads)
                if person_grads:counters['person_updates']=counters.get('person_updates',0)+1
                env.optimizer.step();"""),
        ("[600,611,1200] if engineering else [2000,5000,10000,20000]", "[600,2000] if engineering else [2000,5000]"),
        ("        elif step%1000==0:", "        elif step%1000==0 and not engineering:"),
        ("    print('FINISHED',cli.method,step,flush=True)", """    if cli.phase=='formal' or (cli.phase=='replay' and cli.shared):
        from core.review import review
        with torch.no_grad():
            review(b,out,'four')
            review(b,out,'holdout')
            if cli.phase=='formal':
                for test in ('a27','edge','edge_val'):review(b,out,test)
    print('FINISHED',cli.method,step,flush=True)""")])
    if R.exists():
        (P/'backups').mkdir(exist_ok=True)
        R.rename(P/'backups'/('runtime_'+str(time.time_ns())))
    stage.rename(R)
    return seal()

if __name__=='__main__': print(json.dumps(build(),indent=2)[:1200])
