"""Derive only this run's controllers from the frozen B experiment. No archived file is edited."""
from pathlib import Path
import hashlib,json,shutil
here=Path(__file__).resolve().parent
base=here.parent/'s1_median_seam_20261226'
arch=json.loads((base/'records/verified.json').read_bytes())['files']
def get(f):
    src=base/f
    assert hashlib.sha256(src.read_bytes()).hexdigest()==arch[f],f
    return src.read_text()
def sub(src,a,b):
    assert src.count(a)==1,a
    return src.replace(a,b)
def put(name,src):
    compile(src,name,'exec')
    (here/name).write_text(src)
for p in ('source_transform.py','export_extra.py','score.py','finish.py'):
    put(p,get(p))
iso=get('isolate.py')
iso=iso[:iso.index('def inputs():')]+'''BASE=A.parent/'s1_median_seam_20261226'
PRIOR=W/BASE.name/'road'
def once(s,x,y):
    assert s.count(x)==1,x
    return s.replace(x,y)
def create(name):
    root,r=setup(name)
    assert not (root/'job').exists()
    pin=read(PRIOR/'build.json')
    assert sha(PRIOR/'build.json')=='92490e2697e92bba6d4d2acf946434fefe3e44e64b945531eff533f2d9562e53'
    src=PRIOR/'runtime'
    r.mkdir(parents=True,exist_ok=True)
    for f,h in pin['files'].items():
        assert sha(src/f)==h
        dst=r/f
        dst.parent.mkdir(exist_ok=True,parents=True)
        assert not dst.is_symlink()
        shutil.copyfile(src/f,dst)
    for p in [src/'cache',*(src/'inputs').iterdir()]:
        rel=p.relative_to(src)
        if p.is_dir():
            q=r/rel
            if not q.exists():q.symlink_to(p.resolve(),target_is_directory=True)
            assert q.resolve()==p.resolve()
        elif not (r/rel).exists():shutil.copyfile(p,r/rel)
    args=read(src/'config_C.json')
    assert not args['neg_fov'] and args['seed']==0 and args['position_lr_max_steps']==30000
    args.update(source_path=str(r/'inputs'),editable_root=str(r/'evidence'),editable_contract=str(r/'protocol.json'))
    save(r/'config_C.json',args)
    shutil.copyfile(A/'surface/surface_loss.py',r/'code/surface_loss.py')
    shutil.copyfile(A/'route.py',r/'code/route.py')
    path=r/'code/train.py'
    txt=once(path.read_text(),'from median_depth import add_median_depth','from route import route,opacity_base,isolate_opacity')
    txt=once(txt,'            routed=add_median_depth(p,cam,routed,stats,b)',
        '            routed,clean=route(p,cam,routed,stats,b,shift,engineering)')
    txt=once(txt,'            else:routing_backward(loss,non_rgb+routed,env_loss,b,p)',
        """            else:
                protected=opacity_base(clean,non_rgb,static._opacity)
                routing_backward(loss,non_rgb+routed,env_loss,b,p)
                isolate_opacity(protected,static._opacity,stats)
                del clean,protected""")
    path.write_text(txt)
    path=r/'code/rendering.py'
    txt=once(path.read_text(),'            out.update(render_s=rs+',"""            if training and getattr(cam,"camera_name","")=="CAM_FRONT_RIGHT":
                out['_surface_state']=s
            out.update(render_s=rs+""")
    path.write_text(txt)
    files={str(f.relative_to(r)):sha(f) for path in ['code','base_code','engine'] for f in (r/path).rglob('*.py')}
    for k in ('config_C.json','protocol.json','evidence/shadow_evidence.json','evidence/actor_roster.json','inputs/transform_matrix.txt'):files[k]=sha(r/k)
    diffs=sorted(k for k,h in files.items() if pin['files'].get(k)!=h)
    assert diffs==['code/rendering.py','code/route.py','code/surface_loss.py','code/train.py','config_C.json'],diffs
    assert not (set(pin['files'])-set(files))
    srcs=[A/k for k in ('isolate.py','worker.py','render.py','stage_space.py','surface/surface_loss.py','route.py','appearance/capture.py','mass.py','source_transform.py','export_extra.py','archive_cold.py','start.sh','queue.sh')]
    srcs += [A.parent/'s1_a3_visibility_20261225/probe.py', A.parent/'s1_directed_split_20261226/records/targets.json',U/'launch065.py',U/'assemble.py',B/'ops/run_front3.py']
    new=dict(name=name,files=files,changed_config=pin['changed_config'],changed_source=sorted(set(pin['changed_source']+diffs[:-1])),
             launcher={str(p):sha(p) for p in srcs},parent=sha(PRIOR/'build.json'),relative_to_B=diffs,arm=name,reference=read(PRIOR/'job/complete.json')['sha256'])
    save(root/'build.json',new)
    print(name,verify(name),len(files))
'''+iso[iso.index('def verify(name):'):]
put('isolate.py',sub(iso,"assert name=='road'","assert name in ('C','D','E')"))
render=get('render.py')
put('render.py',sub(render,"            run(b,root,sha(p))","""            run(b,root,sha(p))
            sys.path.insert(0,str(A))
            from appearance.capture import collect
            from mass import measure
            measure(b,name,sha(p))
            collect(b,p,out)"""))
ss=get('stage_space.py')
ss=ss[:ss.index("if __name__")]
ss=sub(ss,"assert job==D/'road/job'","name=job.parent.name\n    assert job==D/name/'job'")
ss=sub(ss,"source_transform.reset('road',tag)","source_transform.reset(name,tag)")
ss=sub(ss,"'test_R':6.2,'replay':4.9,'test_SH':4.4,'formal_R':3.8,'formal_SH':3.2","'test_R':5.4,'replay':4.3,'test_SH':3.5,'formal_R':3.5,'formal_SH':3.1")
put('stage_space.py',ss+"""
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('C','D','E')
    L.train=train
    worker.run(sys.argv[1])
""")
# One shared real smoke in a separate job. Each formal arm starts from seed 0 with a fresh optimizer.
src=get('worker.py')
a=src.index("        a,t,s=L.train")
b=src.index("        first,tr,pr=L.train")
smoke=src[a:b].replace("        a,t,s=L.train","        a,t,s=L.train")
smoke=smoke.replace("        gate=dict(hardware=", "        audit=validate(t,'smoke')\n        gate=dict(audit=audit,hardware=")
smoke='\n'.join('    '+r for r in smoke.splitlines())
part="""        shared=D/'D/job/passed.json'
        if name=='D':
"""+smoke+"""
            from archive_cold import archive
            archive(job,gate)
        else:
            assert sha(D/'D/build.json')==verify('D')
            gate=read(shared)
            assert gate['cuda']>=600 and gate['hardware']==dict(bind,build=verify('D'))
            assert gate['audit']['arms']==['C','D','E']
            assert (D/'D/cold.json').exists()
            save(job/'passed.json',gate)
            t=[json.loads(x) for x in (shared.parent/'test_R/steps.jsonl').read_text().splitlines()]
        setup(name)
        assert L.R==D/name/'runtime'
"""
src=src[:a]+part+src[b:]
src=sub(src,'        evals=render(name,job,p,False)','        audit=validate(fulltrace,name)\n        evals=render(name,job,p,False)')
src=sub(src,'receipt=dict(name=name,hardware=bind','receipt=dict(audit=audit,name=name,hardware=bind')
src=sub(src,'def run(name):',getattr(__import__('pathlib'),'Path')(here/'validation.py').read_text()+'\ndef run(name):')
put('worker.py',src)
release=get('release.py')
release=sub(release,"    root,r=setup(name)","    root,r=setup(name)")
put('release.py',release)

