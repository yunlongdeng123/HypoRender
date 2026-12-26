"""Build an independent copy of old S1. No changes to archived runs."""
import sys,hashlib,json,os,math,shutil,subprocess
from pathlib import Path
A=Path(__file__).resolve().parent
U=A.parent/'s1_unified_20261223'
sys.path.insert(0,str(U))
import launch065 as L
from assemble import B,PY,W,sha,read,save
D=W/A.name
O=W/U.name
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
def setup(name):
    assert name in ('C','D','E')
    root=D/name
    L.R=root/'runtime'
    L.D=D
    return root,L.R

BASE=A.parent/'s1_median_seam_20261226'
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
def verify(name):
    root,r=setup(name)
    check=read(root/'build.json')
    assert check['name']==name and __debug__
    for k,h in [*check['files'].items(),*check['launcher'].items()]:
        assert sha(r/k)==h,k
    return sha(root/'build.json')
if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    create(sys.argv[1]);verify(sys.argv[1])
