"""Launch a single isolated B6 stage with all 597 training views, no held-out data."""
import os,sys,hashlib,json,shutil,fcntl,subprocess,tempfile,types,re,ctypes,gc,argparse,math
from pathlib import Path
from types import SimpleNamespace as NS
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
E=HERE.parent/'s1_vehicle_timing_20261229/early'
B=HERE.parent/'s1_vehicle_b6_20261229'
HI=HERE.parent/'s1_d_hires_20261227'
A=HERE.parent/'s1_blackcar_20261230'
C=HERE.parent/'s1_h35_20261227/scale_z/views'
W=Path('/root/autodl-tmp/_wsjob')
J=W/HERE.name
R=J/'runtime'
BASE=W/'s1_h35_20261227/coord/D/runtime'
SLOT=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
LOCK=J/'bound.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
    for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,data):
 text=json.dumps(data,allow_nan=False,sort_keys=True,indent=1)
 if p.exists():
    assert p.read_text()==text,p
 else:
    with p.open('x') as f:f.write(text)
def prepare():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not (J/'formal').exists()
 src=(BASE/'code/train.py').read_text()
 assert sha(BASE/'code/train.py')=='2e383fc1607911374c7ebd74f38a81adc0e88fe9b408b42c64ba7b2bdca9b4a7'
 p=R/'code/train.py'
 assert p.resolve()==p
 for a,b in [("if cli.phase=='formal' and cli.until>10000:raise ValueError('This revision stops at10K;20K is not in the current contract.')",
              "if cli.until>25000:raise ValueError('Full-view training ends at 25K')"),
             ('else [2000,5000,10000,20000]','else [2000,5000,10000,15000,20000,25000]')]:
    assert src.count(a)==1
    src=src.replace(a,b)
 assert p.read_text() in (src,(BASE/'code/train.py').read_text())
 if p.read_text()!=src:p.write_text(src)
def pins():
 files=[HERE/n for n in ('child597.py','all_rgb.py','verify_restore.py','data_all.py','road_all.py','median_all.py','side_masks.py')]
 files+=[J/s for s in ('data_verified.json','data_fixed.json','side_masks/manifest.json','rgb/verified.json','rgb/manifest.json','road_all.json','median/records/targets.json')]
 files+=[R/s for s in ('config_C.json','inputs/transform_matrix.txt','inputs/s1_dz.json','protocol.json','evidence/shadow_evidence.json','cache/road_map.npz')]
 files.extend(sorted(p for folder in ('code','base_code','engine') for p in (R/folder).rglob('*.py')))
 files+=[B/n for n in ('position_lr.py','staged.py')]
 files+=[E/n for n in ('early_rgb.py','lineage.py','prune_proxy.py')]
 files+=[HI/n for n in ('dual.py','fixed.py','native_rgb.py')]
 files.extend([A/'repair.py',A/'verified_repair.json'])
 cfg=read(R/'config_C.json')
 assert [cfg[k] for k in ('iterations','position_lr_max_steps','sgcm_end','densify_until_iter','dynamic_densify_until_iter','opacity_reset_interval')]==[10000,30000,15000,15000,15000,3000]
 assert cfg['resolution_scales']==[4] and not cfg['neg_fov']
 assert sha(cfg['front3_views'])==cfg['front3_views_sha256'] and len(read(cfg['front3_views']))==597
 files.append(Path(cfg['front3_views']))
 return dict(method='B6',train_times=199,training_views=597,heldout=0,first960=500,geometry=[480,320],
   seed=0,learning_rate_horizon=30000,steps=25000,files={str(f):sha(f) for f in files})
def bind(out,training=True):
 sys.path[:0]=[str(R/'code'),str(HERE),str(HI),str(B),str(E)]
 import fixed as fx
 fx.R=R
 phase=types.ModuleType('phase_barrier')
 phase.__file__=str(R/'code/phase_barrier.py')
 src=Path(phase.__file__).read_text()
 assert src.count("DIR=ROOT/'coordination'")==1
 phase.LOCAL=out/'coordination'
 exec(compile(src.replace("DIR=ROOT/'coordination'","DIR=LOCAL"),phase.__file__,'exec'),vars(phase))
 sys.modules['phase_barrier']=phase
 import train as tr,models,route,road_masks
 assert tr.ROOT==R and route.ARM=='D' and tr.phase is phase.phase
 assert Path(road_masks.__file__)==R/'code/road_masks.py'
 assert tr.TRAIN==list(range(199)) and len(tr.VAL)==0
 assert tr.RoadStatic is models.RoadStatic and tr.apply_capture_mask.__module__=='capture_box_init'
 orig=models.atomic
 def local(p,data):
    assert Path(p)==R/'evidence/road_initialization_latest.json'
    orig(out/'road_initialization_latest.json',data)
 models.atomic=local
 fx.loaders(out)
 if training:
    import early_rgb,position_lr,staged,lineage,all_rgb
    early_rgb.check_pins()
    early_rgb.T=R;early_rgb.TRAIN=R/'code/train.py'
    position_lr.install(tr,out)
    staged.install(tr,out)
    early_rgb.install(tr,'B6')
    lineage.install(tr,'B6',out)
    info=all_rgb.install(tr)
    assert tr._timing_rgb.first==500 and tr.dual is tr._timing_rgb
    assert tr.native.densify._uid_ledger and tr.native.densify._staged
    assert tr.main.__code__.co_filename==str(R/'code/train.py')
    assert 'dual' in tr.main.__code__.co_names
    assert tr.route.__module__=='route'
    initial=tr.route
    tr.route=lambda p,cam,routed,stats,b,shift,engineering:initial(p,cam,routed,stats,b,shift,False)
    write(out/'rgb_input.json',info)
 return tr
def checkpoint(path):
 assert path.is_file() and path.resolve()==path and path.is_relative_to(J)
 d=read(path.with_suffix('.pt.json'))
 assert d['sha256']==sha(path)
 return d
def execute(tr,stage,phase,out,until,parent):
 quality_gate('optimizer')
 from verify_restore import verify
 shared=False
 first=0
 if parent:
    meta=checkpoint(parent)
    first=meta['step']
    shared=first==2000 and stage=='SH' and meta['method']=='R'
    assert first<until<=25000 and (shared or meta['method']==stage)
    assert read(parent.parent/'bound.json')['pins']==sha(LOCK)
 assert (stage=='R')==(first<2000) and (stage!='R' or until<=2000)
 cmd=['train.py','--method',stage,'--phase',phase,'--output',str(out),'--until',str(until),'--checkpoint-only',
      '--shadow-objective','domain' if stage=='SH' else 'legacy','--shadow-geometry','R']
 if parent:cmd+=['--resume',str(parent)]
 if shared:cmd+=['--shared']
 setup=tr.setup
 def verified(cli,folder,**kwargs):
    scene,b,sgcm,counters,origin,n,witness=setup(cli,folder,**kwargs)
    assert folder==out and counters['optimizer_updates']==n==first
    assert counters['smoke']==(phase!='formal') and b.handoff is None
    assert read(out/'transform.json')['float32_equal'] and (out/'road_initialization_latest.json').is_file()
    cams=scene.getTrainCameras()
    assert len(cams)==597 and len(set((int(c.raw),c.camera_name) for c in cams))==597
    assert set((int(c.raw),c.camera_name) for c in cams)==set(tr.SAME_IMAGE)
    if parent:
        probe=out/'restore_probe_complete.pt'
        evidence=verify(parent,probe,shared=shared,early_shadow=shared and phase!='formal')
        write(out/'restore.json',evidence)
        gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
    else:
        assert n==0 and not b.static.optimizer.state
        assert (len(b.static._xyz),len(b.dynamic._xyz))==(441232,672078)
    return scene,b,sgcm,counters,origin,n,witness
 tr.setup=verified
 write(out/'bound.json',dict(pins=sha(LOCK),argv=cmd,first=first,stop=until,shared=shared))
 sys.argv=cmd
 tr.main()
 record=read(out/'finished.json')
 assert record['step']==record['counters']['optimizer_updates']==until
 assert checkpoint(Path(record['checkpoint']))['step']==until
 assert record['counters']['smoke']==(phase!='formal')
def check():
 with tempfile.TemporaryDirectory(dir=J) as d:
    tr=bind(Path(d))
    assert not tr.torch.cuda.is_initialized()
    print('CPU PASS',len(tr.SAME_IMAGE),tr.dual.first,tr.ROOT,flush=True)
def quality_gate(stage):
 sys.path.insert(0,str(HERE.parent/'s1_mask_roster_20261230'))
 from preflight import ready
 return ready(stage)
def main():
 if sys.argv[1:]!=['--check']:quality_gate('initialization-or-training')
 p=argparse.ArgumentParser()
 p.add_argument('--prepare',action='store_true');p.add_argument('--check',action='store_true')
 p.add_argument('--method',choices=('R','SH'));p.add_argument('--phase',choices=('formal','smoke','replay'))
 p.add_argument('--until',type=int);p.add_argument('--out',type=Path);p.add_argument('--parent',type=Path)
 a=p.parse_args()
 assert __debug__ and R.resolve()==R
 assert shutil.disk_usage('/').free>10**10 and shutil.disk_usage(J).free>20*10**9
 if a.prepare:prepare()
 cur=pins()
 if a.prepare or a.check:
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    check()
    if a.prepare:write(LOCK,cur)
    else:
        sys.path.insert(0,str(HERE))
        from history_binding import verify_read_only
        verify_read_only(cur)
    print('BINDING',sha(LOCK));return
 if not __debug__ or read(LOCK)!=cur:raise RuntimeError('Training requires exact current pins')
 assert os.environ.get('EXPECTED_BOOT')==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
 assert a.out.resolve()==a.out and a.out.is_relative_to(J) and not a.out.exists()
 with SLOT.open('rb') as slot:
    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
    a.out.mkdir(parents=True)
    tr=bind(a.out)
    assert tr.torch.cuda.is_available() and tr.torch.cuda.device_count()==1
    execute(tr,a.method,a.phase,a.out,a.until,a.parent)
if __name__=='__main__':main()
