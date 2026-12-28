"""A single scene-065 seed intervention. GPU work is opt-in, never an import side effect."""
import os, sys, hashlib, subprocess, json, math, shutil, time, re, fcntl
from pathlib import Path

A = Path(__file__).resolve().parent
Q = A.parents[1]
W = Path('/root/autodl-tmp/_wsjob')
G = W / A.parent.name / 'init'
H = Q / 's1_surface_20261226'
D = W / H.name / 'D'
R = D / 'runtime'
BASE = D / 'job'
T = Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
LOCK = W / 'scene065_cut_20261219/fullq/.gpu_slot.lock'
CLOUD = Path('/cloud/cloud-s3fs')
PLAN = G / 'plan.npz'
HI = Q / 's1_d_hires_20261227'
BUILD = 'cc0c56660dee0375c2b7d5ada99b0dc6859eb0ceaac8b2fc36691eb89b3374e0'
UNTOUCHED = {
    'formal_R/loaded_protocol.json':'d4ba8fafd0cd34f09e41a8f403314c499acdaed219eeb9618591889689022587',
    'formal_R/capture_box_initialization.json':'7fafc737d44f0546955bfa07d36dd5bbb4a3ce605e6c2cc6ec5f62b179a76cf2',
    'formal_R/steps.jsonl':'1aaab5700edb5253b9135f2f7f9c7970b77f2e0eaeb91ba532a6b5f56c3de07c',
    'formal_R/sgcm.jsonl':'4fde1efeff6b34168932f7cc4fbd257e6425af0b139c5a59aa9f7d519ad8b8e6',
    'formal_R/finished.json':'2293a9493b1034a6b4382112f5190528d83ee0b2145e6143e387bf94902761ac',
    'formal_SH/steps.jsonl':'2a2ed357437435d0622101ac702a5a3f03e1843932be2aedb50d177a572c780a',
    'formal_SH/sgcm.jsonl':'7df77e6944b147238ea10f02695c4eb6105de43ed3fef3023d20b005f60264f3',
    'formal_SH/finished.json':'b18a9f94ba5448afe784d05873acc78a4ff873faf7d6b12a38a429e6c2e71771'
}
CAMS = ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
OPS = dict(
    test_R=('R','smoke',2000,None,False),
    replay=('R','replay',611,'test_R/complete_000600.pt',False),
    test_SH=('SH','replay',2001,'test_R/complete_002000.pt',True),
    formal_R=('R','warmup',2000,None,False),
    formal_SH=('SH','formal',5000,'formal_R/complete_002000.pt',True))
FILES = ('initlib.py','sigma_only.py','driver.py','train_stage.py','check_cpu.py','run.sh')
if not __debug__:
    raise RuntimeError('Assertions required')

def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_bytes())
def save(p,v):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.tmp.{os.getpid()}')
    q.write_text(json.dumps(v,allow_nan=False,indent=1)+'\n')
    os.replace(q,p)
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def freeze(include_plan=True):
    assert __debug__ and sha(D/'build.json')==BUILD
    build=read(D/'build.json')
    for k,v in build['files'].items():assert sha(R/k)==v,k
    for k,v in UNTOUCHED.items():assert sha(BASE/k)==v,k
    for k in [H/'worker.py',H/'render.py',Q/'s1_unified_20261223/launch065.py',
              W/'S1_front3_vehicle_box_only_20261210/ops/run_front3.py']:
        assert sha(k)==build['launcher'][str(k)],k
    cfg=read(R/'config_C.json')
    assert cfg['seed']==0 and not cfg['neg_fov'] and cfg['resolution_scales']==[4]
    assert [cfg[k] for k in ('position_lr_max_steps','densify_until_iter','dynamic_densify_until_iter',
        'opacity_reset_interval','sgcm_end')]==[30000,15000,15000,3000,15000]
    manifest=Path(cfg['capture_box_receipt'])
    assert sha(cfg['capture_box_mask'])==read(manifest)['native_mask_sha256']==read(BASE/'formal_R/capture_box_initialization.json')['mask_sha256']
    assert sha(HI/'fixed.py')=='bc999d24ea85baf94a5d320ef5c94bb127201951d58916598e79fb21dd09a3ee'
    assert (R/'inputs/points3d.ply').is_file()
    assert G.is_dir() and not G.is_symlink() and G.resolve()==G
    pins=dict(build=BUILD,files={k:sha(A/k) for k in FILES},selection=sha(manifest),
        mask=sha(cfg['capture_box_mask']),source=sha(R/'code/train.py'),baseline=UNTOUCHED,
        transform=sha(R/'inputs/transform_matrix.txt'),threading='Native 2 CPU threads in GPU training. One thread in CPU checks.')
    if include_plan:
        assert PLAN.is_file() and not PLAN.is_symlink()
        pins['plan']=sha(PLAN)
        pins['selection_plan']=sha(A.parent/'plan.json')
        assert pins['selection_plan']=='f2743756d259548ef43e9e28b36da7334f8cf4e7f9ce7cc5350fb44561d0d349'
        contract=read(A.parent/'plan.json')
        assert pins['plan']==contract['plan']=='5989d3f9b5deec55adecdfb5d12aea9bd7a52619bb896227853f0c2f32e4747d'
        assert contract['step']==0 and contract['mask']==pins['mask'] and contract['before_xyz_equal_after']
        assert all(0<=i<=45 and i%5!=4 for i in contract['unique_train_raw'])
    return pins

def job(name):
    assert re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}',name)
    folder=G/name/'job'
    assert folder.resolve()==folder
    return folder

def verify(p,method,step=None):
    assert p.is_file() and not p.is_symlink()
    m=read(p.with_suffix('.pt.json'))
    assert m['method']==method and m['status']=='COMPLETE_STATE_SAVED'
    assert step is None or m['step']==step
    assert p.stat().st_size==m['bytes'] and sha(p)==m['sha256']
    return m

def argv(root,tag,minimum=0):
    method,phase,step,anchor,shared=OPS[tag]
    args=['train.py','--method',method,'--phase',phase,'--until',str(step),'--output',str(root/tag),
          '--checkpoint-only','--shadow-geometry','R','--shadow-objective','domain' if method=='SH' else 'legacy']
    if anchor:args+=['--resume',str(root/anchor)]
    if shared:args+=['--shared']
    if minimum:
        assert tag=='test_SH' and 0<minimum<=601
        args+=['--min-seconds',str(minimum)]
    return args

def identity():
    def smi(fields):
        return subprocess.check_output(['nvidia-smi','--query-'+fields,'--format=csv,noheader'],text=True).strip()
    dev=smi('gpu=uuid,name,memory.total')
    assert dev and '\n' not in dev
    # The prior child may briefly remain visible after waitpid().
    for i in range(11):
        if not smi('compute-apps=pid'):break
        if i==10:raise RuntimeError('GPU already occupied')
        time.sleep(.25)
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE',str(CLOUD)],text=True).strip()=='fuse.s3fs'
    return dict(gpu=dev,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())

def binding():
    ready=read(G/'ready.json')
    assert ready['status']=='CPU_PLAN_VERIFIED' and ready['pins']==freeze()
    return dict(sources=ready['pins'],cpu=sha(G/'ready.json'),identity=identity())

def gate(root):
    meta=read(root/'passed.json')
    assert meta['binding']==read(root/'binding.json')
    assert meta['cuda_s']>=600 and meta['loss_max_abs']<=.002 and meta['full_restore']['tensors']>0
    assert meta['preview']['sha']==sha(root/'preview/manifest.json') and meta['preview']['views']==18
    assert meta['transition_step']>2000 and meta['replay_n']==11
    for k,v in meta['checks'].items():assert sha(root/k)==v,k
    return sha(root/'passed.json')
