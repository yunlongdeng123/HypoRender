"""Evidence contract shared by the coordinated S1 cold reader and CPU scorers."""
from pathlib import Path
import sys,os,re,json,hashlib,importlib.util
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
B9=HERE.parents[1]
B6=B9.parent/'s1_d_hires_20261227'
B7=B9.parent/'s1_registration_20261227'
W=Path('/root/autodl-tmp/_wsjob')
J=W/B9.name
C=J/'coord'
R=C/'D/runtime'
BUILD=C/'D/build.json'
OFFSET=C/'scene/offsets.json'
VIEWS=C/'scene/views.json'
FIT=W/B6.name/'15k/appearance/supported.npz'
EVAL=B9/'eval'
H20=J/'eval/20000'
REF=W/B7.name/'ref/index.json'
H15='1eea6c0cc2b2a48d542d68c899b43fedf537574e65c64bc7bd0c8b24b6cc0209'
PINS={BUILD:'b14742aab8ab7df3a0632ca0f8740c8c5185639d8e3a0f9bf1a37bdc01077b6d',
   OFFSET:'22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627',
   VIEWS:'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
   FIT:'f54d39829d17b38c6b9009a6c6737e7352ccd9dac48b98b25d789a814ee11a66',
   REF:'f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f',
   EVAL/'capture.py':'61087bd50552d7af4eca7ad0fd411aeaf18ec50f7b98f4d861060f8ff4e1f2b4',
   EVAL/'metrics.py':'b9b5b9e5a4bad39955c8bdf1280073dc4a8608fce8f98d927393fa8991843124',
   EVAL/'road.py':'a8869bdeecbe3b4064714943800ef27e1554f67112b743500ea5a398239963ee',
   EVAL/'photo.py':'9c08571c90ef1ceb820fe1ff4c03069daf22bc68e88faefe6a78a62b84d2f277',
   B9/'init_eval/capture.py':'b83ab81264304a65593e3c6bcbff0866d851181f8e2825f2ec7b2e6ea6d5c31a',
   B9/'coord/dual_reference.py':'fb7799415f507d23b15c693e388121d3f939e400b4e68d67a6e128ab8262c7fc'}
CAM=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
HELD=list(range(4,199,5))
SAMPLE=[49,119,194]
REPLAY=(5111,10111)
FORMAL=(10000,15000,20000,25000,30000,35000)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,item):
    p=Path(p)
    data=(json.dumps(item,indent=1,allow_nan=False)+'\n').encode()
    if p.exists():
        assert p.read_bytes()==data,p
        return
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with tmp.open('xb') as f:f.write(data)
    os.replace(tmp,p)
def mod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    x=importlib.util.module_from_spec(spec)
    sys.modules[name]=x
    spec.loader.exec_module(x)
    return x
def tag_ok(tag):return bool(re.fullmatch('[a-zA-Z0-9_-]+',tag))
assert __debug__ and all(sha(p)==h for p,h in PINS.items())
idx=read(REF)
rays={key:h for view in idx['paths'].values() for key,h in view.items()}
assert len(rays)==108
def stages(step):
    assert step in REPLAY+FORMAL
    return [(raw,c) for raw in (SAMPLE if step in REPLAY else HELD) for c in CAM]
def inspect_runtime():
    assert read(C/'trials/ready.json')['pins']['plan']==PINS[BUILD]
    build=read(BUILD)
    for key,h in build['files'].items():assert sha(R/key)==h,key
    for key,h in build['refs'].items():assert sha(key)==h,key
    assert sha(R/'inputs/s1_dz.json')==PINS[OFFSET]
    assert read(R/'config_C.json')['front3_views']==str(VIEWS)
    assert sha(R/'inputs/transform_matrix.txt')==sha(W/'s1_surface_20261226/D/runtime/inputs/transform_matrix.txt')
def verify(folder,tag,rec=None,full=False):
    if rec is None:rec=read(folder/'manifest.json')
    step=rec['step'];formal=step in FORMAL
    assert tag_ok(tag) and rec['tag']==tag and rec['status']=='PASS'
    assert rec['source']==sha(HERE/'capture.py') and rec['binding']==sha(__file__)
    assert rec['runtime']==str(R) and rec['plan']==PINS[BUILD] and rec['offsets']==PINS[OFFSET]
    assert rec['views_sha']==PINS[VIEWS] and rec['ray_index']==PINS[REF]
    assert rec['fit']==PINS[FIT] and rec['calibration_checkpoint']==H15
    assert rec['resolution']==[960,640] and rec['optimizer_updates']==0 and rec['formal']==formal
    assert rec['held']==(HELD if formal else SAMPLE)
    assert rec['views']==len(rec['files'])==len(stages(step))
    assert len(rec['rays'])==(108 if formal else 0) and set(rec['rays'])==(set(rays) if formal else set())
    assert len(rec['depth'])==(13 if formal else 0) and len(rec['body'])==(8 if formal else 0)
    assert len(rec['road_terms'])+len(rec['road_absent'])==(54 if formal else 0)
    assert rec['delete_a9_480']>0 and rec['composition_mae_480']<1.e-4
    assert sha(folder/'result.json')==rec['evaluation']
    eval_info=read(folder/'result.json')
    for name in ('step','checkpoint','delete_a9_480','composition_mae_480','physical_psnr','tag'):
        assert rec[name]==eval_info[name]
    assert len(eval_info['views'])==rec['views']
    assert [(t['raw'],t['camera']) for t in eval_info['views']]==stages(step)
    for row in eval_info['views']:
        name=f"{row['raw']:03}_{row['camera']}.png"
        item=rec['files'][name]
        assert item['native']==row['sha'] and name==row['file'] and item['corrected']==row['corrected']
        if full:
            assert sha(folder/name)==item['native']
            assert sha(folder/'corrected'/name)==item['corrected']
    for sub in ('rays','depth','body'):
        for key,h in rec[sub].items():
            if full:assert sha(folder/sub/key)==h
            if sub=='depth':
                d=read((folder/sub/key).with_suffix('.json'))
                assert d['step']==step and d['delete_a3_max']==0 and d['sha256']==h
    if formal:assert read(folder/'rays/pass.json')['files']==rec['rays']
    return rec

