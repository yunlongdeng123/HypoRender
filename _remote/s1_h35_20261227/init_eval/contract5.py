"""Paths and integrity checks for the two raw 5K captures."""
import os,sys,hashlib,json
from pathlib import Path
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
OLD=PROJECT.parent
B6=OLD/'s1_d_hires_20261227'
B7=OLD/'s1_registration_20261227'
W=Path('/root/autodl-tmp/_wsjob')
G=W/B6.name
REF=W/B7.name/'ref'
JOB=W/PROJECT.name
ROOT=JOB/'init_eval'
D=W/'s1_surface_20261226'/'D'
SOURCE=D/'job/formal_SH/complete_005000.pt'
PIN='c8fa1a8924b6aeb763dc636a43e21a947cfa02992cbab70e3224ecd391c3d8cc'
EXPERIMENTS=('D05','I05')
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
HELD=list(range(4,199,5))
STAGES=[(i,c) for i in HELD for c in CAMS]
ROAD=[(i,c) for i,c in STAGES if i in (69,79,84,94,119,134,154,174,194) and (c==CAMS[2] or c==CAMS[0] and i<100)]
BODY=[(i,c) for i,c in STAGES if i in (39,44,49,54) and c in CAMS[:2]]
KEYS=['z','alpha','owner','static','solo_z','solo_alpha']
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def save(p,v):
    p=Path(p)
    data=(json.dumps(v,allow_nan=False,indent=1)+'\n').encode()
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert p.read_bytes()==data,f'Use a new directory to preserve {p}'
        return
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    with tmp.open('xb') as f:f.write(data)
    os.replace(tmp,p)
def stem(i,c):return f'{i:03d}_{c}'
def single():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
def cli():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','score'])
    p.add_argument('--d05',type=Path,default=ROOT/'D05')
    p.add_argument('--i05',type=Path,default=ROOT/'I05')
    p.add_argument('--out',type=Path,default=HERE/'records')
    return p.parse_args()
PINS={REF/'index.json':'f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f',
      PROJECT/'eval/capture.py':'61087bd50552d7af4eca7ad0fd411aeaf18ec50f7b98f4d861060f8ff4e1f2b4',
      PROJECT/'eval/road.py':'a8869bdeecbe3b4064714943800ef27e1554f67112b743500ea5a398239963ee',
      B6/'native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
      D/'appearance/capture.json':'2b12392284c0bc490013230fcc9fc140146d2002317a3155757668c1eaf65db0',
      D/'job/formal_SH/finished.json':'b18a9f94ba5448afe784d05873acc78a4ff873faf7d6b12a38a429e6c2e71771'}
assert __debug__ and all(sha(p)==h for p,h in PINS.items())
INDEX=read(REF/'index.json')
RAYS={p:h for v in INDEX['paths'].values() for p,h in v.items()}
assert len(RAYS)==108 and len(STAGES)==117 and len(ROAD)==13 and len(BODY)==8
assert read(SOURCE.with_suffix('.pt.json'))['sha256']==PIN
def verify(root,tag,rec=None,full=False):
    if rec is None:rec=read(root/'manifest.json')
    assert tag in EXPERIMENTS and rec['tag']==tag and rec['status']=='PASS'
    assert rec['source']==sha(HERE/'capture.py') and rec['contract']==sha(__file__)
    assert rec['ray_index']==PINS[REF/'index.json'] and rec['step']==5000 and rec['optimizer_updates']==0
    assert rec['held']==HELD and rec['resolution']==[960,640] and rec['camera_response']=='raw'
    assert rec['views']==117 and set(rec['files'])=={stem(i,c)+'.png' for i,c in STAGES}
    assert (rec['checkpoint']==PIN)==(tag=='D05')
    assert len(rec['checkpoint'])==64 and len(rec['replay_480'])==9
    assert set(rec['rays'])==set(RAYS) and set(rec['depth'])=={stem(i,c)+'.npz' for i,c in ROAD}
    assert set(rec['body'])=={stem(i,c)+'.npz' for i,c in BODY}
    assert len(rec['road_terms'])+len(rec['road_absent'])==54
    for i,c in STAGES:
        name=stem(i,c)
        item=rec['files'][name+'.png']
        assert (item['raw'],item['camera'])==(i,c)
        if full:assert sha(root/'pred'/(name+'.png'))==item['native']
        if (i,c) in ROAD:
            stamp=read(root/'depth'/(name+'.json'))
            assert stamp['step']==5000 and stamp['delete_a3_max']==0 and stamp['stem']==name
            assert stamp['sha256']==rec['depth'][name+'.npz'] and stamp['time']==item['model_timestamp']
    if full:
        for key in ('rays','depth','body'):
            for name,h in rec[key].items():assert sha(root/key/name)==h
    return rec

class Arm:
    def __init__(self,root,tag,history=False):
        self.tag=tag
        self.root=root
        self.history=history
        if history:
            assert tag in ('D15','H15') and root==G/'hires'/tag
            self.info=read(root/'manifest.json')
            assert self.info['source']==PINS[B6/'native_eval.py'] and self.info['held']==HELD
            self.tracks=W/B7.name/tag
            rays=read(self.tracks/'pass.json')
            assert rays['checkpoint']==self.info['checkpoint'] and rays['ray_index']==PINS[REF/'index.json']
            self.ray_hash=rays['files']
            assert set(self.ray_hash)==set(RAYS)
        else:
            self.info=verify(root,tag)
            self.tracks=root/'rays'
            self.ray_hash=self.info['rays']
        self.checkpoint=self.info['checkpoint']
        self.manifest=sha(root/'manifest.json')
    def rgb(self,i,c):
        import cv2
        key=stem(i,c)
        path=self.root/'pred'/(key+'.png')
        h=self.info['files'][key+'.npz']['prediction'] if self.history else self.info['files'][key+'.png']['native']
        assert sha(path)==h
        im=cv2.imread(str(path),1)
        assert im.shape==(640,960,3)
        return im
    def path(self,n):
        p=self.tracks/n
        assert sha(p)==self.ray_hash[n]
        return p
def arms(a):
    if a.mode=='check':return [Arm(G/'hires'/t,t,True) for t in ('D15','H15')]
    return [Arm(a.d05,'D05'),Arm(a.i05,'I05')]
def header(a,pair,src):
    return dict(status='SELF_CHECK' if a.mode=='check' else 'PASS',source=sha(src),contract=sha(__file__),
        order=[p.tag+'Raw' for p in pair],manifests=[p.manifest for p in pair],checkpoints=[p.checkpoint for p in pair],
        fit=None,ray_index=PINS[REF/'index.json'],resolution=[960,640],held=HELD)
def output(a,kind,record):
    dst=a.out/(kind+('_check' if a.mode=='check' else '')+'.json')
    save(dst,record)
    assert read(dst)['manifests']==record['manifests']
    print(record['status'],kind,dst,dst.stat().st_size,sha(dst),flush=True)

