from pathlib import Path
import sys,hashlib,os,json,time
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'s1_road_fov_20261225'
W=Path('/root/autodl-tmp/_wsjob')
H=W/HERE.name
REC=HERE/'records'
ROOT=W/BASE.name/'road'
FILE=ROOT/'job/formal_SH/complete_005000.pt'
PIN='8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'
BUILD='b630f2b19fa00fa47ce00239f82111d82468f7855ced09795ce08bedab3d55a0'
FOUR=[69,79,84,94]
CLIP=list(range(72,87))
LATE=[119,134,154,174,194]
CAM={1:'CAM_FRONT',2:'CAM_FRONT_LEFT',3:'CAM_FRONT_RIGHT'}
def pairs(stage):
    if stage=='probe':return [(i,k) for i in FOUR for k in CAM]+[(i,3) for i in LATE]
    if stage=='clip':return [(i,k) for i in CLIP if i not in FOUR for k in CAM]
    raise ValueError(stage)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,d):
    p=Path(p)
    t=p.with_suffix('.part')
    t.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
    os.replace(t,p)
def boot():return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
def pin():
    sys.path.insert(0,str(BASE))
    import isolate
    assert isolate.verify('road')==BUILD and sha(FILE)==PIN
    return isolate
assert __debug__

