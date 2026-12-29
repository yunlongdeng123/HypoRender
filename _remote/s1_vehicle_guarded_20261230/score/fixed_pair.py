"""Identity checks shared by the physical V05/V10 comparisons.
Read only metadata and native PNGs. Old training weights are never loaded.
"""
from pathlib import Path
import os,sys,hashlib,json
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
if os.nice(0)<15:os.nice(15-os.nice(0))
B=Path(__file__).resolve().parents[1]
B12=B.parent/'s1_vehicle_lr_20261228'
W=Path('/root/autodl-tmp/_wsjob')
J=W/B.name
J12=W/B12.name
Z=W/'s1_h35_20261227'
TAGS=('V05','V10')
PINS={
    'quality_lr.json':'008255d2d8dbde4703ff87e7df8ae00fc6f881e9fcb6ed182822d834827caa4c',
    'quality_lr_L10.json':'180c15d9981f04c200854263d767acca8cad0d48fa3d444ebeb18bff99d46729',
    'stage_geometry_L05.json':'7a3abbb9e2ad8ab1f0e2217bb18c7556e46cc1981d6d546aab67321335fb4086',
    'stage_geometry_L10.json':'1bdd9ee5d9cf3ba3a4714f9071eaf49744bb1e91f1c2560e316e7b9b799967fd',
    'whole_L05.json':'8e4d6db1b82963b6b22e16396dd7b3adc1dd758ef73487bebcd63819a9d0b607',
    'whole_L10.json':'db83be2e83c6f65b013b5caf7fd358851508a0d759c20060070fb9e55253c293',
    'rescue_road_L05.json':'237ffeecb8e79967363c49787e8dd6cf363debeb6010c87d86cfc8653ceb24d9',
    'rescue_road_L10.json':'0fd35508397c4fa8fcc58d1df2aaa872aed3291fbca88714ca87ee4eac998555'}
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def archive(tag,label):
    assert tag[1:] in ('05','10')
    filename=label+('' if label=='quality_lr' and tag[1:]=='05' else '_L'+tag[1:])+'.json'
    assert __debug__ and sha(B12/filename)==PINS[filename]
    return read(B12/filename),PINS[filename]
class Arm:
    def __init__(self,tag):
        assert tag[0] in 'ZLV' and tag[1:] in ('05','10')
        self.step=int(tag[1:])*1000
        self.tag=tag
        if tag.startswith('Z'):
            self.root=Z/'coord/eval/Z05' if self.step==5000 else Z/f'scale_z/{self.step}/eval'
        else:self.root=(J if tag[0]=='V' else J12)/'score'/tag
        self.manifest=sha(self.root/'manifest.json')
        rec=self.info=read(self.root/'manifest.json')
        assert rec['tag'] in (tag,str(self.step)) and rec['step']==self.step
        assert rec['status']=='PASS' and rec.get('formal',True) and rec['optimizer_updates']==0
        assert rec['held']==list(range(4,199,5)) and rec['resolution']==[960,640]
        assert rec['views']==117 and set(rec['files'])=={f'{i:03}_CAM_FRONT{s}.png' for i in rec['held'] for s in ('','_LEFT','_RIGHT')}
        if self.step==5000:assert rec['camera_response']=='raw' and rec['fit'] is None
        self.checkpoint=rec['checkpoint']
        prior,_=archive(tag,'stage_geometry')
        if tag[0]=='V':
            assert self.checkpoint not in prior['checkpoints']
            path=Path(rec['checkpoint_path'])
            assert path.is_relative_to(J) and path.name==f'complete_{self.step:06d}.pt'
            assert read(path.with_suffix('.pt.json'))['sha256']==self.checkpoint
            if self.step==5000:assert rec['source']==sha(B/'score/bridge.py')
        else:
            idx=prior['order'].index(tag)
            assert prior['inputs'][idx]==self.manifest and prior['checkpoints'][idx]==self.checkpoint
    def path(self,name):
        path=self.root/'rays'/name
        assert sha(path)==self.info['rays'][name]
        return path
    def png(self,i,c):
        name=f'{i:03}_{c}.png'
        path=(self.root/'pred' if self.step==5000 else self.root)/name
        e=self.info['files'][name]
        assert (e['raw'],e['camera'])==(i,c)
        assert sha(path)==e['native']
        return path
def history(tag):
    z,l=Arm('Z'+tag[1:]),Arm('L'+tag[1:])
    assert z.info['plan']==l.info['plan']
    for name in ('whole','rescue_road','quality_lr'):
        x,_=archive(tag,name)
        for j,a in enumerate((z,l)):
            key=x['order'][j] if name=='quality_lr' else j
            assert x['inputs'][key]==a.manifest and x['checkpoints'][key]==a.checkpoint
    return z,l
if __name__=='__main__':
    for t in TAGS:
        for a in history(t):
            for e in a.info['files'].values():a.png(e['raw'],e['camera'])
            print(a.tag,a.manifest,'117 native PNG files verified',flush=True)

