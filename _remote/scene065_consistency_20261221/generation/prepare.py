"""Build an isolated ReCam input plan. No camera photograph enters the pure reconstruction route."""
import sys
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path('/root/autodl-tmp/_wsjob')
OUT = W / 'scene065_consistency_20261221/generation'
REC = W / 'S1_front3_recam199_20261211/recam'
FROZEN = {'common.py':'321c165a9956caf257a714fd565c6529e251358f3cd5429b748d57a003386662',
          'run_window.py':'7981e3ecddb34fdb622a1e05025b0bcb9ab92b440965a09f62f7ae62f208b027',
          'keep_contract.json':'1bfa8dcb2613ab896ec90ddfd5dad2adee4fd0c685532d0007a9baeba699794b'}
if not __debug__:
    raise RuntimeError("Enable Python validation")
for filename, pin in FROZEN.items():
    assert hashlib.sha256((REC/filename).read_bytes()).hexdigest() == pin
sys.path.insert(0, str(REC))
from common import CAMERAS, WINDOWS, VENDOR, CHECKPOINT_SHA, read, write, sha, object_sha
from run_window import rgb_sha
from PIL import Image
import numpy as np

CONFIG = read(REC/'keep_contract.json')
SRC = Path(CONFIG['prepared_manifest'])
QWEN = OUT/'qwen/manifest.json'
EXPECTED = {(c,i) for c in CAMERAS for i in range(199)}
assert CONFIG['checkpoint_sha256'] == CHECKPOINT_SHA

def index(rows):
    data={(r['camera'],r['raw']):r for r in rows}
    assert set(data)==EXPECTED and len(rows)==597
    return data

def check_image(item, preprocess=False):
    path = Path(item['path'])
    assert path.suffix=='.png' and sha(path)==item['sha256'], path
    with Image.open(path) as im:
        assert im.format=='PNG' and im.mode=='RGB' and im.size==(832,480)
        assert rgb_sha(im)==item['rgb_sha256']
        if preprocess:
            from recamdriving.video import preprocess_frame
            import torch
            image=preprocess_frame(im)
            assert torch.equal(image,torch.from_numpy(np.array(im)).permute(2,0,1).float().div_(255.).mul_(2.).sub_(1.))

def prepare(route, preprocess=False):
    assert route in ('recon_recam','qwen_recam')
    assert sha(SRC)==CONFIG['prepared_manifest_sha256']
    src=index(read(SRC)['rows'])
    qsha=None
    if route=='qwen_recam':
        qsha=sha(QWEN)
        incoming=read(QWEN)
        assert incoming['route']=='qwen' and incoming['recipe'] and incoming['provenance']
        assert incoming['canvas_wh']==[832,480] and incoming['source_manifest_sha256']==sha(SRC)
        applied=index(incoming['rows'])
        old_rgb={}
        for c in CAMERAS:
            prior=read(REC/'merged/keep'/c/'complete.json')
            assert prior['camera']==c and prior['source_manifest_sha256']==sha(SRC)
            old_rgb.update({(c,f['raw']):f['frame_rgb_sha256'] for f in prior['rows']})
    rows=[]
    for camera,raw in sorted(src):
        r=src[camera,raw]
        assert r['source_timestamp_s']==r['condition_timestamp_s']==r['timestamp_s']
        assert r['T_source_world_from_camera']==r['T_target_world_from_camera'] and not r['lateral_offset_m']
        x=r['condition']
        assert x['rgb_sha256']!=r['source']['rgb_sha256']
        assert Path(x['path'])==SRC.parent/camera/'condition'/f'raw{raw:03d}.png'
        check_image(x, preprocess and not qsha)
        item=x
        if qsha:
            a=applied[camera,raw]
            assert a['source_condition_sha256']==x['sha256']
            assert a['frame_rgb_sha256'] not in (r['source']['rgb_sha256'],x['rgb_sha256'],old_rgb[camera,raw])
            item=dict(path=a['frame_path'], sha256=a['frame_sha256'], rgb_sha256=a['frame_rgb_sha256'])
            check_image(item,preprocess)
        rows.append(dict(raw=raw,camera=camera,timestamp_s=r['timestamp_s'],source_condition_sha256=x['sha256'],
                         source=item,condition=item))
    jobs=[]
    for camera in CAMERAS:
        for start,end in WINDOWS:
            rows121=[r for r in rows if r['camera']==camera and start<=r['raw']<=end]
            assert [r['raw'] for r in rows121]==list(range(start,end+1)) and len(rows121)==121
            path=OUT/route/'inputs'/camera/f'{start:03d}.json'
            pair=dict(camera=camera,raw_start=start,raw_end=end,route=route,rows=rows121,
                      canvas_wh=[832,480],fps=10,lateral_offset_m=0,checkpoint_sha256=CHECKPOINT_SHA)
            write(path,pair)
            jobs.append(dict(camera=camera,start=start,end=end,path=str(path),sha256=sha(path)))
    plan=dict(route=route,source_manifest_sha256=sha(SRC),qwen_manifest_sha256=qsha,pairs=jobs,
              rgb_source='Qwen precomposited' if qsha else '35K only',source_equals_condition=True,
              steps=50,seed=0,cut_raw=99,paired_frames=726,merged_frames=597,code=sha(__file__),
              upstream=FROZEN,weights=CONFIG['dependencies'])
    write(OUT/route/'plan.json',plan)
    return plan

def main():
    import torch, torchvision, subprocess
    from common import dependency_identity
    from recamdriving.camera import build_lateral_camera_condition
    from recamdriving.pipeline import ReCamDrivingPipeline
    assert not torch.cuda.is_available(), 'Use CPU mode for this entry'
    torch.set_num_threads(1)
    camera=build_lateral_camera_condition(0,dtype=torch.bfloat16)
    assert torch.equal(camera,torch.eye(4,dtype=torch.bfloat16)[:3].reshape(1,12).expand(62,-1))
    route=sys.argv[1] if len(sys.argv)>1 else 'recon_recam'
    plan=prepare(route,True)
    print('Native streaming preprocessing and six input pairs verified',flush=True)
    assert subprocess.check_output(['findmnt','-no','FSTYPE','/cloud/cloud-s3fs'],text=True).strip()=='fuse.s3fs'
    dep=dependency_identity()
    assert all(dep[k]==v for k,v in plan['weights'].items())
    receipt=dict(plan_sha256=sha(OUT/route/'plan.json'),route=route,dependencies=dep,torch=torch.__version__,
                 torchvision=torchvision.__version__,native_preprocess_streamed=597,
                 identity_pose_count=62,merged_frames=597,native_windows=6,smoke_passed=False,
                 raw_tensor_stack_tested=False,gpu_calls=0,optimizer_updates=0)
    write(OUT/route/'cpu.json',receipt)
    print(receipt)
if __name__=='__main__':
    main()
