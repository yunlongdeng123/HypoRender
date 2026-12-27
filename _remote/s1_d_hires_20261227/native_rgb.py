"""Real 960x640 targets. Build once using drivingeditor on the SSD.
Use get_rgb only for training. get_physical_rgb uses rectification for all views.
All observations are indexed by Waymo raw number, never by split-local index.
"""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import json
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
W = Path('/root/autodl-tmp/_wsjob')
SSD = W / HERE.name / 'rgb'
RECORD = HERE / 'records/rgb_check.json'
ORIGINAL = W / 'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065/images'
FRONT = W / 's1_surface_20261226/D/runtime/inputs/image/image_0'
PREP = W / 'S1_full_scene_retrain_20261206/prepared/views.json'
CAL = W / 's1_multiview_a9_20261204/data/calibration.json'
PREP_SHA = '193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4'
CAL_SHA = '5b35e188afe80a86fb306733217b10af2e82eee7d3c18df21e7f368f0b04197a'
CAMS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
WH = (960,640)

def checked(path, expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError('SHA-256 mismatch ' + str(path))
    return data

@lru_cache(None)
def maps(cam):
    c = json.loads(checked(CAL, CAL_SHA))[cam]
    assert c['source_size'] == [1920,1280] and (c['W'],c['H']) == (480,320)
    k = np.asarray(c['K'])
    high = np.diag([2.,2.,1.]) @ k
    native = np.diag([4.,4.,1.]) @ k
    return cv2.initUndistortRectifyMap(native, np.asarray(c['source_distortion']),
                                       None, high, WH, cv2.CV_32FC1)

def get_physical_valid(camera_name):
    x,y = maps(camera_name)
    return torch.from_numpy((x >= 0) & (x < 1919) & (y >= 0) & (y < 1279))

@lru_cache(1)
def _manifest():
    receipt = json.loads(RECORD.read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['source_py'] != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Rebuild the 960 targets and verify this loader')
    return json.loads(checked(SSD/'manifest.json', receipt['manifest_sha256']))

def _key(raw, cam, legacy):
    if raw not in range(199) or cam not in CAMS:
        raise ValueError((raw,cam))
    split = 'holdout' if raw % 5 == 4 else 'train'
    if legacy:
        if cam != CAMS[0] or split != 'train':
            raise ValueError('Legacy front targets are training-only')
        return f'train/legacy_front/{raw:03}.u16'
    return f'{split}/physical/{raw:03}_{cam}.u8'

def _load(raw, cam, legacy):
    key = _key(raw,cam,legacy)
    data = checked(SSD/key, _manifest()[key])
    a = np.frombuffer(data, dtype='<u2' if legacy else 'u1').reshape(640,960,3)
    # Legacy samples store the exact 2x2 sum to avoid rounding RGB to 8 bits.
    x = np.ascontiguousarray(a.transpose(2,0,1),dtype=np.float32)
    x /= 1020. if legacy else 255.
    return torch.from_numpy(x)

def get_rgb(raw: int, camera_name: str):
    """Training tensor on CPU, float32 RGB [3,640,960] in [0,1]."""
    if raw % 5 == 4:
        raise ValueError('Training cannot read holdout RGB')
    return _load(raw, camera_name, camera_name == CAMS[0])

def get_physical_rgb(raw: int, camera_name: str):
    """Physical camera evaluation, including rectified CAM_FRONT."""
    return _load(raw,camera_name,False)

def _ensure(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Refuse to overwrite inconsistent cache ' + str(path))
    else:
        part = path.with_suffix(path.suffix + '.part')
        with part.open('xb') as f:
            f.write(data)
        part.rename(path)
    digest = sha256(data).hexdigest()
    checked(path,digest)
    return digest

def _score(high, low, valid):
    avg = cv2.resize(high.astype('f'), (480,320), interpolation=cv2.INTER_AREA)
    error = np.abs(avg-low)[valid]
    return [error.mean(dtype='d'), np.sqrt((error**2).mean(dtype='d')), float(error.max())]

def build():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert __debug__ and not SSD.is_symlink()
    views = {(v['raw'],v['camera']):v for v in json.loads(checked(PREP,PREP_SHA))}
    assert len(views) == 597
    cache = {}
    digests = sha256()
    errors = {}
    valid_counts = {}
    front_diff = 0.
    for j,cam in enumerate(CAMS):
        valid = get_physical_valid(cam).numpy()
        x,y = maps(cam)
        valid_counts[cam] = int(valid.sum())
        for raw in range(199):
            row = views[raw,cam]
            held = raw%5 == 4
            # views.json 'train' also withheld an obsolete contiguous split.
            # The live D sampler and 480 baseline use raw%5, exclusively.
            assert row['K'] == json.loads(checked(CAL,CAL_SHA))[cam]['K']
            jpg = (ORIGINAL/f'{raw:03}_{j}.jpg').read_bytes()
            digests.update(sha256(jpg).digest())
            image = cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
            assert image.shape == (1280,1920,3)
            high = cv2.remap(image,x,y,cv2.INTER_LINEAR)
            old = cv2.imdecode(np.frombuffer(checked(row['image'],row['sha256']),np.uint8),1)
            low_valid = cv2.imread(row['valid'],0)>0
            # Old K is exactly half the new K. Its samples coincide at the top
            # left of every 2x2 cell, *not* at the average of those four samples.
            assert np.array_equal(high[::2,::2],old), (raw,cam,'grid mismatch')
            assert np.array_equal(valid[::2,::2],low_valid)
            split = 'holdout' if held else 'train'
            errors.setdefault('physical/'+split+'/'+cam,[]).append(_score(high,old.astype('f'),low_valid))
            key = _key(raw,cam,False)
            cache[key] = _ensure(SSD/key, high[:,:,::-1].copy().tobytes())
            if not j:
                png = cv2.imread(str(FRONT/f'0065{raw:03}.png'),1)
                assert np.array_equal(png,image), ('legacy source', raw)
                # Original S1 resizes RGB at float64 after division by 255.
                rgb = png[:,:,::-1].astype('d')/255.
                low = cv2.resize(rgb,(480,320)).astype('f')
                gt = cv2.resize(rgb,WH).astype('f')
                z = png[:,:,::-1].astype('<u2')
                sums = z[::2,::2]+z[::2,1::2]+z[1::2,::2]+z[1::2,1::2]
                err = float(np.max(np.abs(gt-sums.astype('f')/1020.)))
                assert err < 1e-7
                front_diff = max(front_diff,err)
                errors.setdefault('legacy/'+split+'/'+cam,[]).append(_score(gt*255.,low*255.,np.ones_like(low_valid)))
                if not held:
                    key = _key(raw,cam,True)
                    cache[key] = _ensure(SSD/key,sums.tobytes())
            if raw%50==0:
                print(cam,raw,len(cache), flush=True)
    assert len(cache)==597+160
    digest = _ensure(SSD/'manifest.json',json.dumps(cache,sort_keys=True,indent=1).encode())
    summary = {k:dict(n=len(e),mae=float(np.mean(e,axis=0)[0]),rmse_frame_mean=float(np.mean(e,axis=0)[1]),
                      max_frame_mae=float(np.max(e,axis=0)[0]),max_channel_error=float(np.max(e,axis=0)[2])) for k,e in errors.items()}
    receipt = dict(status='VERIFIED', source_py=sha256(Path(__file__).read_bytes()).hexdigest(),
        manifest_sha256=digest, calibration_sha256=CAL_SHA, views_sha256=PREP_SHA, input_jpeg_digest_camera_then_raw=digests.hexdigest(),
        source=str(ORIGINAL), legacy_source=str(FRONT), cache=str(SSD), cache_images=len(cache),
        storage_bytes=sum((SSD/k).stat().st_size for k in cache),WH=WH, opencv=cv2.__version__, training_views=480,held_views=117,
        stale_views_train_flags_ignored=sum(v['train']!=(v['raw']%5!=4) for v in views.values()),
        original_physical_grid_exact_frames=597,physical_valid_pixels=valid_counts, front_decoded_equal=199, legacy_cv2_abs_max_0_1=front_diff,
        downsample_2x2_average_vs_original_480_in_8bit=summary,
        notes=['Legacy front training uses cv2.resize of floating-point sensor RGB, without rectification.',
               'Physical cameras use the original full-size Waymo JPEG, Brown remap and doubled focal lengths and principal points.',
               'All physical RGB and validity samples on the even subgrid equal the historical 480 references.',
               'The 2x2 average error includes a subpixel offset and filtering. It is not a calibration residual.',
               'Evaluation uses rectification for all three cameras. Training rejects all 39 held times.'])
    _ensure(RECORD,(json.dumps(receipt,indent=1,allow_nan=False)+'\n').encode())
    print(json.dumps(receipt,indent=1))
    for c in CAMS:
        for fn,raw in [(get_rgb,0),(get_physical_rgb,4)]:
            x = fn(raw,c)
            assert x.shape==(3,640,960) and x.dtype==torch.float32 and x.is_contiguous() and 0<=x.min() and x.max()<=1
        try:
            get_rgb(4,c)
        except ValueError:
            continue
        raise AssertionError('Access to held-out training image')
    print('RGB_INTERFACE_OK')

if __name__=='__main__':
    build()
