"""CPU-only Qwen frame to ReCam source validation with the production ReCam interpreter."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image
import torch
from recam692 import canvas, png, sha
from recamdriving import video


def transition(img):
    target=canvas(img)
    expected=np.pad(np.asarray(img.resize((720,480),Image.Resampling.LANCZOS)),
                    ((0,0),(56,56),(0,0)),mode='reflect')
    assert target.size==(832,480) and np.array_equal(expected,np.asarray(target))
    value=video.preprocess_frame(target)
    direct=torch.from_numpy(expected).permute(2,0,1).float().div_(255.).mul_(2.).sub_(1.)
    assert value.shape==(3,480,832) and torch.equal(value,direct) and torch.isfinite(value).all()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


if __name__=='__main__':
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('CPU validation required')
    torch.set_num_threads(1)
    path=Path(sys.argv[1])
    if len(sys.argv)==2:
        # Same RGB reconstruction as the Qwen CPU input test.
        with Image.open(path) as im:
            source=im.crop((960,0,1920,640))
            result=dict(preprocessed=transition(source))
    else:
        rec=json.loads(path.read_bytes())
        native=json.loads(Path(sys.argv[2]).read_bytes())
        assert rec['native_sha256']==native['sha256']
        assert rec['cold_restore'] and rec['camera']==native['camera'] and rec['raw']==native['raw']
        src=transition(png(Path(rec['path']),rec))
        cond=transition(png(Path(native['path']),native))
        assert src!=cond
        result=dict(source_tensor=src,condition_tensor=cond,source_sha256=rec['sha256'],
                    condition_sha256=native['sha256'],frame=rec['raw'],camera=rec['camera'])
    result.update(recam_calls=0,preprocess_sha256=sha(video.__file__),real_pixels=True)
    print(json.dumps(result,sort_keys=True))
