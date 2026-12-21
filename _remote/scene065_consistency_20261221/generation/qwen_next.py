"""Native ReCam CPU input transition on a real Qwen engineering result, no sampler."""
from pathlib import Path
import sys
import hashlib
import json
import os


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(rec):
    import torch
    import numpy as np
    from PIL import Image
    sys.path.insert(0,'/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/vendor/ReCamDriving/src')
    from recamdriving.video import preprocess_frame
    import recamdriving.video as video
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    source=Path(rec['frame_path'])
    assert sha(source)==rec['frame_sha256']
    assert sha(video.__file__)=='1dc7f317918f47fc880909c770333a839f6954ddc79772991f260bf3fbafd64a'
    with Image.open(source) as im:
        assert im.size==(832,480) and im.mode=='RGB'
        assert hashlib.sha256(im.tobytes()).hexdigest()==rec['frame_rgb_sha256']
        a=preprocess_frame(im)
        b=preprocess_frame(im)
        manual=torch.from_numpy(np.array(im)).permute(2,0,1).float().div_(255.).mul_(2.).sub_(1.)
        assert torch.equal(a,b) and torch.equal(a,manual) and torch.isfinite(a).all()
    return dict(frame_rgb_sha256=rec['frame_rgb_sha256'],source_equals_condition=True,
                shape=list(a.shape),input_sha256=hashlib.sha256(a.numpy().tobytes()).hexdigest(),
                recam_preprocess=sha(video.__file__),recam_model_calls=0)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python validation')
    src,dest=map(Path,sys.argv[1:])
    item=json.loads(src.read_bytes())
    assert item['cold_restore'] and item['identity']['phase']=='initial'
    result=dict(source=sha(src),**check(item))
    temp=dest.with_suffix('.partial.%d'%os.getpid())
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(dest)
