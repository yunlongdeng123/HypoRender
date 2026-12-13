"""Stream the actual CPU triplets through the vendor's frame transform, without inference."""
import sys
from pathlib import Path
import json
import recam_bridge as bridge
from recam_bridge import c, prep, Image, HERE, require

def run():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    bridge.vendor_check()
    identity = c.dependency_identity()
    require(identity['vendor_commit']==bridge.VENDOR_SHA and identity['vae_sha256']==bridge.VAE_SHA, "ReCam identity")
    import torch
    torch.set_num_threads(1)
    from recamdriving import video
    require(Path(video.__file__).resolve() == c.VENDOR/'src/recamdriving/video.py', "Vendor import")
    folder = HERE/'selected3'
    meta = c.read(folder/'snapshots.json')
    require(meta['checkpoint']==c.CHECKPOINT_SHA, "Wrong checkpoint")
    traces = {}
    for r in meta['rows']:
        for camera in bridge.CAMERAS:
            name = 'media/'+r['key']+'/'+camera+'_candidate.png'
            path = folder/name
            require(c.sha(path)==meta['files'][name]['sha'], name)
            with Image.open(path) as image:
                require(image.size==(480,320) and image.mode=='RGB', name)
                output = prep.processed(image)
                require(prep.verify_native(image,output)==0., name)
                traces[name] = prep.rgb_sha(output)
    require(len(traces)==93, "Expected 31 x 3 checks")
    out = dict(passed=True, source=c.sha(folder/'snapshots.json'), model=identity, frames=len(traces),
               max_tensor_error=0, resize=[832,555], crop_origin=[0,38], output=[832,480],
               preview_hash=c.object_sha(traces), vendor=bridge.code(), sampling_runs=0)
    c.write(HERE/'preparation.json',out)
    print(json.dumps(out))
if __name__=='__main__':
    run()
