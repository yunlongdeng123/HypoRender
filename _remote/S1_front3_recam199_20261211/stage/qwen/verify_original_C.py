"""Replay the actual archived C outputs before applying that pipeline to35K."""
import numpy as np
from PIL import Image
import pipeline as p
from motion_proj.worldsim_v9.native_reference_composition import compose

def main():
    rows=[];root=p.ORIGINAL/'run';target=p.HERE/'original_C_replay'
    for raw in (1,57):
        dest=target/f'{raw:03d}'
        if not dest.exists():compose(root,p.DUAL,'C',raw,target)
        for name in ('static.png','a20.png','joint.png','delete_a9.png'):
            source=root/f'exports/C/{raw:03d}'/name
            with Image.open(source) as x,Image.open(dest/name) as y:
                assert x.mode==y.mode and x.size==y.size
                error=int(abs(np.asarray(x).astype('i2')-np.asarray(y).astype('i2')).max());assert error==0,(raw,name,error)
            rows.append(dict(raw=raw,file=name,max_pixel_error=error,original_sha256=p.sha(source),replay_sha256=p.sha(dest/name)))
    anchor=p.read(root/'exports/C/119/provenance.json')
    assert anchor['bypass']=='approved_full_frame_anchor' and not anchor['contains_observed_rgb']
    p.write(p.HERE/'original_C_replay.json',dict(passed=True,rows=rows,gpu_calls=0,model_calls=0,archived119_exception=dict(provenance=anchor,algorithm_replay_performed=False,reason='Historical groups/A/04_composite/119/static.png is no longer present; actual archived final119 explicitly records approved_full_frame_anchor. This old bypass is disabled for35K.'),scope='Actual old C raw001 ROI and raw057 full-RGBA output method verification; none of these images are fed to the35K pipeline'))
    print('ACTUAL_ORIGINAL_C_REPLAY_PASSED',len(rows),flush=True)
if __name__=='__main__':main()
