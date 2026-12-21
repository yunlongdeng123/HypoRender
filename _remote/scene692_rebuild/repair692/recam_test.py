"""CPU regression of the 692 input/output contracts, resume checks and overlap arithmetic.

All synthetic states are scoped to a temporary directory. This test cannot
publish any real result, GPU gate or model weights.
"""
import hashlib
import math
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import tempfile

from PIL import Image

import recam692 as m


def negative(fn, expected):
    try:
        fn()
    except RuntimeError as err:
        assert expected in str(err),str(err)
        return
    raise ValueError('failure not detected: '+expected)


def tile(path, c, n, level):
    img=Image.new('RGB',m.RAW_SIZE,(n,c*42+4,level))
    path.parent.mkdir(parents=True,exist_ok=True)
    img.save(path,compress_level=1)
    return dict(camera=c,raw=n,path=str(path),sha256=m.sha(path),
                rgb_sha256=hashlib.sha256(img.tobytes()).hexdigest())


def test(folder,original):
    m.HOME=folder
    m.FINAL=folder/'recam'
    m.SSD=folder/'state'
    native,qwen=[],[]
    checkpoint=m.read(original/'native_check.json')['checkpoint']
    for i in range(m.COUNT):
        for c in m.CAMERAS:
            src=tile(folder/'native'/m.sensor_frame(c,i),c,i,12)
            native.append(dict(src,front_s=i/10))
            out=tile(folder/'qwen'/m.sensor_frame(c,i),c,i,16)
            qwen.append(dict(out,native_sha256=src['sha256']))
    nm,qm=folder/'native/manifest.json',folder/'qwen/manifest.json'
    scene='7458568461947999548_700_000_720_000'
    m.write(nm,dict(scene=scene,checkpoint=checkpoint,source='dense_40k',step=40000,size=list(m.RAW_SIZE),
                    rgb_reference=False,cameras=m.RECIPE['camera_order'],rows=native))
    qdoc=dict(route='qwen',native_manifest_sha256=m.sha(nm),checkpoint=checkpoint,scene=scene,
              smoke_sha256=['test_only'],canvas_wh=list(m.RAW_SIZE),rows=qwen,
              recipe=dict(seed=42,steps=8,photo=False),formal=dict(images=594,forwards=4752,optimizer_updates=0))
    qwen[0]['native_sha256']='broken'
    m.write(qm,qdoc)
    negative(m.inputs,'wrong native')
    qwen[0]['native_sha256']=native[0]['sha256']
    m.write(qm,qdoc)
    hashes,data=m.inputs()
    assert len(data)==594
    windows={}
    for c in m.CAMERAS:
        for s in m.STARTS:
            d=folder/'windows'/f'{c}_{s}'
            d.mkdir(parents=True)
            checkpoint=d/'not_a_real_latent'
            checkpoint.write_bytes(bytes([c,s]))
            rows=m.pair(data,c,s)
            binding=dict(phase='formal',steps=50,start=s,camera=c,pair=m.key(rows))
            frames=[]
            for x in rows:
                n=x['raw']
                f=tile(d/f'{n:03}.png',c,n,20 if s==0 else 23)
                frames.append(dict(f,native_sha256=x['native']['sha256'],qwen_sha256=x['qwen']['sha256'],
                                   window_start=s))
            rec=dict(binding=binding,calls=[1.]*50,cuda_s=50.,reserved_bytes=1,latents=str(checkpoint),
                     latents_sha256=m.sha(checkpoint),frames=frames,replay_sha256=None)
            m.write(d/'complete.json',rec)
            if c==0 and s==0:
                negative(lambda:m.verify(d,dict(binding,start=77),rows),'window identity')
                negative(lambda:m.verify(d,binding,rows,replay='different'),'window identity')
                negative(lambda:m.verify(d,binding,rows[::-1]),'frame chronology')
                checkpoint.write_bytes(b'broken')
                negative(lambda:m.verify(d,binding,rows),'latent checkpoint')
                checkpoint.write_bytes(bytes([c,s]))
            windows[c,s]=m.verify(d,binding,rows)
    root=folder/'test'
    plan=dict(scene=scene,synthetic=True,manifests=hashes)
    m.merge(root,windows,data,plan,dict(verified=False,synthetic=True))
    merged=m.read(m.FINAL/'manifest.json')
    assert [(r['raw'],r['camera']) for r in merged['rows']]==[(i,c) for i in range(198) for c in m.CAMERAS]
    for r in merged['rows']:
        c,i=r['camera'],r['raw']
        start=0 if i<99 else 77
        assert r['window_start']==start and r['sha256']==windows[c,start]['frames'][i-start]['sha256']
    ov=m.read(m.FINAL/'overlap.json')
    for entry in ov['cameras']:
        assert [x['raw'] for x in entry['rows']]==list(range(77,121))
        assert all(math.isclose(x['mae'],1/255,rel_tol=1e-6) for x in entry['rows'])
        seam=entry['seam']
        assert math.isclose(seam['ratio_to_local'],4.,rel_tol=1e-6)
        for k in ('first_mae','second_mae','native_mae','qwen_mae'):
            assert math.isclose(seam[k],1/(3*255),rel_tol=1e-6)
    return dict(test='synthetic CPU fixture',verified=True,frames=594,windows=6,overlap_count=132,
                merged_input_times=198,verified_step_ratio=4.,formal_outputs_created=0,gpu_calls=0,
                rejected=['native_swap','different_window','bad_replay_sha','reverse_order','corrupt_latents'],
                script_sha256=m.sha(__file__),worker_sha256=m.sha(m.__file__))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('tests require Python assertions')
    real=m.HOME
    with tempfile.TemporaryDirectory(prefix='recam_unit_',dir=m.SSD) as tmp:
        result=test(Path(tmp),real)
    m.write(real/'recam_test.json',result)
    print(result)
