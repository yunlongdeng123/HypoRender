"""Export only display-sized JPEGs and a playback manifest. Full model and originals stay on the node."""
import argparse,json,os,sys
from pathlib import Path
from PIL import Image
from worker import sha, E, H, read,write

def build(stage):
    native=E/'native35_v4'
    src=native/stage
    checked=read(native/(stage+'_checked.json'))
    m=read(src/'manifest.json')
    assert sha(src/'manifest.json')==checked['manifest']
    assert m['checkpoint_digest']==read(H/'formal.json')['sha256']
    out=E/'review_media'/stage/checked['manifest'][:12]
    out.mkdir(exist_ok=True,parents=True)
    result=dict(checkpoint=m['checkpoint'],inputs={'states':m['inputs']['states']},stage=stage,
        checkpoint_digest=m['checkpoint_digest'],width=m['width'],height=m['height'],fps=m['fps'],
        mode=m['mode'],manifest_sha256=checked['manifest'],rows=[],encoding='JPEG q94 4:4:4')
    count=0
    for r in m['rows']:
        o={k:r[k] for k in ('branch','step','raw','t','phase_reused','body_pose_source','body_pose_measured')}
        o['views']={}
        for v,t in r['views'].items():
            path=Path(t['path'])
            assert path.parts==(r['branch'],v,'raw%03d.png'%r['raw'])
            assert sha(src/path)==t['sha256']
            target=out/path.with_suffix('.jpg')
            target.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(src/path) as img:
                assert img.size==(960,640) and img.mode=='RGB'
                img.save(target.with_suffix('.pending'),format='JPEG',subsampling=0,quality=94,optimize=True)
            target.with_suffix('.pending').replace(target)
            with Image.open(target) as jpg:
                jpg.load()
                assert jpg.size==(960,640)
            seen=t['actors']['ped31']
            o['views'][v]=dict(path=str(target.relative_to(out)),sha256=sha(target),bytes=target.stat().st_size,
                native_sha=t['sha256'],actors={'ped31':{k:seen[k] for k in ['visible_pixels','visible_fraction','visible_box','box']}})
            count+=1
        result['rows'].append(o)
    assert count==8*dict(four=4,clip=17,full=81)[stage]
    write(out/'playback.json',result)
    stats=dict(path=str(out),images=count,bytes=sum(t['bytes'] for r in result['rows'] for t in r['views'].values()),
               stage=stage,playback=sha(out/'playback.json'),native=checked['manifest'])
    write(native/(stage+'_delivery.json'),stats)
    print(json.dumps(stats))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('four','clip','full'))
    args=ap.parse_args()
    build(args.stage)
