"""Export only the original, selected camera JPEGs. Metadata and raw sensor data remain remote."""
import argparse, json, hashlib
from pathlib import Path
from read_scene import frames,digest
def export(scene, source, selected, out, cameras):
    track=json.loads((scene/'tracks.json').read_bytes())
    assert digest(source)==track['sha256']
    out.mkdir(exist_ok=True,parents=True)
    records={}
    for i,m in enumerate(frames(source)):
        if i>max(selected):break
        if i not in selected:continue
        assert track['context']==m.context.name and track['frames'][i]['us']==m.timestamp_micros
        for cam in m.images:
            if cam.name not in cameras:continue
            p=out/f"c{cam.name}_{i:03d}.jpg"
            assert cam.image.startswith(b'\xff\xd8')
            if p.exists():assert p.read_bytes()==cam.image
            else:p.write_bytes(cam.image)
            records[p.name]=hashlib.sha256(cam.image).hexdigest()
    assert len(records)==len(selected)*len(cameras)
    (out/'media.json').write_text(json.dumps(records,indent=2,sort_keys=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for x in ['scene','source','out']:ap.add_argument(x,type=Path)
    ap.add_argument('--frames',nargs='+',type=int,required=True)
    ap.add_argument('--cameras',nargs='+',type=int,default=[1])
    args=ap.parse_args()
    export(args.scene,args.source,args.frames,args.out,args.cameras)
