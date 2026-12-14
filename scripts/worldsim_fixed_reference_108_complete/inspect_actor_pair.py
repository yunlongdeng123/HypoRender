"""从已生成文件检查两帧的输入、原始预测与最终车辆，新增模型调用0。"""
import argparse
from common import *
from content_cache import local_sources
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np

def inspect(frames):
    assert len(frames)==2 and len(set(frames))==2 and set(frames).issubset(TARGET)
    script=f'''from pathlib import Path
import json,hashlib
r=Path({REMOTE!r});rows=[]
for raw in {frames!r}:
 layout=json.loads((r/f'run/assets/{{raw:03d}}/original_object_postprocess.json').read_text())['layer']
 for tag,name in [('input',f'run/assets/{{raw:03d}}/a20_model.png'),('prediction',f'run/groups/C/03_object/raw{{raw:03d}}.png'),('final',f'run/exports/C/{{raw:03d}}/a20.png')]:
  p=r/name;rows.append(dict(path='replay/'+name,raw=raw,tag=tag,layout=layout,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
print(json.dumps(rows))'''
    rows=json.loads(ssh(script));sources=local_sources(rows);out=LOCAL/('analysis/actor_pair_'+'_'.join(f'{r:03d}' for r in frames));out.mkdir(exist_ok=True)
    for row in rows:
        p=out/f'{row["raw"]:03d}_{row["tag"]}.png'
        if not p.exists():
            if row['sha256'] in sources:os.link(sources[row['sha256']],p)
            else:subprocess.run(['scp','wm-vgpu-1011:'+REMOTE+'/'+row['path'].removeprefix('replay/'),str(p)],check=True)
        assert sha(p)==row['sha256']
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);canvas=Image.new('RGB',(960,480),(12,17,27));draw=ImageDraw.Draw(canvas);footprints=[]
    for i,raw in enumerate(frames):
        layout=next(r['layout'] for r in rows if r['raw']==raw)
        with Image.open(LOCAL/f'native_frames/{raw:03d}/a20.png') as im:
            b=Image.fromarray((np.asarray(im.getchannel('A'))>=128).astype('uint8')*255).getbbox();box=(max(0,b[0]-12),max(0,b[1]-12),min(480,b[2]+12),min(320,b[3]+12))
        with Image.open(out/f'{raw:03d}_input.png') as im:footprints.append(dict(raw=raw,layout=layout,input_size=list(im.size),alpha128_pixels=int((np.asarray(im.getchannel('A'))>=128).sum())))
        for col,(tag,label) in enumerate([('input','模型输入'),('prediction','原始预测'),('final','透明提取与注册后')]):
            with Image.open(out/f'{raw:03d}_{tag}.png') as im:
                im=im.convert('RGBA')
                if tag=='final' or layout!='roi':im=im.crop(box)
                im=ImageOps.contain(im,(310,204),Image.Resampling.NEAREST);bg=Image.new('RGBA',im.size,(80,85,93,255));bg.alpha_composite(im)
            canvas.paste(bg.convert('RGB'),(col*320+(320-im.width)//2,i*240+32+(204-im.height)//2));draw.text((col*320+6,i*240+4),f'raw{raw:03d} '+label,font=font,fill='white')
    canvas.save(out/'stages.png');write(out/'receipt.json',dict(frames=frames,files=rows,input_footprints=footprints,new_model_calls=0,human_verdict=None))
    print('actor pair',frames,footprints)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,nargs=2,required=True);inspect(p.parse_args().frames)
