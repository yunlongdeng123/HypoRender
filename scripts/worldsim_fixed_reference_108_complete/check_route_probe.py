"""只读原始预测检查ROI→完整RGBA路线边界；不追加模型调用。"""
from common import *
from content_cache import local_sources
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np

def main():
    script=f'''from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image
r=Path({REMOTE!r});checks=[];files=[]
for raw in [41,57]:
 for stage in ['02_background','03_object']:
  with Image.open(r/f'run/groups/C/{{stage}}/raw{{raw:03d}}.png') as a,Image.open(r/f'smoke/groups/C/{{stage}}/raw{{raw:03d}}.png') as b:error=int(np.abs(np.asarray(a).astype(int)-np.asarray(b).astype(int)).max())
  assert error==0;checks.append(dict(raw=raw,stage=stage,max_pixel_error=error))
for raw in [56,57]:
 for tag,name in [('input',f'run/assets/{{raw:03d}}/a20_model.png'),('prediction',f'run/groups/C/03_object/raw{{raw:03d}}.png'),('final',f'run/exports/C/{{raw:03d}}/a20.png')]:
  p=r/name;files.append(dict(path='replay/'+name,raw=raw,tag=tag,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
result=dict(checks=checks,files=files,new_model_calls=0);(r/'route_formal_probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))'''
    info=json.loads(ssh(script));sources=local_sources(info['files']);out=LOCAL/'analysis/route_boundary';out.mkdir(parents=True,exist_ok=True)
    for row in info['files']:
        target=out/f'{row["raw"]:03d}_{row["tag"]}.png'
        if not target.exists():
            if row['sha256'] in sources:os.link(sources[row['sha256']],target)
            else:subprocess.run(['scp','wm-vgpu-1011:'+REMOTE+'/'+row['path'].removeprefix('replay/'),str(target)],check=True)
        assert sha(target)==row['sha256']
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);canvas=Image.new('RGB',(960,480),(12,17,27));draw=ImageDraw.Draw(canvas)
    for i,raw in enumerate([56,57]):
        with Image.open(LOCAL/f'native_frames/{raw:03d}/a20.png') as im:
            box=Image.fromarray((np.asarray(im.getchannel('A'))>=128).astype('uint8')*255).getbbox();box=(max(0,box[0]-12),max(0,box[1]-12),min(480,box[2]+12),min(320,box[3]+12))
        for col,(tag,label) in enumerate([('input','模型输入'),('prediction','原始预测'),('final','透明提取与注册后')]):
            with Image.open(out/f'{raw:03d}_{tag}.png') as im:
                im=im.convert('RGBA')
                if im.size==(480,320) and (raw==57 or tag=='final'):im=im.crop(box)
                im=ImageOps.contain(im,(310,204),Image.Resampling.NEAREST);bg=Image.new('RGBA',im.size,(80,85,93,255));bg.alpha_composite(im)
            canvas.paste(bg.convert('RGB'),(col*320+(320-im.width)//2,i*240+32+(204-im.height)//2))
            if tag=='input':label='ROI输入' if raw==56 else '完整RGBA输入'
            draw.text((col*320+6,i*240+4),f'raw{raw:03d} '+label,font=font,fill='white')
    info['visualization']='ROI input/prediction show full model canvas; complete-frame input/prediction and final actors crop native alpha128 support with12px context'
    footprints=[]
    for raw in [56,57]:
        with Image.open(out/f'{raw:03d}_input.png') as im:
            alpha=np.asarray(im.getchannel('A'));ys,xs=np.where(alpha>=128)
            footprints.append(dict(raw=raw,layout='ROI' if raw==56 else 'complete_RGBA',input_size=list(im.size),alpha128_pixels=int((alpha>=128).sum()),alpha128_bbox=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]))
    info['input_footprint']=footprints
    info['frame56_to57_input_alpha128_area_ratio']=footprints[0]['alpha128_pixels']/footprints[1]['alpha128_pixels']
    canvas.save(out/'stages_056_057.png');write(LOCAL/'analysis/route_formal_probe.json',info)
    print('formal41 and57 match smoke;4 images max_error0;route figure saved')

if __name__=='__main__':main()
