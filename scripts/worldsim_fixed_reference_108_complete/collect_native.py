"""取回评价N的原始显示PNG，车辆保持真实RGBA；不使用旧烘焙棋盘背景预览。"""
import zipfile
from common import *
from PIL import Image

def main():
    if (LOCAL/'analysis/native_collection.json').exists():
        print('native presentation already collected');return
    script=f'''from pathlib import Path
import json,zipfile,hashlib
r=Path({REMOTE!r});target=r/'native_presentation.zip';files=[]
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
 for raw in list(range(100))+list(range(112,120)):
  for field in ['static','joint','delete_a9','a20']:
   p=r/f'run/exports/N/{{raw:03d}}/{{field}}.png';name=f'native_frames/{{raw:03d}}/{{field}}.png';z.write(p,name);files.append(dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
print(json.dumps(dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),files=files)))'''
    info=json.loads(ssh(script));target=LOCAL/'transfers/native_presentation.zip'
    subprocess.run(['scp','wm-vgpu-1011:'+info['path'],str(target)],check=True);assert sha(target)==info['sha256']
    with zipfile.ZipFile(target) as z:assert z.testzip() is None;z.extractall(LOCAL)
    for row in info['files']:assert sha(LOCAL/row['path'])==row['sha256']
    for raw in TARGET:
        p=LOCAL/f'native_frames/{raw:03d}'
        with Image.open(p/'a20.png') as im:
            assert im.mode=='RGBA' and im.size==(480,320);im.getchannel('A').save(p/'a20_alpha.png')
    write(LOCAL/'analysis/native_collection.json',dict(**info,actual_RGBA=True,render_or_model_calls=0))
    print('native PNG collection',len(info['files']))

if __name__=='__main__':main()
