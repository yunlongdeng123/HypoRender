"""为新增59帧生成场景与车辆图审页；只生成缩略图，不改来源像素。"""
from common import *
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np

def build():
    ids=[raw for raw in range(41,100) if (LOCAL/f'frames/{raw:03d}/joint.png').exists()]
    out=LOCAL/'analysis/review_sheets';out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16);sheets=[]
    for field in ['joint','delete_a9']:
        for page,start in enumerate(range(0,len(ids),12)):
            seq=ids[start:start+12];canvas=Image.new('RGB',(1280,3*238),(12,17,27));d=ImageDraw.Draw(canvas)
            for i,raw in enumerate(seq):
                x=(i%4)*320;y=(i//4)*238
                with Image.open(LOCAL/f'frames/{raw:03d}/{field}.png') as im:canvas.paste(im.convert('RGB').resize((320,213)),(x,y+25))
                d.text((x+6,y+3),f'raw{raw:03d} · '+('保留A9' if field=='joint' else '移除A9'),font=font,fill='white')
            target=out/f'{field}_{page:02d}.png';canvas.save(target);sheets.append(dict(kind=field,raw_ids=seq,path=target.relative_to(LOCAL).as_posix()))
    for page,start in enumerate(range(0,len(ids),6)):
        seq=ids[start:start+6];canvas=Image.new('RGB',(640,len(seq)*168),(12,17,27));d=ImageDraw.Draw(canvas)
        for i,raw in enumerate(seq):
            src=[LOCAL/f'native_frames/{raw:03d}/a20.png',LOCAL/f'frames/{raw:03d}/a20.png']
            ims=[Image.open(p).convert('RGBA') for p in src];boxes=[Image.fromarray((np.asarray(im.getchannel('A'))>=128).astype('uint8')*255).getbbox() for im in ims];boxes=[b for b in boxes if b]
            box=(max(0,min(b[0] for b in boxes)-6),max(0,min(b[1] for b in boxes)-6),min(480,max(b[2] for b in boxes)+6),min(320,max(b[3] for b in boxes)+6))
            for col,(im,label) in enumerate(zip(ims,['原生S1','固定外观参考C'])):
                patch=ImageOps.contain(im.crop(box),(300,136),Image.Resampling.NEAREST)
                bg=Image.new('RGBA',patch.size,(100,109,121,255));bg.alpha_composite(patch)
                canvas.paste(bg.convert('RGB'),(col*320+(320-patch.width)//2,i*168+28+(136-patch.height)//2))
                d.text((col*320+6,i*168+3),f'raw{raw:03d} · '+label,font=font,fill='white');im.close()
        target=out/f'actor_{page:02d}.png';canvas.save(target);sheets.append(dict(kind='a20_native_vs_C',raw_ids=seq,path=target.relative_to(LOCAL).as_posix()))
    write(LOCAL/'analysis/review_sheet_index.json',dict(new_frames=ids,sheets=sheets,source_pixels_modified=False))
    print('review sheets',len(sheets),'frames',len(ids))

if __name__=='__main__':build()
