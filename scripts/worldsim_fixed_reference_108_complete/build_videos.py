"""108真实帧的10Hz双列回放，不复制尾帧或跨缺帧拼接。"""
from common import *
from PIL import Image,ImageDraw,ImageFont

def build():
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);receipts=[]
    for window,ids in [('opening',list(range(100))),('removal',list(range(112,120)))]:
        for field in ['joint','delete_a9']:
            folder=LOCAL/f'video_frames/{window}_{field}';folder.mkdir(parents=True,exist_ok=True)
            video=LOCAL/f'videos/{window}_{field}.mp4';video.parent.mkdir(exist_ok=True);sources=[]
            for i,raw in enumerate(ids):
                a=LOCAL/f'frames/{raw:03d}/{field}.png';b=LOCAL/f'native_frames/{raw:03d}/{field}.png'
                assert a.exists() and b.exists()
                sources.append(dict(raw=raw,C_sha256=sha(a),N_sha256=sha(b)))
                if not video.exists():
                    image=Image.new('RGB',(960,352),(11,17,27));draw=ImageDraw.Draw(image)
                    for column,(p,label) in enumerate([(a,'固定外观参考扩散 C'),(b,'原生 S1：D＋影域修正')]):
                        with Image.open(p) as im:image.paste(im.convert('RGB'),(column*480,32))
                        draw.text((column*480+10,3),label+f' · raw{raw:03d}',fill=(223,232,245),font=font)
                    image.save(folder/f'{i:03d}.png')
            if not video.exists():subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','10','-i',str(folder/'%03d.png'),'-frames:v',str(len(ids)),'-an','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate,duration,width,height','-of','json',str(video)]))['streams'][0]
            assert int(info['nb_frames'])==len(ids) and info['r_frame_rate']=='10/1' and abs(float(info['duration'])-len(ids)/10)<1e-5
            receipt=dict(window=window,field=field,raw_ids=ids,frames=len(ids),frame_rate=10,source_images=sources,stream=info,copied_tail_frames=0,crossed_missing_frame_gaps=0)
            meta=video.with_suffix('.json')
            if meta.exists():assert read(meta)['source_images']==sources
            write(meta,receipt);receipts.append(receipt)
    write(LOCAL/'analysis/video_validation.json',dict(videos=receipts,source_pixels_modified=False,comparison_labels_added_above_image=True))
    print('videos',[(x['window'],x['field'],x['frames']) for x in receipts],flush=True)

if __name__=='__main__':build()
