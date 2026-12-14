"""确认报告右列实际显示的原生PNG与指标N输入逐像素相同。"""
from common import *
from PIL import Image
import numpy as np

def main():
    state=read(LOCAL/'local_execution.json');assert state['phase']=='READY_FOR_VISUAL_AND_PUBLICATION_REVIEW'
    root=Path(state['unpacked'])/'replay';rows=[]
    for raw in TARGET:
        for field in ['static','a20','joint','delete_a9']:
            a=root/f'run/exports/N/{raw:03d}/{field}.png';b=LOCAL/f'native_frames/{raw:03d}/{field}.png'
            with Image.open(a) as x,Image.open(b) as y:
                mode='RGBA' if field=='a20' else 'RGB';x=np.asarray(x.convert(mode));y=np.asarray(y.convert(mode))
            error=int(np.abs(x.astype(int)-y.astype(int)).max());assert error==0,(raw,field,error)
            rows.append(dict(raw=raw,field=field,max_pixel_error=error))
    write(LOCAL/'analysis/native_display_parity.json',dict(passed=True,images=len(rows),max_pixel_error=0,rows=rows,new_model_calls=0))
    print('N display matches metric inputs',len(rows),'images')
    predictions=[]
    for raw in [41,57,58]:
        for stage in ['02_background','03_object']:
            a=root/f'run/groups/C/{stage}/raw{raw:03d}.png';b=root/f'smoke/groups/C/{stage}/raw{raw:03d}.png'
            with Image.open(a) as x,Image.open(b) as y:
                assert x.mode==y.mode and x.size==y.size
                error=int(np.abs(np.asarray(x).astype(int)-np.asarray(y).astype(int)).max())
            assert error==0,(raw,stage,'smoke vs formal',error)
            predictions.append(dict(raw=raw,stage=stage,max_pixel_error=error))
    write(LOCAL/'analysis/smoke_formal_full_parity.json',dict(passed=True,images=6,rows=predictions,new_model_calls=0))
    print('all smoke predictions match formal',len(predictions),'images')

if __name__=='__main__':main()
