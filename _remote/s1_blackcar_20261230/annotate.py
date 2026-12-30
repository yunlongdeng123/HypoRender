"""Reference tiles in the actual front supervision grid; labels are not composited in this guide."""
import cv2, numpy as np, json,os
from pathlib import Path
cv2.setNumThreads(1)
W=Path('/root/autodl-tmp/_wsjob')
I=W/'s1_h35_20261227/coord/D/runtime/inputs'
A=W/'s1_blackcar_20261230'
def img(i):
 return cv2.resize(cv2.imread(str(I/'image/image_0'/f'0065{i:03}.png')),(480,320),interpolation=cv2.INTER_AREA)
def get(i):
 l=cv2.imread(str(I/'mask/mask_0/Annotations'/f'0065{i:03}.png'),0)[::4,::4]
 return l
def guide(seq,cols,scale,x0,y0,name,show=None):
 row=[];rows=[]
 for i in seq:
    a=img(i)
    if show:a=show(i,a)
    chip=cv2.resize(a[y0:,x0:],None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    chip=cv2.copyMakeBorder(chip,22,0,23,4,cv2.BORDER_CONSTANT,value=(18,18,18))
    cv2.putText(chip,str(i),(0,13),0,.37,(150,255,84),1,16)
    for x in range(0,480-x0,10):
        xx=23+scale*x
        cv2.putText(chip,str(x),(xx-2,14),0,.32,(215,219,227),1,16)
        cv2.line(chip,(xx,18),(xx,22),(80,200,200))
    for y in range(0,320-y0,10):
        yy=22+scale*y
        cv2.putText(chip,str(y),(0,yy+4),0,.32,(215,219,227),1,16)
        cv2.line(chip,(18,yy),(23,yy),(80,200,200))
    row.append(chip)
    if len(row)==cols:rows.append(np.hstack(row));row=[]
 assert not row
 cv2.imwrite(str(A/name),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,96])
if __name__=='__main__':
 guide([78,79,80,81,84,85,86,87,88,89],2,3,360,200,'ch1.jpg')
 guide(range(96,108),3,4,410,220,'ch2.jpg')
 guide(range(108,118),5,5,445,240,'ch3.jpg')
