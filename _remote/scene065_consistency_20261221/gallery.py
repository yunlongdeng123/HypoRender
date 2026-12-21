"""Small, fixed-scale diagnostic crops. All bulk data remain remote."""
from geometry import D,CAM,SIDES,aliases,save,require,sha
from evaluate import catalog,frames
import numpy as np
import cv2
from pathlib import Path
import json

def main():
    book,extra=catalog([])
    out=D/'evidence'
    out.mkdir(exist_ok=True)
    receipts={}
    for raw,name,side in [(45,'a17',3),(50,'a17',3),(78,'a3',3),(81,'a3',3),(110,'a19',3),(118,'a7',3),(145,'a1',2)]:
        images=frames(book,extra,raw)
        with np.load(D/f'motion/{raw:03}.npz') as g:
            p=g[SIDES[side]]
        p=p[p[:,4]==next(n for n,a in aliases.items() if a==name)]
        sel=np.linspace(0,len(p)-1,12).astype(int)
        rows=[]
        loc=[]
        for j in range(3):
            parts=[]
            for i,c in enumerate((1,side)):
                xy=p[:,2*i:2*i+2]
                mid=(xy.max(0)+xy.min(0))/2
                w,h=248,204
                left,top=np.clip(np.round(mid-[w/2,h/2]).astype(int),0,[832-w,480-h])
                pts=xy[sel]-[left,top]
                frame=images[c][j][top:top+h,left:left+w].copy()
                if j==0:
                    loc.append(dict(cam=CAM[c],origin=[int(left),int(top)],dots=np.round(pts,2).tolist()))
                parts.append(frame)
            rows.append(np.hstack([parts[0],np.full((h,4,3),20,'B'),parts[1]]))
        line=np.full((4,w*2+4,3),20,'B')
        pic=np.vstack([rows[0],line,rows[1],line,rows[2]])
        dest=out/f'raw{raw:03}.png'
        require(cv2.imwrite(str(dest),pic),'save')
        receipts[dest.name]=dict(sha256=sha(dest.read_bytes()),n=len(p),name=name,raw=raw,pair=SIDES[side],locations=loc)
    save(out/'gallery.json',receipts)

if __name__=='__main__':
    main()

