"""Scene 065, track 4: manually traced visible car regions on the native front supervision grid.
Only add confirmed interior pixels left unlabeled. The archived inputs remain immutable.
"""
import json,sys,os,hashlib
from pathlib import Path
import numpy as np,cv2
from annotate import img,get,A,W,I,guide
F=W/'s1_vehicle_full_20261230'
OUT=F/'fixed'
HERE=Path(__file__).resolve().parent
# x,y relative to the upper left corner of the reference tile (annotate.py).
P={
78:[(12,51),(15,40),(20,37),(20,33),(29,34),(38,25),(48,19),(55,17),(77,16),(119,18),(119,96),(86,95),(70,91),(67,102),(63,106),(57,105),(53,98),(51,86),(26,73),(19,76),(14,71)],
79:[(16,53),(19,40),(24,38),(24,34),(33,36),(45,24),(56,19),(69,18),(119,19),(119,100),(95,99),(76,94),(73,105),(69,110),(63,110),(59,105),(57,90),(29,76),(24,79),(20,75)],
80:[(20,54),(23,43),(27,40),(28,36),(38,37),(49,27),(58,22),(71,20),(119,21),(119,108),(102,107),(82,100),(80,110),(76,114),(70,114),(66,108),(63,93),(33,78),(27,82),(23,77)],
81:[(23,56),(26,44),(31,41),(32,38),(42,39),(57,27),(66,23),(81,22),(119,23),(119,111),(110,110),(91,103),(88,115),(84,119),(77,119),(73,114),(69,96),(36,81),(30,84),(26,79)],
84:[(35,61),(38,52),(43,49),(47,48),(49,45),(58,46),(73,33),(84,28),(98,27),(119,29),(119,119),(91,119),(89,109),(51,92),(44,95),(39,90)],
85:[(39,64),(42,55),(46,52),(52,51),(54,48),(63,48),(78,36),(87,31),(100,29),(119,30),(119,119),(99,119),(55,95),(48,98),(42,94)],
86:[(44,68),(46,58),(51,54),(57,53),(60,50),(70,50),(85,37),(96,32),(108,31),(119,32),(119,119),(104,119),(61,98),(52,101),(48,97)],
87:[(47,69),(50,60),(55,56),(63,55),(66,52),(76,53),(91,40),(102,35),(112,33),(119,34),(119,119),(109,119),(65,101),(57,104),(52,100)],
88:[(51,73),(54,62),(60,59),(68,58),(71,55),(80,55),(101,39),(113,36),(119,36),(119,119),(113,119),(70,105),(61,108),(56,103)],
89:[(56,75),(58,65),(63,61),(73,60),(76,57),(86,58),(105,44),(117,39),(119,39),(119,119),(74,108),(66,111),(61,107)]
}
# The car clips both the bottom and right borders here. Outline only the visible nose.
for r,(x0,y0,x1,y1,x2,y2,x3) in enumerate([
 (37,72,41,62,48,57,42),(40,74,44,64,52,59,45),(43,76,47,66,54,61,48),
 (46,78,50,68,57,62,50),(48,79,53,69,60,64,52),(50,81,54,70,63,65,54),
 (52,82,56,71,65,66,56),(54,83,58,72,67,67,58),(55,84,59,73,68,68,58),
 (56,84,60,73,68,69,59),(57,85,61,74,69,69,60)],97):
 P[r]=[(x0,y0),(x1,y0-3),(x1,y1),(x2,y2),(69,y2),(69,99),(x3,99),(x0,y0+5)]
for r,(x,y,u,v,z) in enumerate([(22,65,27,55,50),(23,66,28,56,51),(24,67,29,57,52),(26,68,30,58,54),(27,69,32,59,56),(28,70,33,61,58),(30,71,34,64,62),(32,72,34,71,70),(34,73,34,73,73)],108):
 P[r]=[(x,y),(u,y-1),(u,v),(34,z),(34,79),(min(x+1,34),79)]
def shape(i):
 mask=np.zeros((320,480),np.uint8)
 if i in P:
    shift=(360,200) if i<97 else (410,220) if i<108 else (445,240)
    cv2.fillPoly(mask,[np.int32(P[i])+np.int32(shift)],1)
 return mask>0
def correction(i):
 legacy=get(i).copy()
 dyn=cv2.imread(str(I/'dynamic_masks/dynamic_mask_0'/f'0065{i:03}.png'),0)
 assert set(np.unique(dyn))<={0,255} and legacy.shape==dyn.shape==(320,480)
 old=legacy==4
 poly=shape(i)
 # Shrink the uncertain outline by a pixel. Do not erode clipped image borders.
 core=cv2.erode(poly.astype('B'),np.ones((3,3),'B'),borderType=cv2.BORDER_REPLICATE)>0
 add=core & (legacy==0) & (dyn==0)
 labels=np.where(add,4,legacy).astype('B')
 newdyn=np.where(add,255,dyn).astype('B')
 assert (labels[~add]==legacy[~add]).all() and (newdyn[~add]==dyn[~add]).all()
 return labels,newdyn,add,poly,core
def visual(i,img):
 labels,dyn,add,poly,_=correction(i)
 a=img.astype(float)
 a[add]=a[add]*.55+np.array([50,180,240])*.45
 cv2.drawContours(a,cv2.findContours(poly.astype('B'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(200,250,140),1)
 return np.uint8(a)
def export(write):
 records=[]
 for i in sorted(P):
    labels,dyn,add,poly,core=correction(i)
    if not add.any():continue
    report=dict(raw=i,traced=int(poly.sum()),core=int(core.sum()),before=int((get(i)==4).sum()),added=int(add.sum()),after=int((labels==4).sum()))
    for sub,m in [('mask/mask_0/Annotations',np.repeat(np.repeat(labels,4,0),4,1)),('dynamic_masks/dynamic_mask_0',dyn)]:
        relative=f'{sub}/0065{i:03}.png'
        f=OUT/relative
        original=cv2.imread(str(I/relative),0)
        changed=np.repeat(np.repeat(add,4,0),4,1) if m.shape!=add.shape else add
        assert m.shape==original.shape
        m[~changed]=original[~changed]
        assert np.array_equal(changed,m!=original)
        if write:
            f.parent.mkdir(exist_ok=True,parents=True)
            if not f.exists():
                with f.open('xb') as s:s.write(cv2.imencode('.png',m)[1])
            assert np.array_equal(cv2.imread(str(f),0),m)
            report[sub]=dict(source=hashlib.sha256((I/relative).read_bytes()).hexdigest(),result=hashlib.sha256(f.read_bytes()).hexdigest())
    records.append(report)
 if write:
    obj=dict(track='FDoqPvKui7wiOzIdTqqYiw',actor=4,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             changed=sum(x['added'] for x in records),rows=records)
    receipt=HERE/'repair.json'
    if receipt.is_file():assert json.loads(receipt.read_bytes())==obj
    else:receipt.write_text(json.dumps(obj,indent=1,allow_nan=False))
 print('changes',len(records),sum(r['added'] for r in records),[(r['raw'],r['added']) for r in records])
if __name__=='__main__':
 export('--write' in sys.argv)
 if '--review' in sys.argv:
    guide(sorted(i for i in P if i<97),2,2,360,200,'review1.jpg',visual)
    guide(range(97,117),5,3,410,220,'review2.jpg',visual)
