"""Seal diagnostic windows from the pre-existing frozen layers. No fit input."""
import os,sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'s1_health20_20270101'),str(H.parent/'s1_visibility_20270101')]
import movies as m
from prepare import read,load,sha,blob,space,N,X,CAMS,np
Y=Path(os.environ['Y'])
def main():
    space()
    rec,scene,src,_,_=m.context()
    out=Y/'coordinates';out.mkdir(exist_ok=True)
    rows=[]
    for name,k,first,raw,n in [('a1',1,167,172,196),('a17',2,55,58,209)]:
        for i in range(first,first+7):
            key=i,CAMS[k]; f=f'{i:03}_{k}.npz'
            ids,lab,core,ext,dist,valid=m.neighbors(scene,key)
            a=load(m.D/'layers'/f,rec['files'][f]['sha'])
            pic=m.sc.cv.frame(scene,src,key);gt=pic['real'];pred=pic['F20']
            with np.load(m.D.parent/'edges20'/('edge_'+f)) as edge:x0,y0,width,h=edge['rect']
            yy,xx=np.indices(ext.shape)
            region=(xx>=x0)&(xx<x0+width)&(yy>=y0)&(yy<y0+(120 if k==1 else h))
            region&=(dist<=6)&m.sc.bg.error(gt,pred)[2]&ext&(a['prob'][1]>=.5)
            y,x=np.nonzero(region)
            if i==raw:assert len(x)==n
            row,=[r for r in read(X/'fixed.json')['actors'][name]['views'] if r['file']==f]
            assert not row['fit']
            dest=out/(name+'_'+f)
            np.savez(dest,y=y//2,x=x//2,yn=y,xn=x)
            rows.append(dict(name=name,raw=i,k=k,n=len(x),file=dest.name,sha=sha(dest)))
    blob(out/'manifest.json',dict(code=sha(H/'coordinates.py'),rows=rows))
if __name__=='__main__':main()
