"""Selected views, unchanged exposure and common image scale."""
from paired import *
from PIL import Image
def draw():
    prep,logs,_=inputs(False)
    folder=ROOT/'figures'
    folder.mkdir(exist_ok=True)
    rows=[]
    for i in m.FOUR+[134,194]:
        images=[]
        for k in ([1,3] if i in m.FOUR else [3]):
            a,b=[m.load(i,k,prep,[v]) for v in logs]
            x,y,z,o,beam=a['rays'].T;x=x.astype(int);y=y.astype(int)
            use=a['added'][y,x]&(o==0)
            old=use&(a['front_lower']>=.5);new=use&(b['front_lower']>=.5)
            heat=(a['gt']*.45).astype('B')
            for select,color in [(use,[120,153,173]),(old&~new,[55,239,192]),(old&new,[255,170,59]),(~old&new,[255,67,99])]:
                heat[y[select],x[select]]=color
            diff=np.uint8(np.clip(np.abs(a['keep'].astype('i')-b['keep'])*8,0,255))
            def mass(d):return m.cv2.applyColorMap(np.uint8(d['a3'].clip(0,1)*255+.5),m.cv2.COLORMAP_INFERNO)[:,:,::-1]
            images.append(np.vstack([a['gt'],a['keep'],b['keep'],diff,mass(a),mass(b),heat,b['delete']]))
        dst=folder/f'a3_{i:03}.png'
        result=np.hstack(images)
        Image.fromarray(result).save(dst)
        assert np.array_equal(np.array(Image.open(dst)),result)
        rows.append(dict(file=dst.name,sha256=m.sha(dst),bytes=dst.stat().st_size,raw=i))
    m.save(HERE/'records/figures.json',rows)
    print(sum(r['bytes'] for r in rows))
if __name__=='__main__':draw()
