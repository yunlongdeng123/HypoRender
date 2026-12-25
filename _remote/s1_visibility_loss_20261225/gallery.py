"""Compact report views only. No scene arrays or full sequences leave the server."""
import json,hashlib,sys
from pathlib import Path
import four as f
from four import m,np,REC,R
from PIL import Image

def overlay(d):
    x,y,z,owner,_=d['rays'].T
    x=x.astype(int);y=y.astype(int)
    subset=d['added'][y,x]&(owner==0)
    out=np.uint8(d['keep']*.55)
    for cut,color in [(0,[77,213,212]),(.1,[242,181,74]),(.5,[255,63,84])]:
        h=subset&(d['front_lower']>=cut)
        out[y[h],x[h]]=color
    for u,v,*_ in d['common']:out[int(v),int(u)]=[202,255,106]
    return out
def compare(i,prep,logs):
    cards=[]
    for k in [1,3] if i in m.FOUR else [3]:
        a,b=[m.load(i,k,prep,[l]) for l in logs]
        assert np.array_equal(a['gt'],b['gt'])
        cards.append(np.vstack([a['gt'],a['keep'],b['keep'],overlay(a),overlay(b),a['delete'],b['delete']]))
    return np.hstack(cards)
def vc(run):
    q=R/'query'
    checks=[]
    for i in [0,5,10,15]:
        student=np.load(q/'student/front'/f'{i:03}.npz')['rgb'][50:]
        predicted=np.asarray(Image.open(run/'target'/f'{i:03}.png'))[50:]
        masks=np.load(run/'target'/f'{i:03}.npz')
        ok=(masks['visible']&masks['accepted'])[50:]
        no=masks['vehicle'][50:]
        assert not np.any(ok&no)
        overlay=student*.62
        overlay[ok]+=[15,89,63]
        overlay[no]+=[99,15,30]
        checks.append(np.vstack([student,predicted,np.uint8(np.clip(overlay,0,255))]))
    return np.hstack(checks)
def run(test):
    if test:
        prep=m.read(m.REC/'pre.json')
        logs=[m.read(m.REC/'p01.json')]*2
        assert compare(94,prep,logs).shape==(2240,960,3)
        return
    prep,logs=f.viewsets()
    folder=R.parent/'figures'
    folder.mkdir(exist_ok=True)
    files=[]
    def save(name,x):
        path=folder/name
        Image.fromarray(x).save(path,compress_level=5)
        assert np.array_equal(x,np.array(Image.open(path)))
        files.append(dict(file=name,width=x.shape[1],height=x.shape[0],bytes=path.stat().st_size,sha256=m.sha(path)))
    for i in m.FOUR+[134]:save(f'road{i:03}.png',compare(i,prep,logs))
    save('teacher.png',vc(R.parent/'vc01'))
    assert all(v['bytes']<4500000 for v in files)
    m.save(REC/'figures.json',files)
    print('selected',sum(v['bytes'] for v in files))
if __name__=='__main__':run('--self' in sys.argv)
