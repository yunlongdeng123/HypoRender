"""Selected native-resolution contact sheets. Front left in each row, adjacent view right."""
import sys
import cv2
import numpy as np
from geometry import D, CAM, check, read, save, require, sha
from evaluate import catalog,frames,BASE
from finish_routes import manifest,digest

def audit(tag):
    require(tag.isidentifier(),'tag')
    light=D/tag/'light'
    end=read(light/'finish.json')
    paired=read(light/'paired_routes.json',end['paired_routes_sha256'])
    s=read(light/'summary.json',paired['summary_sha256'])
    routes=s['routes']
    files=[manifest(k) for k in routes[len(BASE):]]
    require({str(p):digest(p) for p in files}==paired['manifests'],'inputs')
    book,extra=catalog(files)
    require(BASE+list(extra)==routes,'order')
    out=D/'evidence'/tag
    out.mkdir(exist_ok=True)
    fixed=read(D/'evidence/gallery.json')
    h,w=204,248
    result={}
    for name,entry in fixed.items():
        raw=entry['raw']
        images=frames(book,extra,raw)
        prior=cv2.imdecode(np.frombuffer(check(D/'evidence'/name,entry['sha256']),np.uint8),cv2.IMREAD_COLOR)
        rows=[]
        for j,_ in enumerate(routes):
            row=[]
            for loc in entry['locations']:
                cam=next(c for c,n in CAM.items() if n==loc['cam'])
                x,y=loc['origin']
                row.append(images[cam][j][y:y+h,x:x+w])
            pic=np.hstack([row[0],np.full((h,4,3),20,'B'),row[1]])
            if j<3:require(np.array_equal(pic,prior[j*(h+4):j*(h+4)+h]),name+' baseline rows')
            if rows:rows.append(np.full((4,w*2+4,3),20,'B'))
            rows.append(pic)
        ok,buf=cv2.imencode('.png',np.vstack(rows))
        require(ok,'encode')
        file=out/name
        if file.exists():check(file,sha(buf))
        else:file.write_bytes(buf.tobytes())
        result[name]={**entry,'sha256':sha(buf),'base_sha256':entry['sha256']}
    meta=dict(routes=routes,pairs=result,baseline_identical=True,source=digest(light/'finish.json'),script=digest(__file__))
    p=out/'crops.json'
    if p.exists():require(read(p)==meta,'changed output')
    else:save(p,meta)
    print('PASS',len(result),routes,digest(p))
if __name__=='__main__':audit(sys.argv[1])
