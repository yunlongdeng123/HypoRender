"""Cross-check the hot regions against static-only RGB and camera-space depth."""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import movies as m
from movies import D,N,H,e,np,sc
from cover_beams import solve

def probe(ctx,k,i,r,s):
    rec,scene,src,beam,pal=ctx
    f=f'{i:03}_{k}.npz';key=(i,sc.CAMS[k])
    a=m.read_np(D/'layers'/f,rec['files'][f]['sha'])
    gt,pred,other=[v for v in sc.cv.frame(scene,src,key).values()]
    assert e.digest(pred.tobytes())==rec['files'][f]['rgb']
    ids,lab,core,ext,dist,valid=m.neighbors(scene,key)
    alpha,dyn,lead,own,salpha=a['prob'].astype('f')
    z=a['depth']
    def err(v):return m.cv2.absdiff(v,gt).astype('f').mean(2)
    diff,alone,omni=map(err,(pred,a['static'],other))
    bname=f'rays_{i:03}.npz'
    ray=m.read_np(N/'cover'/bname,beam[bname])['hits']
    ray=ray[ray['cam']==k]
    if k:
        ix=ray['pix'];zz=ray['depth']
    else:
        row=s[key];P=np.array(row['c2w'])
        Q=solve((ray['xyz']-P[:3,3]/rec['scale'])@P[:3,:3],row,False)
        uv=Q@np.array(scene['rows'][key]['K']).T
        x,y=np.floor(uv[:,:2]/np.maximum(.05,uv[:,2:])).astype('i4').T
        ok=(x>=0)&(x<480)&(y>=0)&(y<320)&(Q[:,2]>.5)
        ix=y[ok]*480+x[ok];zz=Q[ok,2]
    ref=np.full_like(ids,np.inf,dtype='f')
    np.minimum.at(ref.ravel(),ix,zz)
    y,x=np.where(np.isfinite(ref)&ext[::2,::2])
    def quad(v):
        return np.array([v[2*y+p,2*x+q] for p in [0,1] for q in [0,1]])
    zd=ref[y,x]
    cov=(quad(z)>0).all(0)
    hit=cov&(quad(dyn).mean(0)>=.5)&(quad(z).mean(0)<zd-(.25+.015*zd))
    near=dist[2*y,2*x]<=9
    assert (int((hit&near).sum()),int(hit.sum()),int((cov&near).sum()))==(r['rayHits'],r['totalHits'],r['rayN'])
    code=quad(a['owner'])
    strong=(code==code[:1]).all(0)&(quad(lead)>=.5).all(0)
    actor=np.where(strong,code[0].astype('i4')-1,-1)
    solid=(quad(salpha)>=.98).all(0)
    def group(t):
        sel=t&hit
        confirmed=solid&sel
        av=[quad(q).mean(0)[confirmed] for q in [diff,alone,omni]]
        c,n=np.unique(actor[sel],return_counts=True)
        dot=np.zeros((320,480),'B');dot[y[sel],x[sel]]=1
        return dict(n=int(sel.sum()),support=int((t&cov).sum()),unknown=int((sel&(ids[y,x]==255)).sum()),
            actors={str(int(j)):int(h) for j,h in zip(c,n)},stable=int(confirmed.sum()),
            sums=[round(float(v.sum(dtype='d')),4) for v in av],better=int((av[1]<av[0]).sum()),spot=m.heatspot(dot))
    far=ext&(dist>9)&(dyn>=.5)
    gray=ext&(dist<=6)&sc.bg.error(gt,pred)[2]
    assert int(far.sum())==r['farHits'] and int(gray.sum())==r['grayHits']
    def gr(g):
        return dict(count=int(g.sum()),spot=m.heatspot(g))
    return dict(i=i,cam=k,near=group(near),far=group(~near),outside=gr(far),staticGray=gr(gray&((alpha-dyn)>=.5)),
        dynamicGray=gr(gray&(dyn>=.5)),thinGray=gr(gray&(salpha<.5)),staticLeft=int(((1-salpha>.5)&ext).sum()))

def main(k):
    os.sched_setaffinity(0,m.cpus[k*2:k*2+2] or m.cpus)
    ctx=m.context()
    rolling={(r['raw'],r['camera']):r for r in e.read(N/'rolling/rolling.json')['rows']}
    parent=D/(m.files[k]+'.json')
    q=e.read(parent)
    assert q['code']==e.sha(H/'movies.py') and q['layers']==e.sha(D/'layers.json')
    rows=[]
    for i,r in enumerate(q['rows']):
        rows.append(probe(ctx,k,i,r,rolling))
        if i%40==0:print('at',i,m.space())
    m.dump(D/(m.files[k]+'-probe.json'),dict(source=e.sha(H/'probe.py'),parent=e.sha(parent),rows=rows))
    print('PASS',k,len(rows),m.space())
if __name__=='__main__':main(int(sys.argv[1]))
