"""Static visual evidence at fixed times, including a front pair that gets worse."""
import heldout as h
from heldout import e,read,save,sha,np,Path,CAMS
cv2=e.cv2
def data(i,j,c,folder):
    f=h.module['features']
    p,r,a,K,x,sp=f(i,c);q,s,b,L,y,sq=f(j,c)
    def mutual(x,y):
        return {(v.queryIdx,v.trainIdx) for v,w in cv2.BFMatcher().knnMatch(x,y,k=2) if v.distance<.75*w.distance}
    u,v=np.array(sorted(mutual(x,y)&{(j,i) for i,j in mutual(y,x)})).T
    g=(sp[u]==sq[v]);u=u[g];v=v[g]
    _,ix=np.unique((p[u]//32).astype(int),axis=0,return_index=True)
    u=u[ix];v=v[ix]
    t=b-a;offset=read(e.HERE/'clone/space.json')['offset_m']
    delta=lambda i:(offset[str(i-1)]+offset[str(i+1)])*.5
    z=delta(i)-delta(j)
    candidates=[]
    for dz in (0,z):
        shift=t+[0,0,dz]
        line=np.cross(r[u],shift)@L
        line/=np.linalg.norm(line[:,:2],axis=1)[:,None]
        d=(line*np.c_[q[v],np.ones(len(v))]).sum(1)
        candidates.append(dict(line=line.round(8).tolist(),distance=d.round(4).tolist()))
    row=next(k for k in read(e.HERE/'heldout.json')['rows'] if (k['i'],k['j'],k['cam'])==(i,j,c))
    assert len(u)==row['n']
    return dict(row=row,p=p[u].round(4).tolist(),q=q[v].round(4).tolist(),lines=candidates)
def main():
    folder=e.W/e.HERE.name/'figures'
    folder.mkdir(exist_ok=True,parents=True);views=[];results=[]
    for i in (24,34):
        for c in CAMS:results.append(data(i,i+10,c,folder))
    for i in [24,34,44]:
        for k,c in enumerate(CAMS):
            name=f'holdout/physical/{i:03}_{c}.u8'
            src=e.G/'rgb'/name;assert sha(src)==e.CACHE[name]
            img=np.fromfile(src,dtype='B').reshape(640,960,3)
            o=folder/f'{i}_{k}.png'
            assert cv2.imwrite(str(o),img[:,:,::-1])
            assert np.array_equal(cv2.imread(str(o))[:,:,::-1],img)
            views.append(dict(file=o.name,source=e.CACHE[name],bytes=o.stat().st_size,sha=sha(o)))
    save(e.HERE/'demo.json',dict(source=sha(__file__),frames=views,measurements=results))
    print(len(views),sum(r['bytes'] for r in views))
if __name__=='__main__':main()
