"""Additional one-sided silhouette bounds, generated without a trained model."""
import os
cpus=os.sched_getaffinity(0)
from witness import *
os.sched_setaffinity(0,cpus)
OUT=X/'contour'
old=read(ROOT/'manifest.json')
assert sha(H/'witness.py')==old['source']

def allowance(kind):
    # Uncertain contours can mix foreground and background. Repeated visual support
    # permits less foreground. Geometric evidence uses a depth-truncated ray instead.
    return np.where(kind==4,.5,np.where(kind==3,.2,0.)).astype('f')

def chunk(job):
    l,r,k,nat=job; entries={}
    for i in range(l,r):
        space()
        f=current(i,k,nat);name=filename(i,k,nat)
        a=load(ROOT/name,old['files'][name]['sha'])
        assert np.array_equal(a['ids'],f['ids'])
        valid=(a['ids']==255)&f['trust']&(a['typ']==0)
        if valid.any():
            # Fallback only for a confident background patch without depth evidence.
            # Do not overwrite a rejected direct return or two contradictory donor depths.
            valid&=~np.isfinite(reproject(i,k,nat,i,f))
            if 0<i<198:
                near=[cv2.erode(reproject(i,k,nat,j,f),np.ones((3,3),'B')) for j in (i-1,i+1)]
                valid&=np.maximum(*near)>=100
        a['typ'][valid]=4
        a['weight'][valid]=.06*f['contour'][valid]
        assert ((a['typ']>0)==(a['weight']>0)).all() and not ((a['typ']>0)&(a['ids']!=255)).any()
        a['allow']=allowance(a['typ'])
        np.savez_compressed(OUT/name,**a)
        entries[name]=dict(sha=sha(OUT/name),added=int(valid.sum()))
    return entries

if __name__=='__main__':
    space()
    OUT.mkdir(exist_ok=True)
    files={};start=time.time()
    jobs=[(i,min(i+25,199),k,n) for i in range(0,199,25) for k,n in [(0,False),(1,False),(2,False),(0,True)]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(chunk,jobs):
            files.update(r)
            if len(files)%100==0:print(len(files),round(time.time()-start,1),flush=True)
    assert len(files)==796
    blob(OUT/'manifest.json',dict(files=files,witness=sha(ROOT/'manifest.json'),source=sha(H/'contour.py')))
    print('PASS',len(files),round(time.time()-start,1))
