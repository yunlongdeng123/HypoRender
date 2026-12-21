"""A single 2D shift per co-visible vehicle patch per direction.

The support is fixed by LiDAR, never by an RGB threshold. Values in pixels
of the 832x480 canvas. Failure to estimate a shift is a recorded outcome.
"""
import cv2
import numpy as np

R=8
Y,X=np.mgrid[-R:R+1,-R:R+1]
GRID=np.stack([X,Y],axis=2).astype('f')

def gray(im):
    return cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f'),(5,5),1.)

def valid(x):
    return ((x>=R+3)&(x<np.array([832,480])-R-3)).all(1)

def patches(img,x):
    return cv2.remap(img,(x[None]+GRID.reshape(-1,1,2)).astype('f'),None,cv2.INTER_LINEAR)

def peak(a,b):
    # Each row of b is one translated view sampled on the exact same beams.
    t=a[len(a)//2].astype('d')
    t-=t.mean()
    p=b.astype('d')
    p-=p.mean(1,keepdims=True)
    cost=((p@t)/(np.linalg.norm(p,axis=1)*np.linalg.norm(t)+1e-9)).reshape(X.shape)
    j,i=np.unravel_index(cost.argmax(),cost.shape)
    alt=cost[(np.abs(X-X[j,i])>2)|(np.abs(Y-Y[j,i])>2)].max()
    score=float(cost[j,i])
    margin=score-float(alt)
    texture=float(min(t.std(),p[j*X.shape[1]+i].std()))
    offset=GRID[j,i].astype('d')
    edge=max(abs(offset))==R
    if not edge:
        for dim,sl in enumerate((cost[j,i-1:i+2],cost[j-1:j+2,i])):
            u,v,w=sl
            offset[dim]+=np.clip(.5*(w-u)/max(2*v-u-w,1e-10),-.5,.5)
    ok=not edge and score>=.55 and margin>=.015 and texture>=5.
    return dict(xy=offset.tolist(),peak=score,margin=margin,texture=texture,edge=bool(edge),ok=bool(ok))

def shifts(images,side,points,sel):
    x,y=points[:,:2],points[:,2:4]
    s=sel&valid(x)&valid(y)
    result=dict(samples=int(s.sum()))
    if s.sum()<30:
        return result
    out=[]
    for a,b in zip(images[1],images[side]):
        front=patches(gray(a),x[s])
        other=patches(gray(b),y[s])
        f,r=peak(front,other),peak(other,front)
        out.append(dict(forward=f,reverse=r,ok=f['ok'] and r['ok'],
                        px=float(.5*(np.linalg.norm(f['xy'])+np.linalg.norm(r['xy'])))))
    result['estimates']=out
    return result

