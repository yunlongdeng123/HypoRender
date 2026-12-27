"""Visual evidence on the registered 832 x 480 canvas. Top row front, lower side."""
from registration import *
from PIL import Image
def cost(a,b):
    t=a[len(a)//2].astype('d');t-=t.mean()
    p=b.astype('d');p-=p.mean(1,keepdims=True)
    return ((p@t)/(np.linalg.norm(p,axis=1)*np.linalg.norm(t)+1e-9)).reshape(17,17)
def map_tile(u,v,ref):
    q=cost(u,v)
    assert abs(q.max()-ref['peak'])<1e-7
    j,i=np.unravel_index(q.argmax(),q.shape)
    mask=(abs(a.X-a.X[j,i])>2)|(abs(a.Y-a.Y[j,i])>2)
    jj,ii=np.unravel_index(np.where(mask,q,-np.inf).argmax(),q.shape)
    assert abs(q.max()-q[jj,ii]-ref['margin'])<1e-7
    levels=np.array([[16,20,38],[34,64,104],[23,127,148],[66,190,178],[255,218,128]],float)
    rel=np.clip(1-(q.max()-q)/.07,0,1)
    x=np.stack([np.interp(rel,np.linspace(0,1,5),c) for c in levels.T],-1).astype('B')
    x=cv2.resize(x,(170,170),interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(x,(85,85),(97,166,255),cv2.MARKER_CROSS,9,1)
    cv2.circle(x,(ii*10+5,jj*10+5),4,(255,100,114),2)
    cv2.rectangle(x,(i*10,j*10),(i*10+9,j*10+9),(255,255,255),2)
    return x
def crop(im,pts,valid,w,h):
    center=(pts.min(0)+pts.max(0))*.5
    x,y=np.clip(np.floor(center-[w/2,h/2]).astype(int),[0,0],[832-w,480-h])
    pix=im[y:y+h,x:x+w,::-1].copy()
    p=np.zeros((h*2,w*2,4),np.uint8)
    for (u,v),ok in zip(pts,valid):
        cv2.circle(p,(int(2*(u-x)+1),int(2*(v-y)+1)),1,(92,248,228,224) if ok else (255,140,80,184),-1)
    return pix,p
def plot(row):
    i,k=row['raw'],row['side'];n=row['name']
    out=O/'figures';out.mkdir(exist_ok=True)
    front,side=[views(i,m.CAM[j],True) for j in (1,k)]
    with np.load(O/'ref'/f'{n}_1.npz') as q,np.load(O/'ref'/f'{n}_{k}.npz') as y:
        valid=q['valid'];x=q['canvas'];y=y['canvas']
    keys=['real','D15','H15','Omni'];w=158;h=max(94,int(max(np.ptp(x[:,1]),np.ptp(y[:,1]))+42))
    lines=[];overlay=[];files={}
    def write(ext,img):
        path=out/(n+'_'+ext+'.png')
        Image.fromarray(img).save(path)
        assert np.array_equal(np.asarray(Image.open(path)),img)
        files[ext]=dict(file=path.name,sha=sha(path),bytes=path.stat().st_size)
    for images,pts in [(front,x),(side,y)]:
        pairs=[crop(images[l],pts,valid,w,h) for l in keys]
        lines.append(np.concatenate([r[0] for r in pairs],axis=1))
        overlay.append(np.concatenate([r[1] for r in pairs],axis=1))
    write('views',np.vstack(lines));write('dots',np.vstack(overlay))
    if row.get('metrics'):
        both=[[],[]]
        for l in keys:
            u,v=[a.patches(a.gray(im),t[valid]) for im,t in [(front[l],x),(side[l],y)]]
            for j,(x1,x2,s) in enumerate([(u,v,'f'),(v,u,'r')]):
                both[j].append(map_tile(x1,x2,row['metrics'][l][s]))
        write('cost',np.vstack([np.hstack(hs) for hs in both]))
    return files
def road():
    fig=O/'figures';files={}
    from road.audit import collect,pairs
    rows=pairs(collect()['native'])
    for i in (69,79,84,94):
        f=[]
        for c,side in [('CAM_FRONT','front'),('CAM_FRONT_RIGHT','right')]:
            im=np.fromfile(G/f'rgb/holdout/physical/{i:03}_{c}.u8',dtype='B').reshape(640,960,3)
            q=[r for r in rows if r['raw']==i]
            pts=np.array([r[side]['xy'] for r in q])
            x,y=np.clip(np.floor((pts.max(0)+pts.min(0))/2-[134,100]).astype(int),[0,0],[960-268,640-200])
            img=cv2.resize(im[y:y+200,x:x+268],(804,600),interpolation=cv2.INTER_NEAREST)
            for state,col,size in [('retained',(64,205,201),2),('both_failed',(242,177,77),3),('gained',(102,255,119),6),('lost',(255,75,100),6)]:
                for r in q:
                    if r['state']!=state:continue
                    u,v=r[side]['xy'];assert 0<=u-x<268 and 0<=v-y<200
                    pt=(3*(u-x)+1,3*(v-y)+1)
                    if size==6:cv2.circle(img,pt,8,(15,21,28),-1)
                    cv2.circle(img,pt,size,col,-1)
            f.append(img)
        file=fig/f'road_{i:03}.png';Image.fromarray(np.hstack(f)).save(file)
        files[str(i)]=dict(file=file.name,sha=sha(file),bytes=file.stat().st_size)
    return files
def run():
    rows=read(B/'records/registration.json')['rows']
    figs={r['name']:plot(r) for r in rows}
    figs['road']=road()
    save(B/'records/figures.json',figs)
    print('checked',len(figs),sum(r['bytes'] for a in figs.values() for r in a.values()))
if __name__=='__main__':run()
