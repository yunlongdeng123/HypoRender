"""Small local inspection panels. No full sequence or raw tensors."""
from routing import *
def diagnostic_roads():
    todo={(39,2),(4,3),(39,3),(119,3),(134,3),(194,3)}
    lookup={}
    for i,f in op.records(*op.SOURCES['065']):
        if i not in {t[0] for t in todo}:continue
        xyz,cp,beams,t=g.returns(f,False)
        owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            if (i,c.name) not in todo:continue
            v=g.V[i,g.CAM[c.name]]
            a,sta,car,s=masks(v)
            o=g.support(v,'instance')
            dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
            u,x,y,z,_=pre_mask(i,f,c,xyz,cp,t,vel)
            dyn=owner[u]!=0
            positive=(dep>.5)&(dep<80)&(s==0)
            bg=(s==0)&(g.support(v,'valid')>0)
            k5=np.ones((5,5),'B')
            inner=cv2.erode(bg.astype('B'),np.ones((11,11),'B'),borderValue=0,borderType=0)>0
            start=inner&np.isin(o,actors)&(cv2.dilate(positive.astype('B'),k5)>0)
            vehicle=np.zeros_like(a,'B'); vehicle[y[dyn],x[dyn]]=1
            mask=start&(cv2.dilate(vehicle,k5)==0)
            assert not mask[y[dyn],x[dyn]].any() and not (mask&(car|(a!=255))).any()
            lookup[i,c.name]=mask
    assert set(lookup)==todo
    return lookup
def gallery():
    roads=diagnostic_roads()
    folder=Y/'road_figures'
    folder.mkdir(exist_ok=True)
    entries=[]
    for raw,key in [(39,2),(4,3),(39,3),(119,3),(134,3),(194,3)]:
        c=g.CAM[key];v=g.V[raw,c]; name=f'{raw:03d}_{c}.png'
        view='right' if key==3 else 'left'
        real=png(v['image']); overlay=real.astype(float)
        r=checks(v);_,_,car,_=masks(v)
        a=g.support(v,'instance')
        for mask,color in [(r['missing'],[255,122,55]),(roads[raw,key],[240,49,133]),(car,[4,230,192])]:
            overlay[mask]=.44*real[mask]+.56*np.array(color)
        overlay=np.uint8(overlay)
        if key==3:
            cv2.drawContours(overlay,cv2.findContours((a==4).astype('B'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(253,233,45),1)
        old=png(PAIRED.parent/'archive5'/name)
        fov=png(D.parent/'job/holdout/pred'/name)
        other=png(Y/'omni5'/f'{raw:03d}_{view}.png')
        error=np.clip(abs(old.astype(float)-real).mean(2)*4,0,255).astype('B')
        err=cv2.applyColorMap(error,cv2.COLORMAP_INFERNO)[:,:,::-1]
        panel=np.vstack([np.hstack([real,overlay,err]),np.hstack([old,fov,other])])
        path=folder/f'{raw:03d}_{view}.png'
        Image.fromarray(panel).save(path)
        entries.append(dict(raw=raw,view=view,road_count=int(roads[raw,key].sum()),file=path.name,sha256=sha(path),bytes=path.stat().st_size))
    assert sum(e['road_count'] for e in entries if e['view']=='right')==read(HERE/'records/road.json')['groups']['right_five']['selected']
    save(HERE/'records/sheets.json',entries)
if __name__=='__main__':gallery()
