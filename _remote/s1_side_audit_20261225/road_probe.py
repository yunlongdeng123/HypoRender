"""Build and seal standalone loss masks. Held frames are diagnostic only, not saved for fitting."""
from routing import *
folder=Y/'train_road_masks'
def main():
    folder.mkdir(exist_ok=True)
    logs=[];files={}
    for i,f in op.records(*op.SOURCES['065']):
        xyz,cp,beams,t=g.returns(f,i==0)
        owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            if c.name not in (2,3):continue
            key=c.name;view='right' if key==3 else 'left'
            name=g.CAM[key]
            v=g.V[i,name]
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
            rawp=dict(raw=i,view=view,selected=int(mask.sum()),before=int(start.sum()),veto_hits=int(start[y[dyn],x[dyn]].sum()),
                      unknown_vehicle_hits_after=int(mask[y[dyn],x[dyn]].sum()),a3=int((mask&(o==4)).sum()),
                      background_top=int(np.count_nonzero(mask[y,x]&(owner[u]==0))))
            if i%5!=4:
                path=folder/f'{i:03d}_{name}.npy'
                bits=np.packbits(mask)
                if not path.exists():np.save(path,bits)
                assert np.array_equal(mask,np.unpackbits(np.load(path)).reshape(mask.shape))
                files[path.name]=sha(path)
            else:
                fn=f'{i:03d}_{name}.png'
                paths=[PAIRED.parent/'archive5'/fn,D.parent/'job/holdout/pred'/fn]
                if str(i) in F['by_raw']:paths.append(Y/'omni5'/f'{i:03d}_{view}.png')
                gt=canvas(png(v['image'])).astype('d')
                zone=cv2.resize(mask.astype('B'),(832,555),interpolation=cv2.INTER_NEAREST_EXACT)[38:518]
                rawp.update(area=float(zone.mean()),mse=[float((((canvas(png(p))-gt)**2).mean(2)*zone).mean()) for p in paths])
            logs.append(rawp)
        if i%50==0:print(i,flush=True)
    assert len(files)==320 and len(logs)==398
    groups={}
    for side in ('left','right'):
        for split in ('train','train_late','held','held_late','five','five_late'):
            a=[r for r in logs if side==r['view'] and ('mse' not in r)==split.startswith('train')]
            if split.startswith('five'):a=[r for r in a if len(r['mse'])==3]
            if split.endswith('late'):a=[r for r in a if r['raw']>=100]
            d={k:sum(r[k] for r in a) for k in ('selected','before','veto_hits','unknown_vehicle_hits_after','a3','background_top')}
            d.update(n=len(a),fraction=d['selected']/(480*320*len(a)),nonempty=sum(r['selected']>0 for r in a))
            if 'mse' in a[0]:
                L=3 if split.startswith('five') else 2
                d.update(canvas_area=float(np.mean([r['area'] for r in a])),mse=np.mean([r['mse'][:L] for r in a],0).tolist())
            groups[side+'_'+split]=d
    save(HERE/'records/road.json',dict(source=sha(Path(__file__)),model=sha(HERE/'road_rgb.py'),masks=files,folder=str(folder),groups=groups,
        selection='Known projected vehicle box, valid road semantic ID 0 throughout 11x11, static LiDAR within 5x5 and no visible tracked or ambiguous vehicle TOP beam in 5x5. Both sides only. Held masks used for analysis only. MSE is a contribution to the full canvas, not a forecast. Columns legacy,FOV,OmniRe if available.'))
    print(groups)
if __name__=='__main__':main()
