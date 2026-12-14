"""A second, ground-constrained candidate. Never change target geometry or visible vehicles."""
import cv2
import numpy as np
from road_patch import _intersections, recover, _smooth
from scene import NAMES

def old_lane(source, target, K, T, delta, q, road, deleted):
    H,W=target['owner'].shape
    weight=np.zeros((H,W),'f')
    support=np.zeros_like(weight,dtype=bool)
    rgb=target['rgb'].copy()
    if deleted is None or not ((NAMES['a9'] in q['removed']) or NAMES['a9'] in q['motions']):
        return rgb,weight,support
    mask=source['owner']==NAMES['a9']
    if not mask.any():return rgb,weight,support
    lower=int(np.where(mask)[0].max())
    # Geometric ground support only. Reproject a cleaned road onto the current rig.
    region=(target['owner']==0)&(np.indices((H,W))[0]>=H//2)
    y,x=np.where(region)
    if not len(x):return rgb,weight,support
    cam=delta@T
    xy,dep,_,_,ok=_intersections(K,cam,road,x,y)
    rays=np.column_stack([x,y,np.ones(len(x))])@np.linalg.inv(K).T
    origin=np.linalg.inv(T)@cam
    old=rays*dep[:,None]@origin[:3,:3].T+origin[:3,3]
    uv=old@K.T
    u,v=(uv[:,:2]/np.maximum(.1,uv[:,2:])).astype('f').T
    ix=np.rint(u).clip(0,W-1).astype(int)
    iy=np.rint(v).clip(0,H-1).astype(int)
    dist=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)[iy,ix]
    # Include the dark contact underneath the old bumper, but not the lane to its left.
    ok &= (u>1)&(v>lower-28)&(v<lower+12)&(u<W-2)&(old[:,2]>0)&(dist<28)
    ok &= cv2.dilate((deleted['owner']!=0).astype('uint8'),np.ones((3,3),'uint8'))[iy,ix]==0
    if not ok.any():return rgb,weight,support
    x,y,xy,dist,u,v=[r[ok] for r in (x,y,xy,dist,u,v)]
    def sample(arr):
        return cv2.remap(arr,u[:,None],v[:,None],cv2.INTER_LINEAR)[:,0].astype('f')
    clean=sample(cv2.GaussianBlur(deleted['rgb'],(5,5),.85))
    # Estimate illumination and colour from a boundary band of unoccluded asphalt.
    old_color=sample(source['rgb'])
    bg=target['rgb'][y,x].astype('f')
    luma=bg.mean(1)
    clean_y=clean.mean(1)
    rim=(dist>8)&(abs(old_color-clean).mean(1)<24)&(np.ptp(old_color,axis=1)<35)
    if rim.sum()>24:
        clean+=np.clip(np.median(old_color[rim]-clean[rim],axis=0),-16,16)
    ok=(luma<140)&(clean_y>54)&(clean_y<145)
    # Darkening that appears only after the edit is from the target, not the vacated body.
    neutral=sample(deleted['native_rgb'])
    cast=np.minimum(0,(bg-neutral).mean(1))
    if np.allclose(delta,np.eye(4)):
        clean+=cast[:,None]
    # Use a soft contact under the current car, scaled in map metres.
    if 'a9' in q['roster']:
        actor=q['roster']['a9']
        P=np.array(actor['pose'])
        local=(xy-P[:2,3])@P[:2,:2]
        side=_smooth((actor['dims'][1]/2+.64-abs(local[:,1]-.08))/.86)
        along=_smooth((actor['dims'][0]/2+.78-abs(local[:,0]))/1.08)
        clean*=1.-.44*(side*along)[:,None]
    diff=clean_y-luma
    shoulder=_smooth((28.-dist)/6.)*_smooth((diff-6.)/15.)
    valid=ok & ((dist<=3.)|(shoulder>.01))
    strength=np.maximum(_smooth((6.-dist)/3.),shoulder)*_smooth((v-lower+28.)/7.)
    weight[y,x]=valid*strength
    support[y,x]=valid
    rgb[y,x]=np.rint(clean.clip(0,255)).astype('uint8')
    return rgb,weight,support

def patch(result,source,target,K,T,q,road,deleted):
    active=q['roster'].get('a3')
    a3=NAMES['a3']
    out=result['rgb'].copy()
    prior=result['prior_mask']
    fresh=result['exposed_mask']
    extended=np.zeros_like(fresh)
    if deleted is not None and (NAMES['a9'] in q['motions'] or NAMES['a9'] in q['removed']):
        rgb,w,domain=old_lane(source,target,K,T,q['delta'],q,road,deleted)
        assert not (domain&(target['owner']!=0)).any()
        w[prior]=0.
        out=np.uint8(np.rint(out+(rgb.astype('f')-out)*w[...,None]))
        result['confidence']=np.maximum(w,result['confidence'])
        result['qwen_mask']|=w>0
        extended|=domain
    if a3 in q['removed'] or a3 in q['motions']:
        region=(source['owner']==a3)&(target['owner']==0)
        if not np.array_equal(q['delta'],np.eye(4)):
            # With a moved camera use the measured source projection, never a fixed image ROI.
            from appearance import _warp_depth, _sample
            u,v,d=_warp_depth(K,T,q['delta'],q['motions'],target['depth'],target['owner'])
            region=(_sample(source['owner'],u,v)==a3)&(target['owner']==0)&(d>0)
        rgb,w,domain=recover(target,K,q['delta']@T,road,region,None if active is None else active['pose'])
        assert not (domain&(target['owner']!=0)).any()
        w[prior|result['qwen_mask']]=0.
        before=result['road_mask']
        out[before]=target['rgb'][before]
        result['confidence'][before]=0.
        out=np.uint8(np.rint(out+(rgb.astype('f')-out)*w[...,None]))
        result['confidence']=np.maximum(w,result['confidence'])
        result['road_mask']=w>0
        extended|=domain
        for name,img in [('before',target['rgb']),('after',out)]:
            result['stats']['dark_'+name]=int((region & (cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)<40)).sum())
    # Ease in with physical displacement instead of turning on the entire
    # appearance residual at the first nonzero velocity sample.
    for name in ('a9','a20','a3'):
        tag=NAMES[name]
        if tag not in q['motions']:continue
        P=np.asarray(q['roster'][name]['pose'])
        old=np.linalg.solve(q['motions'][tag],P)
        motion=np.linalg.norm(P[:3,3]-old[:3,3])+2*np.linalg.norm(P[:3,0]-old[:3,0])
        gain=float(_smooth(motion/.55))
        if gain>=1:continue
        sel=target['owner']==tag
        if name=='a9':sel|=result['qwen_mask']&(target['owner']==0)
        if name=='a3':sel|=result['road_mask']
        for canvas in (result['control'],out):
            canvas[sel]=np.rint(target['rgb'][sel]*(1-gain)+canvas[sel]*gain).astype('uint8')
        result['confidence'][sel]*=gain
    repair=result['road_mask']|result['qwen_mask']
    changed=(out!=target['rgb']).any(axis=2)
    outside=changed&~(fresh|extended|result['body_mask'])
    assert not outside.any() and not (repair&prior).any()
    result.update(rgb=out,repair_mask=repair,changed_mask=changed,unresolved_mask=fresh&~repair)
    st=result['stats']
    for k in ('qwen','road','changed','unresolved','repair'):st[k+'_pixels']=int(result[k+'_mask'].sum())
    st.update(repair_in_exposure=int((repair&fresh).sum()),shoulder_pixels=int((repair&~fresh).sum()),
              extended_domain=int((extended&~fresh).sum()),outside_support_changes=int(outside.sum()))
    return result
