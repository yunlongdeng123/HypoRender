"""Causal road appearance probe. No target RGB from the camera log, no future data."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import cv2
from PIL import Image

HERE=Path(__file__).resolve().parent
W=HERE.parents[1]
S=W/'S1_front3_vehicle_box_only_20261210'
M=W/'scene065_edit_20261213/metric'
sys.path.insert(0,str(M))
from road_patch import _intersections, _sample, _smooth, _gray

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_bytes())

def basis(x, y):
    a,b=(x-2295.)/20.,(y-1363.)/8.
    return np.stack((a,b,a*b,a*a,b*b,np.ones_like(a)),axis=-1)


class Ground:
    """Joint two-camera, source-world ground and color observations. Fuses raw<i."""
    def __init__(self):
        cv2.setNumThreads(1)
        self.origin=np.array([2260.,1351.])
        self.step=.07
        self.shape=(300,1030)
        self.samples=[]
        self.counts=np.zeros(self.shape,'f')
        self.colors=np.zeros(self.shape+(3,),'f')
        self.second=np.zeros_like(self.colors)
        cfg=load(S/'config_C.json')
        self.views={(v['raw'],v['camera']):v for v in load(Path(cfg['front3_views']))}
        physical=json.loads(gzip.decompress((W/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz').read_bytes()))
        self.rows=physical['frames']
        self.lines=[]
        for feature in physical['features']:
            if 'road_line' in feature:
                pts=feature['road_line']['polyline']
                self.lines.append(np.array([[pt['x'],pt['y']] for pt in pts]))
        self.end=-1

    def add(self,raw):
        assert self.end+1==raw
        self.end=raw
        points=[]
        colors=[]
        for camera in ('CAM_FRONT','CAM_FRONT_RIGHT'):
            v=self.views[raw,camera]
            road=(np.load(v['semantic'],allow_pickle=False)==0)&(cv2.imread(v['valid'],0)>0)
            core=cv2.erode(road.astype('uint8'),np.ones((5,5),'uint8'))
            with np.load(v['depth'],allow_pickle=False) as src:
                z=src['depth']
            y,x=np.where((z>2)&(z<43)&(core!=0))
            T=np.array(v['T_source_world_from_camera'])
            rays=np.column_stack([x+.5,y+.5,np.ones(len(x))])@np.linalg.inv(v['K']).T
            p=(rays*z[y,x,None])@T[:3,:3].T+T[:3,3]
            uv=(p[:,:2]-self.origin)/self.step
            ok=(np.all((uv>=1)&(uv<np.array(self.shape[::-1])-2),axis=1)&
                (abs(p[:,2]-(-20.6-.008*(p[:,0]-2295)+.015*(p[:,1]-1363)))<.30))
            if ok.any():
                points.append(p[ok])
                colors.append(cv2.imread(v['image'])[y[ok],x[ok],::-1])
        if not points:
            return
        p=np.concatenate(points)
        c=np.concatenate(colors).astype('f')
        self.samples.append(p[::7])
        u,v=np.rint((p[:,:2]-self.origin)/self.step).astype('i').T
        index=v*self.shape[1]+u
        def vote(w=None):
            a=np.bincount(index,weights=w,minlength=self.counts.size)
            return cv2.GaussianBlur(a.reshape(self.shape).astype('f'),(5,5),1.15)
        mass=vote()
        c=np.stack([vote(col) for col in c.T],axis=-1)/np.maximum(mass[...,None],1e-8)
        self.counts+=(mass>0)
        self.colors+=c
        self.second+=c*c

    def atlas(self,raw):
        if raw<=self.end:
            self.__init__()
        while self.end<raw-1:
            self.add(self.end+1)
        assert self.end==raw-1
        if not self.samples:
            return None
        p=np.concatenate(self.samples)
        A=basis(p[:,0],p[:,1])
        keep=np.ones(len(p),bool)
        for band in (.15,.10,.07):
            if keep.sum()<500:
                return None
            co=np.linalg.lstsq(A[keep],p[keep,2],rcond=None)[0]
            residual=p[:,2]-A@co
            keep=abs(residual)<band
        offset=np.asarray(self.rows[raw]['map_offset'])
        y,x=np.indices(self.shape)
        height=basis(self.origin[0]+x*self.step,self.origin[1]+y*self.step)@co+offset[2]
        n=np.maximum(1,self.counts[...,None])
        rgb=self.colors/n
        spread=np.sqrt(np.maximum(0,self.second/n-rgb**2).mean(axis=2))
        gray=_gray(rgb)
        good=((self.counts>=2)&(spread<=12)&(gray>76)&(gray<137)&(np.ptp(rgb,axis=2)<33))
        if good.sum()<500:
            return None
        # Interpolate gaps by confidence-normalized world-space filtering.
        w=good*np.minimum(1.,self.counts/5.)/(1.+(spread/9.)**2)
        z=np.dstack((rgb*w[...,None],w)).astype('f')
        grid=np.empty_like(rgb)
        grid[:]=np.median(rgb[good],axis=0)
        for stride,radius in ((5,1.15),(2,.37),(1,.082)):
            v=z if stride==1 else cv2.resize(z,None,fx=1./stride,fy=1./stride,interpolation=cv2.INTER_AREA)
            v=cv2.GaussianBlur(v,(0,0),radius/(self.step*stride))
            if stride!=1:
                v=cv2.resize(v,self.shape[::-1])
            mass=v[:,:,3]
            avg=v[:,:,:3]/np.maximum(1e-6,mass[...,None])
            grid+=(avg-grid)*_smooth(mass/.075)[...,None]
        distance=cv2.distanceTransform((~good).astype('uint8'),cv2.DIST_L2,5)*self.step
        paint=np.zeros(self.shape,'uint8')
        for pts in self.lines:
            uv=np.rint((pts-self.origin-offset[:2])/self.step).astype('i')
            cv2.polylines(paint,[uv],False,1,1)
        paint_dist=cv2.distanceTransform(1-paint,cv2.DIST_L2,5)*self.step
        return dict(origin=self.origin+offset[:2],step=self.step,height=height.astype('f'),paint_dist=paint_dist,
                    color=grid,gap=distance,
                    audit=dict(history=[0,self.end],raw=raw,lidar_fit_points=int(keep.sum()),
                               residual_p90_cm=round(float(100*np.percentile(abs(residual[keep]),90)),2),
                               color_cells=int(good.sum())))


def repair(a,meta,atlas,active):
    rgb=a['rgb']
    prior=a['a17_prior']
    safe=(a['owner']==0)&(a['dynamic']<=.01)
    safe=cv2.erode(safe.astype('uint8'),np.ones((3,3),'uint8'))>0
    patch=rgb.copy()
    weight=np.zeros_like(prior,'f')
    core=prior&safe
    stats=dict(prior_px=int(prior.sum()),static_core_px=int(core.sum()),protected_px=int((~safe).sum()),
               core_processed_px=0,changed_px=0,changed_protected_px=0)
    if not core.any() or atlas is None:
        return patch,weight,stats
    K=np.asarray(meta['K'])
    T=np.asarray(meta['T_map_camera'])
    dist=cv2.distanceTransform((~prior).astype('uint8'),cv2.DIST_L2,5)
    y,x=np.where((dist<=62)&safe)
    xy,d,u,v,ok=_intersections(K,T,atlas,x,y)
    gap=_sample(atlas['gap'],u,v)
    color=_sample(atlas['color'],u,v)
    ref=rgb[y,x].astype('f')
    c,s=np.cos(active[2]),np.sin(active[2])
    local=(xy-active[:2])@np.array([[c,-s],[s,c]])
    # Preserve the active car's contact patch and its cast shadow.
    contact=_smooth((2.95-abs(local[:,0]))/.75)*_smooth((1.6-abs(local[:,1]))/.65)
    radius=np.clip(1.13*K[0,0]/np.maximum(d,1),6,62)
    support=_smooth((radius-dist[y,x])/np.maximum(4.,radius*.47))
    support*=ok*_smooth((3.4-gap)/1.1)*(1-contact)
    # Keep the mapped paint where it is visible. No synthesis of dash intervals.
    ref_gray=_gray(ref)
    lane=_sample(atlas['paint_dist'],u,v)
    paint_seed=(lane<.19)&(ref_gray>123)&(np.ptp(ref,axis=1)<37)&(~prior[y,x])
    paint=np.zeros_like(prior,'uint8')
    paint[y,x]=paint_seed
    paint_dist=cv2.distanceTransform(1-paint,cv2.DIST_L2,5)
    paint_keep=_smooth((paint_dist[y,x]-2.)/3.)
    transition=cv2.distanceTransform(safe.astype('uint8'),cv2.DIST_L2,5)
    edge=_smooth((transition[y,x]-.1)/5.)
    support*=paint_keep*edge
    rim=(ok&(gap<1.)&(dist[y,x]>.60*radius)&(abs(ref_gray-_gray(color))<17))
    if rim.sum()>60:
        color+=np.clip(np.median(ref[rim]-color[rim],axis=0),-9,9)
    # Preserve texture and ambient shadows outside the old footprint.
    local_error=np.abs(ref-color).max(axis=1)
    outside=_smooth((dist[y,x]-3.)/11.)
    support*=1.-outside*(1.-_smooth((local_error-6.)/22.))
    weight[y,x]=support
    patch[y,x]=np.clip(np.rint(ref+(color-ref)*support[:,None]),0,255).astype('uint8')
    changed=(rgb!=patch).any(axis=2)
    diff=(prior[y,x])&(support>.7)
    stats.update(changed_px=int(changed.sum()),changed_protected_px=int((changed&~safe).sum()),
                 changed_visible_paint_px=int((changed&(paint!=0)).sum()),
                 core_processed_px=int(diff.sum()),direct_support_px=int((diff&(gap<.16)).sum()),
                 max_support_gap_m=round(float(gap[diff].max()),3) if diff.any() else None)
    if diff.any():
        for label,im in [('native',rgb),('clean',patch)]:
            luma=_gray(im[y[diff],x[diff]])
            stats[label]=dict(dark_px=int((luma<75).sum()),luma_std=round(float(luma.std()),2),
                              luma_median=round(float(np.median(luma)),2))
    assert not stats['changed_protected_px'] and not (changed&(weight==0)).any()
    return patch,weight,stats


def main(out):
    root=HERE/out
    root.mkdir(exist_ok=False)
    ground=Ground()
    rows=[]
    for req in load(HERE.parent/'frames.json'):
        i=req['raw']
        raw='raw%03d'%i
        receipt=load(Path(req['out'])/'sensor.json')
        target=root/raw
        target.mkdir()
        atlas=ground.atlas(i) if 'a17' in receipt['edited'] else None
        row=dict(raw=i,atlas=atlas['audit'] if atlas else None,views={})
        for key,v in receipt['views'].items():
            with np.load(HERE/'masks'/raw/(key+'.npz')) as data:
                a=dict(data)
            assert hashlib.sha256(a['rgb'].tobytes()).hexdigest()==v['rgb_sha256']
            rgb,weight,stats=repair(a,v,atlas,np.array(req['actors']['a17']))
            dst=target/(key+'.png')
            Image.fromarray(rgb).save(dst)
            Image.fromarray(np.rint(255*weight).astype('uint8')).save(target/(key+'_weight.png'))
            stats.update(path=str(dst),sha256=sha(dst),native_sha256=v['sha256'])
            row['views'][key]=stats
            print(i,key,stats['changed_px'],stats.get('native'),stats.get('clean'))
        rows.append(row)
    report=dict(branch='causal_ground_color',diffusion=False,source_sha256=sha(Path(__file__)),
                masks_sha256=sha(HERE/'probe_masks.py'),rows=rows)
    (root/'four.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
