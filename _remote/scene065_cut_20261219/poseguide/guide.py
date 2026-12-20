"""Prepare a17 real appearance guides, transported into target camera coordinates.
Inputs are archived 35K current-owner depth and RGB, raw010 RGB and camera poses.
All RGB guides stay on the experiment host.
"""
import argparse,gzip,hashlib,io,json,sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter

D=Path(__file__).resolve().parent
J=D.parent
sys.path[:0]=[str(J),str(J/'fullq')]
import world,bound
from lamp_geometry import red
q=bound.q
read=q.read
sha=q.sha
W,H=q.DIMS
ACT='a17'
TAG=18
SAMPLES=(45,60,75,95)
SOURCE=10
def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()

def height():
    data=J.parent/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
    if not data.exists(): data=J.parent/'hugsim_alignment_20261206/restore_assets/data/physics/map_tracks.json.gz'
    src=data.read_bytes()
    assert hashlib.sha256(src).hexdigest()==world.TRACK
    track=read(q.M/'candidates.json')['aliases'][ACT]
    assert read(q.W/'hugsim_alignment_20261206/data/actor_mapping.json')['track_to_owner'][track]==TAG
    return [next(b['xyz'][2] for b in f['boxes'] if b['track_id']==track)+f['map_offset'][2]
            for f in json.loads(gzip.decompress(src))['frames']]

def peaks(im):
    return sorted(red(im),key=lambda r:r['xy'][0])

def centers(im):
    return np.asarray([p['xy'] for p in peaks(im)]).reshape(-1,2)

def lamp_check(before,after):
    """Compare all large chromatic components. Avoid half-width and crop assumptions."""
    anchor,test=peaks(before),peaks(after)
    a,b=centers(before),centers(after)
    report=dict(input_red=anchor,generated_red=test,input_xy=a.tolist(),generated_xy=b.tolist())
    if len(a)!=len(b) or len(a)>2:
        return dict(**report,criterion='same visible count (0, 1 or 2)',ok=False)
    if len(a)==0:
        return dict(**report,criterion='no red connected region >= 100 px on either image',ok=True)
    if len(a)==1:
        shift=float(np.linalg.norm(a[0]-b[0]))
        return dict(**report,criterion='single visible lamp within 12 crop pixels',single_shift_px=round(shift,3),ok=shift<12)
    gap=a[1,0]-a[0,0]
    if gap<.12*W:
        return dict(**report,criterion='separate pair required',ok=False)
    delta=b-a
    middle=delta.mean(axis=0)
    offset=float(np.linalg.norm(middle)/gap)
    individual=float(np.max(np.linalg.norm(delta,axis=1))/gap)
    return dict(**report,center_shift=middle.round(3).tolist(),shift_relative_to_gap=round(offset,5),
                max_shift_relative_to_gap=round(individual,5),criterion='center < 8% and both lamps < 12% of input lamp gap',
                ok=offset<.08 and individual<.12)

class Camera:
    def __init__(self,sensor,maskfile,z):
        self.s=read(sensor)
        self.i=i=self.s['raw']
        assert self.s['ok'] and self.s['checkpoint']==q.MODEL and not self.s['diffusion']
        assert i>=SOURCE and 'a17' in self.s['actors']
        v=self.s['views']['front']
        self.v=v
        self.K=np.asarray(v['K'])
        self.T=np.asarray(v['T_map_camera'])
        x,y,yaw=self.s['actors']['a17']
        self.A=np.eye(4)
        self.A[:2,:2]=world.rot(yaw)
        self.A[:3,3]=[x,y,z[i]]
        self.object_from_camera=np.linalg.inv(self.A)@self.T
        p=self.object_from_camera[:3,3]
        self.azim=float(np.degrees(np.arctan2(p[1],-p[0])))
        with np.load(maskfile,allow_pickle=False) as d:
            for key in ['owner','depth','rgb']:
                assert digest(d[key])==v[('native_rgb' if key=='rgb' and 'native_rgb_sha256' in v else key)+'_sha256']
            self.mask=d['owner']==TAG
            self.depth=d['depth']
        assert int(self.mask.sum())==v['owner_px']['a17']
        self.sensor_hash=sha(sensor)
        self.mask_hash=sha(maskfile)
    def target(self):
        source=Path(self.v['path'])
        rgb=q.load_image(source)
        assert self.v['sha256']==sha(source) and digest(rgb)==self.v['rgb_sha256']
        img,crop=bound.canvas(rgb,self.mask)
        self.bind(img,crop,self.mask)
    def bind(self,img,crop,mask):
        self.img=img
        self.crop=crop
        l,t,r,b=crop
        self.ratio=W/(r-l)
        assert self.ratio==H/(b-t)
        m=cv2.resize(mask[t:b,l:r].astype('uint8'),(W,H),interpolation=cv2.INTER_NEAREST_EXACT)
        n,labels,stats,_=cv2.connectedComponentsWithStats(m)
        self.support=labels==1+np.argmax(stats[1:,4])
        self.light=centers(self.img)
    def crop_uv(self,xy):
        return (xy+.5-self.crop[:2])*self.ratio-.5
    def uncrop_uv(self,xy):
        return (xy+.5)/self.ratio+self.crop[:2]-.5
    def rays(self,xy):
        return np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(self.K).T

def load_reference(z):
    ref=Camera(J/'sensor/clean_probe/raw010/native/sensor.json',J/'sensor/masks/raw010/front.npz',z)
    assert ref.s['edited']==[] and ref.i==SOURCE
    img,binding=q.reference(TAG)
    cfg=read(q.S/'config_C.json')
    source=next(v for v in read(Path(cfg['front3_views'])) if v['raw']==SOURCE and v['camera']=='CAM_FRONT')
    mask=(np.asarray(Image.open(source['instance']))==TAG)&ref.mask
    assert digest(mask)==binding['mask_sha256']
    ref.bind(img,binding['crop'],mask)
    ref.binding=binding
    assert np.array_equal(img,q.load_image(J/'fullq/fixed/a17_fixed.png'))
    return ref

def plane_and_map(t,ref):
    # A single z buffer includes partially transparent owners and background at boundaries.
    # Estimate the smooth longitudinal depth of visible body by horizontal strips.
    row,col=np.where(t.mask)
    z=t.depth[row,col]
    R=t.object_from_camera
    rays=t.rays(np.c_[col,row])@R[:3,:3].T
    xx=z*rays[:,0]+R[0,3]
    def profile(k):
        sel=(row==k)
        ctr=np.mean(t.uncrop_uv(t.light)[:,0]) if len(t.light)==2 else np.median(col[sel])
        sel &= (abs(col-ctr)<.25*(np.ptp(col[sel])+1))
        return np.median(xx[sel]) if sel.any() else np.nan
    rows=np.unique(row)
    lateral=np.clip(np.array([profile(k) for k in rows]),-2.5,.75)
    valid=np.isfinite(lateral)
    profile=gaussian_filter1d(median_filter(np.interp(rows,rows[valid],lateral[valid]),size=3),sigma=max(1.,np.ptp(rows)/43))
    def mapping(uv):
        xy=t.uncrop_uv(uv)
        ray=t.rays(xy)@R[:3,:3].T
        depth=(np.interp(xy[:,1],rows,profile)-R[0,3])/ray[:,0]
        side=np.sign(R[1,3])
        if abs(t.azim)>5.:
            # Side wall rays intersect later than the extrapolated rear plane.
            near=side*(R[1,3]+depth*ray[:,1])
            offset=np.maximum(near-.90,0)/np.maximum(-ray[:,1]*side,.025)
            depth+=np.clip(offset,0,np.maximum(0,(1.80-R[0,3])/ray[:,0]-depth))
        points=ray*depth[:,None]+R[:3,3]
        pose=np.linalg.inv(ref.object_from_camera)
        cam=points@pose[:3,:3].T+pose[:3,3]
        proj=cam@ref.K.T
        return ref.crop_uv(proj[:,:2]/proj[:,2,None]),cam[:,2]
    return mapping

def align(t,ref):
    project=plane_and_map(t,ref)
    dy,dx=np.where(t.support)
    uv=np.c_[dx,dy]
    guide,z=project(uv)
    shift=np.zeros(2)
    if len(t.light)==2:
        expected=project(t.light)[0]
        shift=np.mean(ref.light-expected,axis=0)
        guide+=shift
    # Projected red highlights are transferred only near directly observed lights.
    # No unobserved region can contribute red at the bottom crop.
    safe_light=np.zeros((H,W),'uint8')
    for x,y in t.light:cv2.circle(safe_light,(int(x),int(y)),70,1,-1)
    mx=np.full((H,W),-1,'float32')
    my=mx.copy()
    mx[dy,dx],my[dy,dx]=guide.T
    warped=cv2.remap(ref.img,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(127,127,127))
    support=cv2.remap(ref.support.astype('uint8'),mx,my,cv2.INTER_NEAREST).astype(bool)&t.support
    redpixels=((warped[...,0].astype('int')-warped[...,1]>28)&(warped[...,0].astype('int')-warped[...,2]>20)&(warped[...,0]>80))
    support&=~(cv2.dilate(redpixels.astype('uint8'),np.ones((9,9),'uint8')).astype(bool)&~safe_light.astype(bool))
    # Require coarse depth agreement in the source sensor. Raw010 has dynamic
    # exposure offset and 3DGS depth bias. Discount outliers, never claim
    # this tolerance quantifies true surface distance.
    ix,iy=np.rint(ref.uncrop_uv(guide)).astype('int32').T
    good=(ix>=0)&(ix<ref.mask.shape[1])&(iy>=0)&(iy<ref.mask.shape[0])
    error=np.full(len(z),np.inf)
    error[good]=np.abs(ref.depth[iy[good],ix[good]]-z[good])
    quality=np.zeros((H,W),np.float32)
    quality[dy,dx]=np.clip((1.5-error)/.75,0,1)
    # Do not transfer flank details aggressively when angular sampling is poor.
    side_fraction=np.zeros_like(quality)
    if len(t.light)==2:
        width=t.light[1,0]-t.light[0,0]
        side_fraction[dy,dx]=np.clip((t.light[0,0]-dx-.04*width)/(.22*width),0,1)
    angle_gap=min(1,abs(t.azim-ref.azim)/10.)
    wt=np.clip(cv2.distanceTransform(support.astype('uint8'),cv2.DIST_L2,5)/10.,0,1)
    wt*=cv2.GaussianBlur(quality,(0,0),6.)*(1-.80*angle_gap*side_fraction)
    strong=(wt>.15)&t.support
    out=np.where(t.support[:,:,None],t.img,127)
    out=np.rint(out+(warped.astype('float32')-out)*wt[:,:,None]).astype('uint8')
    return out,dict(shift=shift.round(3).tolist(),coverage=round(float(support.sum()/t.support.sum()),4), effective_fraction_015=round(float(strong.sum()/t.support.sum()),4),mean_reference_weight=round(float(wt[t.support].mean()),4))

def visible_parts(t):
    parts=['rear glass','roof trim']
    if len(t.light)==2:
        parts.append('two visible rear lamps' if t.light[:,1].max()<H-18 else 'two partially cropped rear lamps')
        if t.light[:,1].max()<H-40:parts.append('trunk lid')
    elif len(t.light)==1:
        parts.append('only a fragment of the image-left rear lamp' if t.light[0,0]<W/2 else 'only a fragment of the image-right rear lamp')
    if abs(t.azim)>5.:parts.append('left flank' if t.azim>0 else 'right flank')
    if not t.mask[-1].any():parts.extend(['rear bumper','visible tire edges'])
    return parts

def output(t,ref,folder):
    i=t.i
    stem=f'raw{i:03d}'
    t.target()
    out,proof=align(t,ref)
    test=lamp_check(t.img,out)
    base=lamp_check(t.img,ref.img)
    clipped=bool(t.mask[-1].any())
    reasons=[]
    if abs(t.azim)>32. or t.azim<-4.:reasons.append('reference angle out of range')
    if not test['ok']: reasons.append('lamp placement')
    if not clipped and len(t.light)!=2: reasons.append('incomplete pair in full vehicle')
    if proof['coverage']<.65 or proof['effective_fraction_015']<.5: reasons.append('insufficient source support')
    if np.linalg.norm(proof['shift'])>50: reasons.append('large residual shift')
    if not np.all(out[~t.support]==127): reasons.append('background changed')
    if i in SAMPLES and folder==D/'refs':
        assert np.array_equal(t.img,q.load_image(J/f'fullq/fixed/{stem}.png'))
        assert t.crop==read(J/f'fullq/fixed/{stem}.json')['crop']
    buffer=io.BytesIO()
    Image.fromarray(t.img).save(buffer,'PNG')
    h=hashlib.sha256(buffer.getvalue()).hexdigest()
    path=folder/(stem+'.png')
    q.png(path,out)
    record=dict(raw=i,actor=ACT,camera='front',input_sha256=h,reference_sha256=sha(path),
                source_raw=ref.i,source_sha256=sha(J/'fullq/fixed/a17_fixed.png'),sensor_sha256=t.sensor_hash,
                target_archive_sha256=t.mask_hash,owner_sha256=t.v['owner_sha256'],depth_sha256=t.v['depth_sha256'],
                target_rgb_sha256=t.v['rgb_sha256'],guide_script_sha256=sha(Path(__file__)),
                source_azimuth_deg=round(ref.azim,5),target_azimuth_deg=round(t.azim,5),
                crop=t.crop,clipped=clipped,visible_lamps=len(t.light),visible_parts=visible_parts(t),
                visible_px=int(t.mask.sum()),retained_primary_support=round(float(t.support.sum()/((t.mask.sum())*t.ratio**2)),4),
                additional_owner_px={k:v['owner_px'][ACT] for k,v in t.s['views'].items() if k!='front'},
                fixed_lamp_check=base,lamp_check=test,accepted=not reasons,reason=', '.join(reasons),**proof)
    q.save(path.with_suffix('.json'),record)
    print(i,record['accepted'],record['visible_lamps'],record['target_azimuth_deg'],record['coverage'],record['reason'],flush=True)
    return record,np.hstack([t.img,ref.img,out])

def load_target(i,z,aux=False):
    stem=f'raw{i:03d}'
    if aux:
        return Camera(J/f'sensor/clean_probe/{stem}/sensor.json',J/f'sensor/masks/{stem}/front.npz',z)
    t=Camera(J/f'work/diff115/L1/{stem}/sensor.json',J/f'fullq/masks/{stem}/front.npz',z)
    assert t.i==i and t.v['path']==str(J/f'work/diff115/L1/{stem}/front.png')
    return t

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--frames',default=','.join(map(str,SAMPLES)))
    parser.add_argument('--aux',action='store_true',help='Separate sensor-probe geometry tests only')
    args=parser.parse_args()
    seq=tuple(map(int,args.frames.split(',')))
    assert seq and min(seq)>=SOURCE and max(seq)<=98 and len(set(seq))==len(seq)
    z=height()
    ref=load_reference(z)
    folder=D/('aux' if args.aux else 'refs')
    grid=[]
    failures=[]
    for i in seq:
        t=load_target(i,z,args.aux)
        row,v=output(t,ref,folder)
        if not row['accepted']:failures.append(i)
        if seq==SAMPLES or args.aux:grid.append(v)
    if grid:
        path=folder/'review.jpg'
        buf=io.BytesIO()
        Image.fromarray(np.vstack(grid)).resize((1296,288*len(grid)),Image.Resampling.LANCZOS).save(buf,'JPEG',quality=95)
        q.store(path,buf.getvalue())
    if failures:raise RuntimeError(dict(rejected=failures))
if __name__=='__main__':run()
