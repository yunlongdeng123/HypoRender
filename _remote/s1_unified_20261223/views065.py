"""Physical S1 views. Rigid pose deltas are per object, roster is per raw."""
import json, math, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from capture import matrix,raster

CAMERAS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')


class Exposure(float):
    """Keep the numeric legacy model clock for static code; do not reconstruct raw from it."""
    def __new__(cls,value,raw,t,delta,speed):
        q=super().__new__(cls,value)
        q.raw,q.seconds,q.delta,q.speed=raw,t,delta,speed
        return q


def base_at(bank,t):
    return bank.base_positions[t.raw]+t.delta,bank.base_quaternions[t.raw]


def pose_at(bank,t,multiply):
    p,q=base_at(bank,t)
    if bank.enabled_residual:
        z=bank.residual_at(t.raw).tanh()
        p=p+z[:,:3]*bank.args.editable_pose_translation_bound_m*bank.scale
        angle=math.radians(bank.args.editable_pose_rotation_bound_deg)/2
        qr=F.normalize(torch.cat((torch.ones_like(z[:,:1]),z[:,3:]*angle),1),dim=1)
        q=multiply(q,qr)
    return p,q,bank.available[t.raw]


class View(SimpleNamespace):
    def get_world_directions(self,train=False):
        u,v=self.grid.unbind(-1)
        x=(u-self.cx+(torch.rand_like(u) if train else .5))/self.fx
        y=(v-self.cy+(torch.rand_like(v) if train else .5))/self.fy
        ray=F.normalize(torch.stack((x,y,torch.ones_like(u)),0),dim=0)
        return (self.c2w[:3,:3]@ray.reshape(3,-1)).reshape(ray.shape)


class Physical:
    def __init__(self,args,transform,device):
        self.root=Path(args.unified_obs)
        meta=(self.root/'all.json').read_bytes()
        if hashlib.sha256(meta).hexdigest()!=args.unified_sha:
            raise ValueError('camera manifest')
        self.keys={(x['raw'],x['camera']):x for x in json.loads(meta)['rows']}
        if len(self.keys)!=597:raise ValueError('camera set')
        self.transform=np.asarray(transform)
        self.scale=np.linalg.norm(self.transform[:3,0])
        self.actors=list(args.dynamic_actor_ids)
        self.device=device
        self.grid=torch.stack(torch.meshgrid(torch.arange(320),torch.arange(480),indexing='ij')[::-1],-1).float().to(device)
        with np.load(self.root/'065/000_1.npz') as z:
            self.epoch=float(z['t'])-self.keys[0,1]['clock_ms']/1000

    def camera(self,raw,name,*,supervision=False,evaluation=False):
        if raw%5==4 and not evaluation and supervision:
            raise ValueError('holdout supervision')
        k=CAMERAS.index(name)+1
        row=self.keys[raw,k]
        assert row['train']==(raw%5!=4)
        packet=self.root/f'065/{raw:03d}_{k}.npz'
        if hashlib.sha256(packet.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(packet)
        with np.load(packet,allow_pickle=False) as data:
            a={k:data[k] for k in data.files}
        assert a['raw']==raw and a['camera']==k
        C=self.transform@a['c2w']
        C[:3,:3]/=self.scale
        view=torch.tensor(np.linalg.inv(C),device=self.device,dtype=torch.float32)
        K=torch.tensor(a['K'],device=self.device,dtype=torch.float32)
        V,P,center=matrix(view,K,480,320,.01,1000.)
        proj=matrix(torch.eye(4,device=self.device),K,480,320,.01,1000.)[1]
        def vectors(key):
            x=a[key][self.actors]@self.transform[:3,:3].T
            return torch.tensor(x,device=self.device,dtype=torch.float32)
        t=float(a['t'])
        stamp=Exposure(-1.98+.2*(t-self.epoch),raw,t,vectors('offset_world'),vectors('velocity_world')/.2)
        fx,fy=np.diag(a['K'])[:2]
        uid=raw if k==1 else 199+raw*2+k-2
        rgb=torch.from_numpy(a['rgb']).permute(2,0,1).float()/255.
        valid=a['valid'] if supervision else a['support']
        # S1 rays and confidence use pixel edge coordinates (x+.5-cx).
        # The shared matrix consumes the integer-centred K exactly once.
        return View(raw=raw,camera_name=name,legacy_front=False,observation_id=f'{raw:03d}/{name}',
            uid=uid,colmap_id=uid,timestamp=stamp,image_width=480,image_height=320,grid=self.grid,
            image_path=str(packet),image_name=f'{raw:03d}_{name}',fx=float(fx),fy=float(fy),
            cx=float(a['K'][0,2]+.5),cy=float(a['K'][1,2]+.5),K=a['K'],c2w=torch.tensor(C,dtype=torch.float32,device=self.device),
            FoVx=2*math.atan(240/fx),FoVy=2*math.atan(160/fy),world_view_transform=V,
            full_proj_transform=P,projection_matrix=proj,camera_center=center,
            original_image=rgb,valid_pixels=torch.from_numpy(valid)[None],objects=a['labels'],
            pts_depth=torch.from_numpy(a['depth']*np.float32(self.scale))[None],sky_mask=torch.from_numpy(a['sky'])[None],
            observed_dynamic_mask=torch.from_numpy(np.isin(a['labels'],self.actors).astype('f'))[None],
            offset_world=a['offset_world'])


def attach(scene,args,transform):
    physical=Physical(args,transform,'cuda')
    scene.physical_views=physical
    for test,table in [(False,scene.train_cameras),(True,scene.test_cameras)]:
        table[4]=[physical.camera(r,name,supervision=True,evaluation=test)
                  for r in range(199) if (r%5==4)==test for name in CAMERAS]


def sampler_key(camera):
    # Preserve the original sampler's ordering, while using physical observations.
    r=camera.raw
    if camera.camera_name==CAMERAS[0]:
        return f'image_0/0065{r:03d}'
    return f'images/{r:03d}_{camera.camera_name}'


def is_front(cam):
    return cam.camera_name==CAMERAS[0]


def draw(cam,args,degree,state,retain=True):
    if state.get('colors_precomp') is None or state.get('cov3D_precomp') is not None:
        raise ValueError('S1 expected precomputed SH colour and separate orientation/scale')
    factor=float(args.editable_raster_unit_scale)
    x=state['means3D']*factor
    view=cam.world_view_transform.clone()
    view[3,:3]*=factor
    screen=torch.zeros_like(x,requires_grad=True)+0
    if retain and screen.requires_grad:screen.retain_grad()
    _,rgb,feat,radii=raster(x,screen,state['colors_precomp'],state['features'],state['opacities'],
        state['scales']*factor,state['rotations'],state['mask'],view,view@cam.projection_matrix,
        cam.camera_center*factor,cam.image_width,cam.image_height,cam.fx,cam.fy,degree)
    return rgb,feat,radii,screen

