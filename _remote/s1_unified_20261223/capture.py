"""Common optical camera, time bracket and 3DGS operations for 065 and 692.

Integer coordinates denote pixel centres. All physical timestamps are seconds.
Only the generation-specific scene adapter may convert time to a training index.
"""
import numpy as np


def pose(x):
    return np.asarray(x.transform, np.float64).reshape(4,4)


def calibration(c, im, width, height):
    if c.name != im.name or width <= 0 or height <= 0:
        raise ValueError('camera or shape')
    fx, fy, cx, cy, *dist = c.intrinsic
    native = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    sx, sy = width/c.width, height/c.height
    resize = np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    cv_to_flu = np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1.]])
    ego, arm = pose(im.pose), pose(c.extrinsic)
    c2w = ego @ arm @ cv_to_flu
    if not np.allclose(c2w[:3,:3].T @ c2w[:3,:3],np.eye(3),atol=1e-6,rtol=0):
        raise ValueError('pose')
    m = im.velocity
    omega = ego[:3,:3] @ [m.w_x,m.w_y,m.w_z]
    vel = [m.v_x,m.v_y,m.v_z] + np.cross(omega,ego[:3,:3] @ arm[:3,3])
    d = c.rolling_shutter_direction
    duration = im.camera_readout_done_time-im.camera_trigger_time-im.shutter
    wait = im.camera_trigger_time-im.pose_timestamp+.5*im.shutter
    if d == 5:
        wait = duration = 0.
    elif d not in (1,2,3,4) or not 0 < duration < .1 or abs(wait) >= .1:
        raise ValueError('sensor timing')
    return dict(K=resize@native,native=native,dist=np.array(dist),c2w=c2w,t=im.pose_timestamp,
                size=(width,height),sensor=(c.width,c.height),direction=d,wait=wait,duration=duration,
                omega=c2w[:3,:3].T@omega,vel=c2w[:3,:3].T@vel)


def interpolation(times,raw,t):
    """Endpoint clamp. The raw index, never rounded time, owns the roster."""
    if not (0 <= raw < len(times)) or not np.isfinite(t):
        raise ValueError('clock')
    lo,hi = (max(0,raw-1),raw) if t<times[raw] else (raw,min(raw+1,len(times)-1))
    if t == times[raw] or lo==hi:
        return raw,raw,0.
    if not times[lo]<=t<=times[hi] or times[hi]<=times[lo]:
        raise ValueError('exposure outside neighboring frames')
    return lo,hi,float((t-times[lo])/(times[hi]-times[lo]))


def matrix(view,K,width,height,near,far):
    """Row-vector rasterizer. Projection maps integer centres to NDC pixel edges."""
    if not 0 < near < far:
        raise ValueError('clip')
    p=K.new_zeros((4,4))
    p[0,0],p[1,1]=2*K[0,0]/width,2*K[1,1]/height
    p[0,2],p[1,2]=2*(K[0,2]+.5)/width-1,2*(K[1,2]+.5)/height-1
    p[2,2],p[2,3],p[3,2]=far/(far-near),-far*near/(far-near),1
    return view.T.contiguous(),(p@view).T.contiguous(),-view[:3,:3].T@view[:3,3]


def raster(x,screen,rgb,features,opacity,scale,rotation,enabled,viewT,projT,center,
           width,height,fx,fy,degree,debug=False):
    from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    settings=GaussianRasterizationSettings(image_height=height,image_width=width,
        tanfovx=width/(2*float(fx)),tanfovy=height/(2*float(fy)),
        bg=x.new_zeros(3),scale_modifier=1.,viewmatrix=viewT,projmatrix=projT,
        sh_degree=degree,campos=center,prefiltered=False,debug=debug)
    return GaussianRasterizer(raster_settings=settings)(means3D=x.contiguous(),
        means2D=screen,colors_precomp=rgb.contiguous(),features=features.contiguous(),
        opacities=opacity.contiguous(),scales=scale.contiguous(),rotations=rotation.contiguous(),
        mask=enabled.contiguous())


def readout(cal,u,v):
    """Offset from image pose_timestamp at a DISTORTED sensor site."""
    d=cal['direction']
    axis=int(d in (1,3))
    frac=((v if axis else u)+.5)/cal['sensor'][axis]
    if d in (3,4):
        frac=1-frac
    return cal['wait']+cal['duration']*frac


def optical(cal,x,y,z,dt,actor=(0.,0.,0.)):
    """Camera twist incl. lever arm, object translation. x,y,z in camera metres."""
    vx,vy,vz=cal['vel']
    X,Y,Z=x+(actor[0]-vx)*dt,y+(actor[1]-vy)*dt,z+(actor[2]-vz)*dt
    wx,wy,wz=cal['omega']
    w=np.linalg.norm(cal['omega'])
    a,b,c=wy*Z-wz*Y,wz*X-wx*Z,wx*Y-wy*X
    s=dt if w<1e-7 else np.sin(w*dt)/w
    h=.5*dt**2 if w<1e-7 else 2*(np.sin(.5*dt*w)/w)**2
    return X-s*a+h*(wy*c-wz*b),Y-s*b+h*(wz*a-wx*c),Z-s*c+h*(wx*b-wy*a)


def distort(cal,x,y):
    k1,k2,p1,p2,k3=cal['dist']
    r=x*x+y*y
    m=1+r*(k1+r*(k2+r*k3))
    K=cal['native']
    return (K[0,0]*(x*m+2*p1*x*y+p2*(r+2*x*x))+K[0,2],
            K[1,1]*(y*m+p1*(r+2*y*y)+2*p2*x*y)+K[1,2])

