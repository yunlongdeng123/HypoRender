"""Query a raw070-anchored scene by absolute actor and ego poses in map metres."""
import gc
import threading
import cv2
from scene import *
from capture import query
from appearance import refine, load_road
from ground import patch

def image(file,expected):
    if sha(file)!=expected: raise RuntimeError('reference mismatch: '+str(file))
    return cv2.imread(str(file),cv2.IMREAD_COLOR)[:,:,::-1].copy()

def donors(k,absent=None):
    name='CAM_'+CAMS[k].upper()
    index=read(R/'recam/merged/keep'/name/'complete.json')
    if not (index['checkpoint_sha256']==SHA and index['route']=='keep' and
            index['all_frames_true_native_model_output'] and index['physical_offset_m']==0):
        raise ValueError('unverified ReCam prior')
    frame=index['rows'][70]
    assert frame['camera']==name and frame['raw']==70
    ref=image(frame['frame_path'],frame['frame_sha256'])
    edited=None
    if k==1:
        path=R/'diagnostics/temporal_auto_20261212/selected/070'
        prov=read(path/'provenance.json')
        assert (prov['checkpoint_sha256']==SHA and prov['kind']=='canonical'
                and prov['sha256']=='a31a2f9e515e17c2c6bb35289e750da8c076b4d812fb20bffb7dc78278bcf616')
        edited=dict(absent,native_rgb=absent['rgb'],rgb=image(path/'delete_a9.png',prov['sha256']))
    return ref,edited

def enrich(source,target,K,T,q,ref,edited,road):
    out=refine(source,target,K,T,q['delta'],q['motions'],q['removed'],ref,deleted=edited)
    out=patch(out,source,target,K,T,q,road,edited)
    weight=out['confidence']
    assert np.isfinite(weight).all() and 0<=weight.min()<=weight.max()<=1.00001
    assert out['stats']['outside_support_changes']==0
    assert not np.any(out['repair_mask']&out['prior_mask'])
    assert np.array_equal(target['rgb'][weight==0],out['rgb'][weight==0])
    return out

def annotate(frame,q,K,T):
    visibility={}
    for name in NAMES:
        pix=(frame['owner']==NAMES[name]) & (frame['alpha']>.15)
        y,x=np.nonzero(pix)
        visibility[name]=dict(active=name in q['roster'],pixels=len(x),
            bbox=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None)
    return dict(visibility=visibility,K=K.copy(),T_map_camera=q['delta']@T)

class Renderer:
    """CPU keeps only one 35K payload resident. GPU shares the restored 35K bank."""
    def __init__(self,backend='cpu',directory=ROOT):
        if backend not in ('cpu','gpu'): raise ValueError('cpu or gpu')
        self.directory=Path(directory)
        self.world=World(read(self.directory/'inputs.json'))
        self.type=backend
        self.lock=threading.RLock()
        self.cache={}
        self.road=load_road(self.directory/'road.npz')
        if backend=='cpu':
            from cpu_backend import Backend
        else:
            from gpu_backend import Backend
        self.builder=Backend

    def _get(self,k):
        if k not in self.cache:
            if self.type=='cpu':
                self.cache.clear()
                gc.collect()
            backend=self.builder(k)
            base=backend.render(np.eye(4),{},set())
            deleted=backend.render(np.eye(4),{},{NAMES['a9']}) if k==1 else None
            self.cache[k]=(backend,base,*donors(k,deleted))
        return self.cache[k]

    def render(self,timestamp,ego_pose=None,actors=None,cameras=CAMS,appearance=True,layers=False):
        """Time labels simulated state; it never advances logged vehicles. RGB is uint8 HWC."""
        if layers and self.type!='gpu':raise ValueError('independent layers require GPU')
        q=self.world.compile(timestamp,ego_pose,actors,cameras)
        views={}
        with self.lock:
            for name in q['cameras']:
                k=CAMS.index(name)
                b,base,ref,donor=self._get(k)
                native=(b.layers(q['delta'],q['motions'],q['removed']) if layers else query(b,q))
                result=dict(native,**annotate(native,q,b.K,b.T),native_rgb=native['rgb'])
                if appearance:
                    result.update(enrich(base,native,b.K,b.T,q,ref,donor,self.road))
                else:
                    result['confidence']=np.zeros_like(native['alpha'])
                # Integer renderer indices never become scene-facing actor names.
                labels=ALIAS[native['owner']]
                if (labels=='').any():raise ValueError('unknown rendered label')
                labels[native['alpha']<=.15]='background'
                result['owner']=labels
                if layers:
                    result['parts']={str(ALIAS[t]):v for t,v in native['parts'].items()}
                views[name]=result
                del b,base,ref,donor
        actors={n:dict(pose=v['pose'],dims=v['dims']) for n,v in q['roster'].items() if n!='ego'}
        return dict(views=views,timestamp=q['timestamp'],actors=actors,ego_pose=q['roster']['ego']['pose'],
                    anchor_raw=70,checkpoint=SHA)
