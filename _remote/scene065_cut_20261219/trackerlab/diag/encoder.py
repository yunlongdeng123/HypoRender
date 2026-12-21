"""CPU reference projection and passive SpatialCrossAttention observation for L1.
Only sensor metadata enter projection tests. No learned detail is inferred here.
"""
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
T = D.parent
J = T.parent
U = J / 'uniad'
V = T / 'vad'
SPEC = {
    # BEV height and width 200; four pillar references; six layers. Pinned below.
    'uniad': ([-51.2, -51.2, -5., 51.2, 51.2, 3.], U/'repo/projects',
              'configs/stage2_e2e/base_e2e.py', 'uniad',
              ['da05b3fe7d929fbd7e48dd85dbda9fa2278181a52cfbe411b60e570bae2b9d2c',
               '9a4cecc2c7015aa4c2be7f7dbda2a0a1a318b12e89ca308d8abda36eb64c9410',
               '2667bdcd38bf579ab87b005511e6741ecc3c5db16637a30eb0e7eb9dc7f57ec7']),
    'vad': ([-15., -30., -2., 15., 30., 2.], V/'VAD/projects',
            'configs/VAD/VAD_base_stage_2.py', 'VAD',
            ['8afd426fa437148ec9481df0091d9298ad71eda6166b67cedd077d8e9d3ce172',
             'eaf5880e8855bdb95ad45babfcbe3fee5273e98aae739d285b0f3f55ffbada81',
             'a876b5b0ba26dcd1b0b97d8e4910d235cad0db7f2917ffe60fb0714a098f974e'])
}
CAM = ('front', 'front_right', 'front_left', 'back', 'back_left', 'back_right')
L2E = np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,1.8],[0.,0.,0.,1.]])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def geometry(name):
    pc, root, cfg, sub, hashes = SPEC[name]
    folder = root/'mmdet3d_plugin'/sub/'modules'
    files = [root/cfg, folder/'encoder.py', folder/'spatial_cross_attention.py']
    assert [sha(p) for p in files] == hashes
    idx = T/'inputs.json'
    assert sha(idx) == '879c80b20c3ecc0cf12c76525837d31c08deb16b083154cb096070454c261791'
    stream = read(idx)
    audit = J/'trackwhy/audit.json'
    assert sha(audit) == 'c39cbec27e12b450ba657dc572ee351a9e88ffce5cbb3a7b7d86f8d79f97b451'
    case = read(audit)['cases'][stream['case'].split('/', 1)[1]]
    assert case['source'] == stream['rollout']
    assert tuple(stream['bgr_order']) == CAM[:3]
    pc = np.asarray(pc)
    coord = np.stack(np.meshgrid(*[
        (np.arange(200)+.5)*(pc[k+3]-pc[k])/200+pc[k] for k in (0,1)]), -1).reshape(-1,2)
    zz = np.linspace(pc[2]+.5, pc[5]-.5, 4)
    return pc, coord, zz, stream, case['steps'], files


def footprint(coord, frame, actor, dims):
    # Same row-vector convention as benchmark.actors, no BEV OCC-head rescaling.
    pose = np.asarray(frame['T_map_ego'])
    q = pose[:2,:2] @ L2E[:2,:2]
    xy = (np.asarray(actor[:2])-pose[:2,3]) @ q
    c, s = np.cos(actor[2]), np.sin(actor[2])
    local = (coord-xy) @ np.linalg.inv(np.array([[c,s],[-s,c]]) @ q)
    return np.flatnonzero((np.abs(local)<=np.array(dims[:2])*.5).all(-1)), xy


def in_box(uv, box):
    # Coordinate of an input pixel's center projected by the parser from 480x320.
    scale = np.array([1600/480, 900/320])
    uv = (uv*[1600,900]+.5)/scale
    return ((uv>=box[:2]) & (uv<box[2:])).all(-1)


class EncoderAudit:
    """Read-only hooks. The footprint selects *detached* observations only.

    GPU runtime uses one image batch with all six camera slots at once.
    begin(raw, actor=[world_x, world_y, yaw]) also supports a moved a17.
    """
    def __init__(self, model, name, _check=None):
        assert __debug__ and name in SPEC and not model.training
        pc, self.coord, _, index, self.audit, _ = geometry(name)
        self.frames = index['frames']
        if _check is None:
            record = read(D/'encoder.json')
            assert record['source']==sha(Path(__file__)) and record[name]['synthetic_hook']['outputs_equal']
            _check = record['footprints']
        self.by_raw = {r['raw']: r for r in _check}
        self.layers = [m for m in model.modules() if type(m).__name__=='SpatialCrossAttention']
        assert len(self.layers)==6 and all(np.allclose(m.pc_range,pc) for m in self.layers)
        self.raw = None
        self.handles = []
        for mod in self.layers:
            deform = mod.deformable_attention
            self.handles += [
                mod.register_forward_pre_hook(self._mask, with_kwargs=True),
                deform.register_forward_pre_hook(self._refs, with_kwargs=True),
                deform.sampling_offsets.register_forward_hook(self._offsets),
                deform.attention_weights.register_forward_hook(self._weights),
            ]

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def begin(self, raw, actor=None):
        assert self.raw is None and self.handles
        ref = self.by_raw[int(raw)]
        original = ref['actor']
        actor = original if actor is None else list(actor)
        assert len(actor)==3 and np.isfinite(actor).all()
        self.roi = self.audit[raw//5]['roi'] if np.allclose(actor,original,rtol=0,atol=1e-6) else None
        self.select, _ = footprint(self.coord, self.frames[raw//5], actor, ref['dims'])
        self.raw = int(raw)
        self.stats = []

    def end(self):
        assert self.raw is not None and len(self.stats)==len(self.layers)
        result = dict(raw=self.raw, cells=len(self.select), layers=self.stats)
        self.raw = None
        return result

    def _mask(self, mod, args, kw):
        if self.raw is None:
            return
        assert self.layers[len(self.stats)] is mod
        mask = kw['bev_mask'].detach()[:,0]
        assert mask.shape == (6,40000,4)
        self.seen = mask.cpu().numpy()
        self.deform = mod.deformable_attention

    def _refs(self, mod, args, kw):
        if self.raw is None:
            return
        assert self.deform is mod and kw['query'].shape[0]==6
        # Per-camera rows are packed by nonzero(any(z)), in ascending grid order.
        active = self.seen.any(-1)
        cam, col = np.nonzero(active[:3,self.select])
        packed = np.cumsum(active,axis=1)[cam,self.select[col]]-1
        self.which = (cam, packed)
        self.cam_factor = 1./active[:,self.select[col]].sum(0)
        self.sizes = kw['spatial_shapes'].detach().cpu().numpy()[:,::-1].astype('f')
        self.uv = kw['reference_points'].detach()[self.which].float().cpu().numpy()

    def _offsets(self, mod, args, out):
        if self.raw is not None:
            assert mod is self.deform.sampling_offsets
            self.off = out.detach()[self.which].float().cpu().numpy()

    def _weights(self, mod, args, out):
        if self.raw is None:
            return
        assert mod is self.deform.attention_weights
        d = self.deform
        cam = self.which[0]
        n, h, l, p = len(cam), d.num_heads, d.num_levels, d.num_points
        assert p%4==0 and self.uv.shape==(n,4,2)
        logits = out.detach()[self.which].float().cpu().numpy().reshape(n,h,l*p)
        probs = np.exp(logits-logits.max(-1,keepdims=True))
        weights = (probs/probs.sum(-1,keepdims=True)).reshape(n,h,l,p)
        # Same last-dimension order as MSDeformableAttention3D.forward.
        locations = self.uv[:,None,None,np.arange(p)%4,:]+self.off.reshape(n,h,l,p,2)/self.sizes[None,None,:,None,:]
        assert np.isfinite(weights).all() and np.isfinite(locations).all()
        inside = ((locations>0)&(locations<1)).all(-1)
        front = inside & (cam[:,None,None,None]==0)
        def mass(mask):
            per_camera = (weights*mask).sum((2,3)).mean(-1)
            return round(float(per_camera@self.cam_factor/max(len(self.select),1)),7)
        masks = self.seen[:3,self.select]
        self.stats.append(dict(front_cells=int(masks[0].any(-1).sum()),
                               front_refs=int(masks[0].sum()), valid_mass=mass(inside),
                               front_mass=mass(front),
                               roi_mass=None if self.roi is None else mass(front & in_box(locations,self.roi))))


def metadata(name, frame, rear):
    ego = np.array(frame['T_map_ego'])
    factor = .8 if name=='vad' else 1.
    a, b = 1600/480, 900/320
    mats = []
    for cam in CAM:
        if cam in CAM[:3]:
            entry = frame['rig'][cam]
            k = np.array([[a,0,.5*a-.5],[0,b,.5*b-.5],[0,0,1]]) @ entry['K']
            e2c = np.linalg.inv(entry['T_map_camera']) @ ego
        else:
            entry = rear['CAM_'+cam.upper()]
            intr = entry['intrinsic']
            k = np.array([[800/math.tan(intr['fovx']/2),0,2*intr['cx']],
                          [0,450/math.tan(intr['fovy']/2),2*intr['cy']],[0,0,1.]])
            e2c = np.asarray(entry['l2c']) @ np.linalg.inv(L2E)
        k4 = np.eye(4, dtype=np.float32 if name=='vad' else np.float64)
        k4[:3,:3] = k
        k4[:2,:] *= factor
        mats.append(k4 @ e2c @ L2E)
    return dict(img_shape=[[int(900*factor),int(1600*factor),3]]*6, lidar2img=mats)


def method(path, cls, name, env):
    # Only the named unbound function. Omit MMCV decorators and registry/CUDA setup.
    node, = [c for c in ast.parse(path.read_bytes()).body if isinstance(c,ast.ClassDef) and c.name==cls]
    fn, = [f for f in node.body if isinstance(f,ast.FunctionDef) and f.name==name]
    fn.decorator_list = []
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),env)
    return env[name]


def synthetic(name, path, footprint_rows, refs, mask):
    """Run both vendor attention forwards on CPU with small random tensors.

    Capture the actual sampler arguments independently and compare to the hook.
    The synthetic feature maps/linear weights are deliberately not model outputs.
    """
    import torch
    from torch import nn
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
    direct = []

    def sample(value, shapes, locations, weights):
        if len(direct)==0:
            direct.append((locations.clone(),weights.clone()))
        return multi_scale_deformable_attn_pytorch(value,shapes,locations,weights)

    env = dict(torch=torch, np=np, multi_scale_deformable_attn_pytorch=sample)

    class Inner(nn.Module):
        forward = method(path, 'MSDeformableAttention3D','forward',env)
        def __init__(self):
            super().__init__()
            self.batch_first = True
            self.num_heads, self.num_levels, self.num_points = 2,4,8
            self.value_proj = nn.Identity()
            self.attention_weights = nn.Linear(8,2*4*8)
            self.sampling_offsets = nn.Linear(8,2*4*8*2)

    class SpatialCrossAttention(nn.Module):
        forward = method(path, 'SpatialCrossAttention','forward',env)
        def __init__(self):
            super().__init__()
            self.num_cams, self.embed_dims, self.pc_range = 6,8,SPEC[name][0]
            self.output_proj = self.dropout = nn.Identity()
            self.deformable_attention = Inner()

    torch.manual_seed(587)
    layers = nn.ModuleList([SpatialCrossAttention() for _ in range(6)]).eval()
    audit = EncoderAudit(layers,name,footprint_rows)
    audit.begin(75)
    chosen = audit.select
    valid = mask.clone()
    extra = torch.zeros(40000,dtype=torch.bool)
    extra[::271] = True
    extra[chosen] = True
    valid[:,:,~extra] = False
    # Exercise two-camera packing, null camera weights and differing masks in a clone.
    valid[1,:,chosen[::3]] = True
    valid[0,:,chosen[::7]] = False
    valid[4,:,chosen[::9]] = True
    shapes = torch.tensor([[12,16],[6,8],[3,4],[2,2]])
    sizes = shapes.prod(-1)
    value = torch.randn(6,int(sizes.sum()),1,8)
    query = torch.randn(1,40000,8)
    def run():
        return [m(query,value,value,spatial_shapes=shapes,reference_points_cam=refs,bev_mask=valid,
                  level_start_index=sizes.cumsum(0)-sizes) for m in layers]
    hooked = run()
    got = audit.end()['layers']
    audit.begin(75,actor=[*footprint_rows[15]['actor'][:2],.3])
    second = run()
    assert all(d['roi_mass'] is None for d in audit.end()['layers'])
    audit.close()
    control = run()
    assert all(torch.equal(a,b) and torch.equal(b,c) for a,b,c in zip(hooked,second,control))
    loc, wt = direct[0]
    seen = valid[:,0].any(-1)
    ref = np.zeros(3)
    for camera in range(3):
        packed = seen[camera].nonzero().flatten().numpy()
        at = np.flatnonzero(np.isin(packed,chosen))
        coords = loc[camera,at].numpy()
        ok = ((coords>0)&(coords<1)).all(-1)
        weights = wt[camera,at].numpy()
        count = seen[:,packed[at]].sum(0).numpy()
        def mass(mask):
            return np.sum((weights*mask).sum((2,3)).mean(-1)/count)/len(chosen)
        ref[0] += mass(ok)
        if camera==0:
            ref[1] = mass(ok)
            ref[2] = mass(ok & in_box(coords,audit.roi or audit.audit[15]['roi']))
    delta = abs(ref-np.array([got[0][key] for key in ('valid_mass','front_mass','roi_mass')]))
    assert max(delta)<1.e-6
    return dict(outputs_equal=True,layers=len(got),probe='synthetic random, raw075 indices, first-layer sampler',
                max_mass_error=float(max(delta)),changed_actor=True)


def measure(name, footprints):
    import torch
    from mmcv.utils import digit_version, TORCH_VERSION
    pc, coord, zz, stream, rows, files = geometry(name)
    env = dict(np=np,torch=torch,digit_version=digit_version,TORCH_VERSION=TORCH_VERSION)
    create = method(files[1],'BEVFormerEncoder','get_reference_points',env)
    project = method(files[1],'BEVFormerEncoder','point_sampling',env)
    allrefs = create(200,200,pc[5]-pc[2],4,device='cpu')
    rawxyz = allrefs[0].numpy()*(pc[3:]-pc[:3])+pc[:3]
    assert np.max(np.abs(rawxyz[:,:,:2]-coord[None]))<5.e-6
    assert np.max(np.abs(rawxyz[:,:,2]-zz[:,None]))<5.e-6
    rear = read(U/'rear.json')['rear']
    result = dict(files={str(p.relative_to(J)):sha(p) for p in files},
                  pc_range=pc.tolist(), grid_m=((pc[3:5]-pc[:2])/200).tolist(),
                  z_m=zz.tolist(),frames=[])
    max_error = 0.
    for fp, frame, row in zip(footprints,stream['frames'],rows):
        assert fp['raw']==frame['raw']==row['raw'] and frame['variants']['actual']['bgr']==row['bgr']
        which, xy = footprint(coord,frame,fp['actor'],fp['dims'])
        assert np.allclose(xy, row['xy'],atol=.00001,rtol=0)
        meta = metadata(name,frame,rear)
        full, active = project(None,allrefs,pc.tolist(),[meta])
        assert tuple(active.shape)==(6,1,40000,4)
        uv = full[:,0,which].numpy()
        good = active[:,0,which].numpy()
        # Independent double precision projection of the same metric anchors.
        xyz = np.ones((len(which),4,4))
        xyz[:,:,:2] = coord[which,None]
        xyz[:,:,2] = zz
        prod = np.einsum('cij,ntj->cnti',np.stack(meta['lidar2img']),xyz)
        dims = meta['img_shape'][0][:2][::-1]
        calc = prod[...,:2]/np.maximum(prod[...,2:3],1.e-5)/dims
        valid = (prod[...,2]>1.e-5)&((calc>0)&(calc<1)).all(-1)
        assert np.array_equal(valid,good), row['raw']
        max_error = max(max_error,float(np.max(abs(calc[valid]-uv[valid])*dims)))
        roi = good[0] & in_box(uv[0],row['roi'])
        result['frames'].append(dict(raw=row['raw'],xy_m=xy.round(5).tolist(),gap_m=row['gap_m'],
            bottom_margin_px=row['bottom_margin_px'], owner_px_frl=[row['px'][k] for k in [1,2,0]],
            cells=len(which),any_front_camera_cells=int(good[:3].any((0,2)).sum()),
            visible_cells_per_camera=good.any(-1).sum(-1).tolist(),
            front_refs_by_z=good[0].sum(0).tolist(),front_refs=int(good[0].sum()),
            front_roi_by_z=roi.sum(0).tolist(),front_roi_refs=int(roi.sum()),
            front_roi_cells=int(roi.any(-1).sum())))
        if row['raw']==75:
            result['synthetic_hook'] = synthetic(name,files[2],footprints,full,active)
    assert len(result['frames'])==20 and max_error<.01
    result['max_valid_reprojection_delta_px'] = max_error
    result['mask_disagreements'] = 0
    return result


def run():
    import os
    import resource
    import torch
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    sys.path.insert(0,str(J))
    import world
    scene = world.Scene()
    index = read(T/'inputs.json')
    source = J/index['case']/'rollout.json'
    assert sha(source)==index['rollout']
    states = [r for r in read(source)['states'] if 'plan' in r]
    assert [r['raw'] for r in states]==list(range(0,100,5))
    footprints = []
    for row,f in zip(states,index['frames']):
        i = row['raw']
        assert f['raw']==i and np.allclose(scene.rear(i,row['actors']['ego']),f['T_map_ego'],rtol=0,atol=1e-8)
        assert np.allclose(scene.cut[i],row['actors']['a17'],rtol=0,atol=1e-8)
        footprints.append(dict(raw=i,actor=row['actors']['a17'],dims=scene.dims[i]['a17']))
    data = dict(source=sha(Path(__file__)), rollout=index['rollout'],inputs=sha(T/'inputs.json'),
                physical_map=world.TRACK, rear=sha(U/'rear.json'), camera_order=list(CAM),torch=torch.__version__,
                forwards=0, footprints=footprints, mode='CPU projection + synthetic attention, no policy call')
    with torch.no_grad():
        for name in SPEC:
            data[name] = measure(name, footprints)
            print(name, data[name]['frames'][15],data[name]['synthetic_hook'])
    data['peak_rss_kib'] = resource.getrusage(0).ru_maxrss
    target = D/'encoder.json'
    dest = target.with_suffix('.tmp')
    dest.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    dest.replace(target)
    print(sha(target),data['peak_rss_kib'])


if __name__=='__main__':
    run()
