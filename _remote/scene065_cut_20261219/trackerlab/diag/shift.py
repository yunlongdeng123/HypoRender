"""Measure and optionally split BEVFormer temporal-attention references.

No actor metadata needed. A passive audit does not return any hook replacements.
"""
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

D = Path(__file__).resolve().parent
T = D.parent
J = T.parent
U = J/'uniad'
ROOTS = {'uniad': U/'repo/projects', 'vad': T/'vad/VAD/projects'}
PINS = {
    'uniad': ['da05b3fe7d929fbd7e48dd85dbda9fa2278181a52cfbe411b60e570bae2b9d2c',
              'cffd73d5a7a8e43f3294e02ac36547bd552aaf732832a64dfdd150412079515d',
              '9a4cecc2c7015aa4c2be7f7dbda2a0a1a318b12e89ca308d8abda36eb64c9410',
              'b69c6849d535fa1f815dbc7a182c9778d72bff0debfa0df1ac2e65304d44684a',
              'a832843401a6e7ef049fa5ae81e0ae92ab1ec66745af0be71aae703d7accbfdc'],
    'vad': ['8afd426fa437148ec9481df0091d9298ad71eda6166b67cedd077d8e9d3ce172',
            '83b0df8e37ee9743dfe78ce3e5bf72bfa16d215a9f0501f78afe73d964368c9e',
            'eaf5880e8855bdb95ad45babfcbe3fee5273e98aae739d285b0f3f55ffbada81',
            '8c8f8de6e4632d475bd02077a4e548924347d9bad540c4f6b6b934ccd3391eed',
            '4e3c828125aeee521fe40756a422b5fb13410381c2dfd998ab26048f75b7f22f']
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec(name):
    root = ROOTS[name]
    v = name=='vad'
    m = root/'mmdet3d_plugin'/('VAD' if v else 'uniad')
    cfg = root/'configs'/('VAD/VAD_base_stage_2.py' if v else 'stage2_e2e/base_e2e.py')
    tr = m/('VAD_transformer.py' if v else 'modules/transformer.py')
    hd = m/('VAD_head.py' if v else 'dense_heads/track_head.py')
    enc, tsa = m/'modules/encoder.py', m/'modules/temporal_self_attention.py'
    assert __debug__ and [sha(p) for p in [cfg,tr,enc,tsa,hd]] == PINS[name]
    assert 'use_shift=True' in cfg.read_text()
    assert 'grid_length=(self.real_h / self.bev_h,' in hd.read_text()
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(cfg.read_text()).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id in ('bev_h_', 'bev_w_', 'point_cloud_range')}
    assert vals['bev_h_']==vals['bev_w_']==200
    pc = np.array(vals['point_cloud_range'])
    return pc, (pc[3:5]-pc[:2])/200, (tr,enc,tsa)


class ShiftAudit:
    def __init__(self,model,name):
        pc, self.grid, _ = spec(name)
        head = model.pts_bbox_head
        self.enc = head.transformer.encoder
        assert not model.training and head.transformer.use_shift
        assert head.bev_h==head.bev_w==200 and np.allclose(pc,self.enc.pc_range)
        assert np.allclose(self.grid,[head.real_w/head.bev_w, head.real_h/head.bev_h])
        self.layers = [layer.attentions[0] for layer in self.enc.layers]
        assert len(self.layers)==6 and all(type(m).__name__=='TemporalSelfAttention'
                                         and m.num_bev_queue==2 for m in self.layers)
        self.handles = [self.enc.register_forward_pre_hook(self._enter, with_kwargs=True)]
        for m in self.layers:
            self.handles.append(m.register_forward_pre_hook(self._tsa, with_kwargs=True))
        self.split = None

    def begin(self,split):
        assert self.handles and self.split is None and isinstance(split,bool)
        self.split = split
        self.count = 0
        self.shift = self.base = self.expected = self.history = None
        self.checks = []

    def _enter(self,mod,args,kw):
        if self.split is None:
            return
        assert self.shift is None and kw['bev_h']==kw['bev_w']==200
        self.shift = kw['shift'].detach().clone()
        assert self.shift.shape==(1,2)

    def _tsa(self,mod,args,kw):
        if self.split is None:
            return
        assert mod is self.layers[self.count] and self.shift is not None
        r = kw['reference_points']
        assert tuple(r.shape)==(2,40000,1,2)
        # Read the actual value tensor here. A separate encoder pre-hook can drop history.
        history = args[2] is not None
        if not self.count:
            self.history = history
            self.base = self.enc.get_reference_points(
                200,200,dim='2d',bs=1,device=r.device,dtype=r.dtype)
            self.expected = self.base + self.shift[:,None,None,:].to(r.dtype)
        assert history==self.history
        self.checks.append((r.detach()==self.expected).all())
        self.count += 1
        if self.split:
            # The first value is previous BEV if present. With no history the
            # TSA duplicates today's query, so both references are current.
            new = torch.cat((r[0:1] if history else self.base, self.base),dim=0)
            return args,dict(kw,reference_points=new)

    def end(self):
        assert self.split is not None and self.count==len(self.layers)
        assert torch.stack(self.checks).all().item(), 'unexpected vendor temporal references'
        uv = self.shift[0].float().cpu().numpy().astype(float)
        cells = uv * 200
        assert np.isfinite(cells).all()
        x = cells.round(7).tolist()
        result = dict(split=self.split, history=self.history, layers=self.count,
                      shift_xy=uv.tolist(), shift_cells_xy=x, shift_m_xy=(cells*self.grid).round(7).tolist(),
                      slots_cells_xy=[x if self.history or not self.split else [0.,0.],
                                      [0.,0.] if self.split else x])
        self.base = self.expected = self.shift = self.split = None
        self.checks = []
        return result

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def extract(path,cls,fn,clone=False):
    # Execute the pinned method body without requiring the full CUDA registry.
    src = path.read_text()
    if clone:
        assert fn=='forward' and src.count('shift_ref_2d = ref_2d  # .clone()')==1
        src = src.replace('shift_ref_2d = ref_2d  # .clone()', 'shift_ref_2d = ref_2d.clone()')
    nodes = ast.parse(src).body
    if cls:
        nodes, = [n.body for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls]
    node, = [n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==fn]
    node.decorator_list = []
    ns = dict(torch=torch, np=np, F=torch.nn.functional,
              digit_version=lambda s:tuple(map(int,s.split('.')[:2])), TORCH_VERSION=torch.__version__)
    if cls=='TemporalSelfAttention':
        mm = U/'venv/lib/python3.9/site-packages/mmcv/ops/multi_scale_deform_attn.py'
        assert sha(mm)=='c3d1469a8a40df0e27dbea8809f66863d9d57243ecaa6b2d597afc9e095b9f83'
        ns['multi_scale_deformable_attn_pytorch'] = extract(mm,None,'multi_scale_deformable_attn_pytorch')
    exec(compile(ast.Module([node],[]),str(path),'exec'),ns)
    return ns[fn]


def fixture(name,clone=False):
    pc,grid,(tr,enc,tsa) = spec(name)
    def layer():
        att = type('TemporalSelfAttention',(nn.Module,),
                   dict(forward=extract(tsa,'TemporalSelfAttention','forward')))()
        att.num_bev_queue,att.num_heads,att.num_levels,att.num_points = 2,1,1,1
        att.batch_first = True
        att.output_proj = att.value_proj = att.dropout = nn.Identity()
        att.sampling_offsets = nn.Linear(2,4,bias=False)
        att.attention_weights = nn.Linear(2,2,bias=False)
        for p in att.parameters():
            p.data.zero_()
        a = type('BEVFormerLayer',(nn.Module,),dict(forward=extract(enc,'BEVFormerLayer','forward')))()
        a.attentions = nn.ModuleList([att])
        a.pre_norm,a.operation_order,a.num_attn = False,('self_attn',),1
        return a
    cls = 'BEVFormerEncoder'
    e = type(cls,(nn.Module,),dict(forward=extract(enc,cls,'forward',clone),
             get_reference_points=staticmethod(extract(enc,cls,'get_reference_points')),
             point_sampling=extract(enc,cls,'point_sampling')))()
    e.layers = nn.ModuleList([layer() for _ in range(6)])
    e.pc_range,e.num_points_in_pillar,e.return_intermediate = pc.tolist(),4,False
    cls = 'VADPerceptionTransformer' if name=='vad' else 'PerceptionTransformer'
    t = type(cls,(nn.Module,),dict(forward=extract(tr,cls,'get_bev_features')))()
    t.use_shift,t.rotate_prev_bev,t.use_cams_embeds,t.use_can_bus = True,False,False,False
    t.encoder,t.can_bus_mlp,t.level_embeds = e,nn.Linear(18,1),torch.zeros((1,1))
    model = nn.Module()
    head = model.pts_bbox_head = nn.Module()
    head.transformer = t
    head.bev_h = head.bev_w = 200
    head.real_w,head.real_h = grid*200
    model.eval()
    return model


@torch.no_grad()
def check(name,frames):
    pc, grid, _ = spec(name)
    orig, split = fixture(name),fixture(name,True)
    tf = orig.pts_bbox_head.transformer
    alt = split.pts_bbox_head.transformer
    audit = ShiftAudit(orig,name)
    rays = torch.arange(40000).float().reshape(-1,1)/40000
    prev = 1-rays[:,None,:]
    def run(t,bus,history=True):
        meta = dict(img_shape=[(320,480,3)],lidar2img=np.eye(4)[None],can_bus=bus)
        return t([torch.zeros((1,1,1,1,1))],rays,200,200,grid_length=grid[::-1],
                 bev_pos=torch.zeros((1,1,200,200)),prev_bev=prev if history else None,img_metas=[meta])
    zero = np.linalg.inv(frames[0]['T_map_ego'])
    rows = []
    for raw in [60,70,75,85]:
        i = raw//5
        a,b = [zero@f['T_map_ego'] for f in frames[i-1:i+1]]
        bus = np.zeros(18)
        bus[:2] = b[:2,3] - a[:2,3]
        yaw = np.arctan2(b[1,0],b[0,0])
        bus[-2] = yaw % (2*np.pi)
        plain = run(tf,bus)
        audit.begin(False)
        same = run(tf,bus)
        before = audit.end()
        audit.begin(True)
        fixed = run(tf,bus)
        after = audit.end()
        assert before['history'] and after['history'] and torch.equal(plain,same)
        assert torch.equal(fixed,run(alt,bus)) and not torch.equal(fixed,plain)
        delta = np.array([[np.sin(yaw),-np.cos(yaw)],[np.cos(yaw),np.sin(yaw)]])@bus[:2]
        assert np.allclose(after['shift_m_xy'],delta,atol=1e-6)
        rows.append(dict(raw=raw,can_dx_dy_yaw=[*bus[:2],bus[-2]],before=before,after=after))
    def drop(m,args,kw):
        return args,dict(kw,prev_bev=None)
    handle = tf.encoder.register_forward_pre_hook(drop,with_kwargs=True)
    audit.begin(True)
    nohist = run(tf,bus)
    drop_result = audit.end()
    assert not drop_result['history'] and torch.equal(nohist,run(alt,bus,False))
    plain_duplicate = run(tf,bus)
    audit.begin(False)
    assert torch.equal(run(tf,bus),plain_duplicate)
    other = audit.end()
    assert not other['history']
    handle.remove()
    z = np.zeros(18)
    cold = run(tf,z,False)
    audit.begin(True)
    assert torch.equal(cold,run(tf,z,False))
    assert not audit.end()['history']
    audit.close()
    assert torch.equal(plain,run(tf,bus))
    return dict(grid_m_xy=grid.tolist(),pc_range=pc.tolist(),rows=rows,
                no_history_nonzero_shift=drop_result,passive_exact=True,split_clone_exact=True,
                zero_delta_exact=True,restored=True,vendor=PINS[name])


if __name__=='__main__':
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    p = T/'inputs.json'
    assert sha(p)=='879c80b20c3ecc0cf12c76525837d31c08deb16b083154cb096070454c261791'
    idx = json.loads(p.read_bytes())
    result = dict(source=sha(Path(__file__)),inputs=sha(p),units='right_forward',
                  fixture='vendor encoder + transformer shift + 6 temporal layers, one-channel analytic probe',
                  trained_policy_calls=0)
    for name in ROOTS:
        result[name] = check(name,idx['frames'])
        print(name,result[name]['rows'][2])
    out = D/'shift.json'
    b = json.dumps(result,allow_nan=False,indent=2).encode()
    if out.exists():
        assert out.read_bytes()==b
    else:
        out.write_bytes(b)
