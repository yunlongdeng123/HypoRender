"""Differentiable 24-joint kinematics and linear blend skinning for scene 065.

Actor axes in metres are x forward, y left, z up. All joint rotations are
local rotation vectors in radians. A root rotation acts around the pelvis.
The actor-to-world transform is applied separately by the scene renderer.

rest_joints is a manually dimensioned skeleton for probes. SMPLTemplate
requires an explicit licensed model file and never falls back to that rig.
Run python -B rig.py for the asset-free tests, optionally pass a model path.
"""
import math
from pathlib import Path

import torch
from torch import nn


NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
)
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
PROBE_KIND = "manual_24_joint_skeleton"


def rest_joints(height=1.53, device=None, dtype=torch.float32):
    """Manual T-pose joint centres. At 1.53 m the crown is 0.110 m above
    the head centre and the sole 0.040 m below the foot centre.
    Left/right shoulder rotations about x of -pi/2,+pi/2 lower the arms.
    Hip flexion is negative about y, knee flexion positive about y.
    """
    if not (height > 0 and math.isfinite(height)):
        raise ValueError("positive height in metres required")
    xyz = [
        (0, 0, .045), (0, .084, .015), (0, -.084, .015),
        (-.015, 0, .158), (.010, .087, -.340), (.010, -.087, -.340),
        (-.026, 0, .303), (0, .089, -.690), (0, -.089, -.690),
        (-.025, 0, .431), (.122, .092, -.725), (.122, -.092, -.725),
        (-.012, 0, .520), (-.012, .076, .478), (-.012, -.076, .478),
        (.009, 0, .655), (0, .166, .473), (0, -.166, .473),
        (0, .408, .473), (0, -.408, .473), (0, .626, .473),
        (0, -.626, .473), (0, .708, .473), (0, -.708, .473),
    ]
    return torch.tensor(xyz, device=device, dtype=dtype) * (height / 1.53)


def axis_angle_to_matrix(v):
    """Rodrigues map with finite first derivatives at zero."""
    if v.shape[-1] != 3 or not v.is_floating_point():
        raise ValueError("expected floating point rotation vectors (...,3)")
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape, 3)
    theta = torch.linalg.vector_norm(v, dim=-1)[..., None, None]
    I = torch.eye(3, device=v.device, dtype=v.dtype)
    return I + torch.sinc(theta / math.pi) * K + .5 * torch.sinc(theta / (2*math.pi)).square() * (K @ K)


def _batch(x, b, dims, name):
    if x.ndim == dims - 1:
        x = x.unsqueeze(0)
    if x.ndim != dims or x.shape[0] not in (1, b):
        raise ValueError("unexpected batch for " + name)
    return x.expand(b, *x.shape[1:])


def _kinematics(local, joints):
    if local.ndim != 4 or local.shape[1:] != (24, 3, 3) or joints.shape[-2:] != (24, 3):
        raise ValueError("expected 24 joint rotations and 24 joint centres")
    j = _batch(joints, len(local), 3, "joints").unbind(1)
    rotations = local.unbind(1)
    global_r, global_j = [rotations[0]], [j[0]]
    for i in range(1, 24):
        p = PARENTS[i]
        global_j.append(global_j[p] + (global_r[p] @ (j[i]-j[p]).unsqueeze(-1)).squeeze(-1))
        global_r.append(global_r[p] @ rotations[i])
    return torch.stack(global_j, 1), torch.stack(global_r, 1)


def fk(pose, joints):
    """(B,24,3) local axes + (24,3) or (B,24,3) rest joints -> joint xyz and global R."""
    return _kinematics(axis_angle_to_matrix(pose), joints)


def lbs(xyz, weights, joints, joint_xyz, rotations):
    """Skin (N,3) points using (N,24) unit-sum weights. Inputs may be batched.

    The caller supplies rest joints and the two outputs of fk. Blend joint
    affine maps first to avoid a (B,N,24,3) point expansion.
    """
    if rotations.ndim != 4 or rotations.shape[1:] != (24,3,3):
        raise ValueError("expected global rotations (B,24,3,3)")
    b = len(rotations)
    xyz = _batch(xyz, b, 3, "xyz")
    w = _batch(weights, b, 3, "weights")
    j = _batch(joints, b, 3, "joints")
    if xyz.shape[-1] != 3 or w.shape[1:] != (xyz.shape[1],24) or j.shape != (b,24,3) or joint_xyz.shape != j.shape:
        raise ValueError("point, skinning weight or joint shape mismatch")
    tr = joint_xyz - (rotations @ j.unsqueeze(-1)).squeeze(-1)
    affine = torch.cat((rotations, tr.unsqueeze(-1)), -1)
    T = (w @ affine.reshape(b,24,12)).reshape(b,xyz.shape[1],3,4)
    return (T[..., :3] @ xyz.unsqueeze(-1)).squeeze(-1) + T[..., 3]


def _read_model(path):
    """Read only a trusted local SMPL model. No model is fetched or bundled."""
    import numpy as np
    import pickle

    class ChArray:
        # Historic Python 2 model files store shapedirs as chumpy.ch.Ch(x).
        pass

    class ModelReader(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("chumpy."):
                return ChArray
            if (module, name) in {
                ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
                ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "_reconstruct"),
                ("numpy._core.multiarray", "scalar"), ("scipy.sparse.csc", "csc_matrix"),
                ("scipy.sparse._csc", "csc_matrix"), ("scipy.sparse.csr", "csr_matrix"),
                ("scipy.sparse._csr", "csr_matrix"), ("_codecs", "encode"),
                ("__builtin__", "set"), ("builtins", "set"), ("collections", "OrderedDict"),
                ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
            }:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"Unexpected model type {module}.{name}, use a dense numeric NPZ")

    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in ("v_template","shapedirs","posedirs","J_regressor","weights",
                                      "kintree_table","f","faces") if k in f}
    elif path.suffix.lower() in (".pkl", ".pickle"):
        with path.open("rb") as f:
            data = ModelReader(f, encoding="latin1").load()
    else:
        raise ValueError("expected SMPL .pkl or numeric .npz")
    result = {}
    for k in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "kintree_table", "f"):
        if k == "f" and k not in data:
            v = data.get("faces", np.empty((0,3), dtype=np.int64))
        else:
            v = data[k]
        if isinstance(v, ChArray):
            v = v.x
        if hasattr(v, "toarray"):
            v = v.toarray()
        result[k] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64 if k in ("f","kintree_table") else np.float32))
    return result


def _directions(x, n):
    if x.ndim == 2 and x.shape[1] == n*3:
        x = x.T
    if x.ndim == 2 and x.shape[0] == n*3:
        x = x.reshape(n, 3, -1)
    if x.ndim != 3 or x.shape[:2] != (n,3):
        raise ValueError("invalid SMPL blend directions")
    return x


class SMPLTemplate(nn.Module):
    """Licensed 6890-vertex SMPL, with actor-local pose and metric output.

    The neutral mesh is scaled once to height (None preserves native metres).
    Shape changes are retained. Official SMPL +X left, +Y up, +Z forward
    become actor +Y, +Z, +X. To convert an entire native local axis-angle
    pose to this convention use pose[..., [2,0,1]].
    """
    kind = "smpl_template"

    def __init__(self, path, height=1.53, num_betas=10):
        super().__init__()
        d = _read_model(path)
        n = 6890
        tree = d["kintree_table"]
        if tree.shape != (2,24) or tuple(tree[0,1:].tolist()) != PARENTS[1:] or tree[1].tolist() != list(range(24)):
            raise ValueError("expected the standard 24-joint SMPL kinematic tree")
        v, w, reg = d["v_template"], d["weights"], d["J_regressor"]
        shape = _directions(d["shapedirs"], n)
        pose = _directions(d["posedirs"], n)
        if v.shape != (n,3) or w.shape != (n,24) or reg.shape != (24,n):
            raise ValueError("expected SMPL template, weights and joint regressor")
        if not 0 < num_betas <= shape.shape[-1] or pose.shape[-1] != 207:
            raise ValueError("unexpected shape or pose basis")
        if not all(torch.isfinite(x).all() for x in (v,w,reg,shape,pose)):
            raise ValueError("non-finite SMPL data")
        if w.min() < -1e-5 or (w.sum(-1)-1).abs().max()>1e-4:
            raise ValueError("invalid SMPL skinning weights")
        if (reg.sum(-1)-1).abs().max() > 1e-3:
            raise ValueError("invalid joint regression weights")
        f = d["f"]
        if f.ndim != 2 or f.shape[-1] != 3 or (f.numel() and (f.min()<0 or f.max()>=n)):
            raise ValueError("invalid triangle indices")
        H = float(v[:,1].max()-v[:,1].min())
        if not H>0 or (height is not None and not (height>0 and math.isfinite(height))):
            raise ValueError("invalid neutral height")
        self.scale = 1. if height is None else height/H
        self.num_betas = num_betas
        basis = torch.eye(3)[[2,0,1]]
        centre = reg[0] @ v
        centre[1] = (v[:,1].amax()+v[:,1].amin())*.5
        self.register_buffer("basis", basis)
        self.register_buffer("v_template", ((v-centre) @ basis.T)*self.scale)
        self.register_buffer("shapedirs", shape[:,[2,0,1],:num_betas].contiguous()*self.scale)
        self.register_buffer("posedirs", pose[:,[2,0,1],:].contiguous()*self.scale)
        self.register_buffer("j_regressor", reg)
        self.register_buffer("weights", w)
        self.register_buffer("faces", f)

    def shaped(self, betas=None):
        """Return vertices and rest joint centres, unbatched or batched like betas."""
        v = self.v_template
        if betas is not None:
            if betas.ndim not in (1,2) or betas.shape[-1] != self.num_betas:
                raise ValueError("shape coefficients must be (K,) or (B,K)")
            v = v + torch.einsum("vck,...k->...vc", self.shapedirs, betas)
        return v, self.j_regressor @ v

    def forward(self, pose, betas=None):
        """Return posed vertices, joint centres and joint rotations, all actor-local."""
        v, j = self.shaped(betas)
        local = axis_angle_to_matrix(pose)
        xyz, R = _kinematics(local, j)
        # Pose correctives use the original basis and exclude the root rotation.
        native = self.basis.T @ local[:,1:] @ self.basis
        coeff = (native-torch.eye(3,device=pose.device,dtype=pose.dtype)).flatten(1)
        dv = torch.einsum("vck,bk->bvc", self.posedirs, coeff)
        return lbs(v+dv, self.weights, j, xyz, R), xyz, R


def self_test(device="cpu", model=None):
    dtype = torch.float64
    j = rest_joints(device=device, dtype=dtype)
    pose = j.new_zeros((3,24,3))
    pose[1,16,0],pose[1,17,0] = -math.pi/2, math.pi/2
    pose[1,18,2] = -math.pi/2
    pose[2,0,2] = math.pi/2
    pose.requires_grad_()
    xyz, rot = fk(pose,j)
    w = torch.eye(24, device=device, dtype=dtype)
    out = lbs(j,w,j,xyz,rot)
    def same(a,b):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    same(out,xyz)
    same(xyz[0],j)
    same(rot[0],torch.eye(3,device=device,dtype=dtype).expand(24,3,3))
    same(xyz[1,18]-xyz[1,16],j.new_tensor([0,0,-.242]))
    same(xyz[1,20]-xyz[1,18],j.new_tensor([.218,0,0]))
    same(xyz[1,21]-xyz[1,17],j.new_tensor([0,0,-.460]))
    same(xyz[2,10]-xyz[2,0],j.new_tensor([-.092,.122,-.770]))
    same(torch.linalg.det(rot),j.new_ones((3,24)))
    point=j[20:21]+j.new_tensor([.003,.007,-.011])
    mixed=lbs(point, .6*w[18:19]+.4*w[20:21],j,xyz,rot)
    def manual(k):
        return xyz[:,k]+(rot[:,k] @ (point-j[k]).T).squeeze(-1)
    same(mixed[:,0], .6*manual(18)+.4*manual(20))
    grad,=torch.autograd.grad(out[0,20,2]+mixed[1,0,2],pose)
    assert torch.isfinite(grad).all() and abs(float(grad[0,16,0])-.460)<1e-10
    result = dict(probe=PROBE_KIND,zero_pose=True,arm=True,root=True,blended=True,
                  shoulder_grad=float(grad[0,16,0]),template_tested=False)
    if model is not None:
        template = SMPLTemplate(model).to(device=device)
        theta = torch.zeros((2,24,3),device=device)
        theta[1,18,2] = -.6
        theta.requires_grad_()
        beta = torch.zeros((2,template.num_betas),device=device,requires_grad=True)
        V,J,R = template(theta,beta)
        torch.testing.assert_close(V[0],template.v_template,rtol=2e-5,atol=2e-5)
        assert (V[0]-V[1]).abs().max()>.01
        grads = torch.autograd.grad(V.square().mean(), (theta,beta))
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
        result.update(template_tested=True, vertices=V.shape[1])
    return result


if __name__=="__main__":
    import argparse
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cpu")
    options=parser.parse_args()
    print(json.dumps(self_test(options.device,options.model)))
