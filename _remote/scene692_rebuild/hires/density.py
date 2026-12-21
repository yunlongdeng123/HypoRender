"""Deterministic scene-692 static Gaussian refinement for an isolated 5K continuation.

Call observe(screen.grad, radii) after the background backward pass, then step()
after Adam. Save density.state_dict(net) alongside net and optimizer state.
Restore density into a fresh Bank and its Adam BEFORE restoring those two states:
the Bank's seed buffers are nonpersistent and have to be expanded first.
No tensors or weights are modified on disk.
"""
import hashlib
import numpy as np
import torch
from torch import nn

SCHEMA = 'scene692.static.split.v1'
PARAMS = ('delta', 'tint', 'view_color', 'log_scale', 'orientation', 'logit')
SEEDS = ('initial', 'scale0', 'color0')
MOMENTS = ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq')
PERIOD, STOP, BATCH, CAP = 400, 3200, 10000, 80000
MIN_HITS = 4


def check(valid, text):
    if not valid:
        raise ValueError('density: ' + text)


def _seed_id(net):
    h = hashlib.sha256()
    for name in (*SEEDS, 'index'):
        v = getattr(net, name).detach().cpu().contiguous()
        h.update(str((name, tuple(v.shape), str(v.dtype))).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def _validate(net, n, dynamic):
    check(net.n == n and net.index.numel() == dynamic, 'wrong static/dynamic partition')
    for key in (*SEEDS, *PARAMS):
        x = getattr(net, key)
        check(len(x) == n + dynamic and x.device == net.delta.device, key + ' layout')


@torch.no_grad()
def _resize(net, opt, new_n, mapping, changed=None, replacements=None):
    """Map all scene rows, leaving the trailing rigid bank in order and actors intact."""
    n, device = net.n, net.delta.device
    check(isinstance(opt, torch.optim.Adam), 'expected Adam')
    check(mapping.shape == (new_n + len(net.index),) and mapping.device == device, 'mapping shape')
    check(new_n >= n and mapping.dtype == torch.long, 'mapping')
    # Resolve the exact parameter slots first, including the group shared with sky.
    slots = {}
    for name in PARAMS:
        p = getattr(net, name)
        found = [(g, i) for g in opt.param_groups for i, t in enumerate(g['params']) if t is p]
        check(len(found) == 1, name + ' optimizer binding')
        slots[name] = found[0]
        for k, value in opt.state.get(p, {}).items():
            if k == 'step':
                check(not torch.is_tensor(value) or value.numel() == 1, name + ' step')
            else:
                check(k in MOMENTS and value.shape == p.shape and value.device == device, name + ' moments')
    if new_n == n:
        return
    # Rebind one tensor at a time to limit temporary memory. PyTorch retains
    # registration of these nonpersistent buffers on assignment.
    for key in SEEDS:
        setattr(net, key, getattr(net, key).index_select(0, mapping))
    for name in PARAMS:
        p = getattr(net, name)
        q = nn.Parameter(p.detach().index_select(0, mapping), requires_grad=p.requires_grad)
        rewrite = replacements is not None and name in replacements
        if rewrite:
            q.index_copy_(0, changed, replacements[name])
        if p in opt.state:
            state = dict(opt.state.pop(p))
            for k in MOMENTS:
                if k in state:
                    state[k] = state[k].index_select(0, mapping)
                    if rewrite:
                        # New centres, scales and opacities have new coordinates.
                        # Their old gradients cannot be used as Adam history.
                        state[k].index_fill_(0, changed, 0.)
            # Preserve the original scalar step with its placement (normally CPU).
            opt.state[q] = state
        group, i = slots[name]
        group['params'][i] = q
        setattr(net, name, q)
    net.n = new_n


@torch.no_grad()
def _children(net, ranked, broad, limit):
    """Calculate symmetric children along the rotated longest covariance axis.

    The mixture preserves the parent's mean and covariance. Compact points use
    a small separation to avoid exact clone symmetry. Both inherit half the
    optical thickness (identical transmittance in the coincident limit).
    """
    device = net.delta.device
    ids = torch.as_tensor(ranked, dtype=torch.long, device=device)
    is_split = torch.as_tensor(broad, dtype=torch.bool, device=device)
    base = net.scale0[ids]
    log = net.log_scale[ids].clamp(-1.8, 1.45)
    longest, axis = log.max(1)
    sig = base.flatten() * longest.exp()
    q = net.orientation[ids]
    norm = q.norm(dim=1)
    q = q / norm.clamp_min(1.e-8)[:, None]
    # Quaternion order w,x,y,z used by the 065/692 renderer.
    e = torch.nn.functional.one_hot(axis, num_classes=3).to(q.dtype)
    t = 2 * torch.cross(q[:, 1:], e, dim=1)
    direction = e + q[:, :1]*t + torch.cross(q[:, 1:], t, dim=1)
    # Respect the base Bank's tanh displacement box and min/max scale.
    u = net.delta[ids].tanh()
    scale = (base*1.8).clamp(.035, .18)
    unit = direction * sig[:, None] / scale
    room = ((.9999-u.abs())/unit.abs().clamp_min(1.e-8)).amin(1)
    sigma_room = (1.-(-2*(longest+1.8)).exp()).clamp_min(0.).sqrt()
    beta = torch.minimum(room, .999*sigma_room)
    beta = torch.minimum(beta, torch.where(is_split, .50, .125))
    ok = (norm > 1.e-6) & (sig > 0) & (beta >= torch.where(is_split, .22, .06))
    # Preserve the CPU stable rank, even in ties at the batch boundary.
    take = torch.nonzero(ok, as_tuple=True)[0][:limit]
    ids, beta, e = ids[take], beta[take, None], e[take]
    shifts = unit[take]*beta
    delta = torch.cat((u[take]-shifts, u[take]+shifts)).atanh()
    log_scale = (log[take]+e*(.5*torch.log1p(-beta.square()))).clamp(-1.8, 1.45)
    # Stable even for saturated logits: log(expm1(softplus(logit)/2)).
    optical = torch.nn.functional.softplus(net.logit[ids])*.5
    logit = optical + torch.log(-torch.expm1(-optical))
    repl = dict(delta=delta, log_scale=log_scale.repeat(2,1), logit=logit.repeat(2,1))
    for key, val in repl.items():
        check(torch.isfinite(val).all().item(), 'nonfinite child '+key)
    return ids, int(is_split[take].sum().item()), repl


class Density:
    def __init__(self, net, enabled=True):
        self.enabled = bool(enabled)
        self.base = self.n = int(net.n)
        self.dynamic = int(net.index.numel())
        _validate(net, self.n, self.dynamic)
        self.seed_id = _seed_id(net)
        # Source seed indices of added static rows; the original rows never move.
        self.extra = torch.empty(0, dtype=torch.long, device=net.delta.device)
        self.last = 0
        self._clear()

    def _clear(self):
        self.stats = torch.zeros((3, self.n if self.enabled else 0), device=self.extra.device,
                                 dtype=torch.float32)

    @torch.no_grad()
    def observe(self, grad, radii):
        if grad is None:
            if not self.enabled:
                return
            raise ValueError('density: no means2D gradient')
        check(grad.ndim == 2 and grad.shape[1] >= 2 and len(grad) >= self.n and
              radii.numel() == len(grad) and grad.device == radii.device == self.extra.device,
              'expected uncompressed screen gradients and matching radii')
        radii = radii.reshape(-1)
        if not (torch.isfinite(grad).all() & torch.isfinite(radii).all()).item():
            raise FloatingPointError('nonfinite means2D gradients or radii')
        if not self.enabled or self.last >= STOP:
            return
        radius = radii[:self.n].float()
        magnitude = grad[:self.n, :2].float().norm(dim=1)
        live = radius > 0
        self.stats[0].add_(torch.where(live, magnitude, 0.))
        self.stats[1].add_(live)
        self.stats[2].add_(radius.clamp_min(0.))

    @torch.no_grad()
    def step(self, net, opt, step):
        step = int(step)
        if step > 35000:
            step -= 35000
        check(step == self.last+1 and step <= 5000, 'relative step must be consecutive')
        self.last = step
        if not self.enabled or step > STOP or step % PERIOD:
            return None
        _validate(net, self.n, self.dynamic)
        stats = self.stats.cpu().numpy()
        check(np.isfinite(stats).all(), 'invalid statistics')
        summed, count, radius = stats
        valid = (count >= MIN_HITS) & (summed > 0)
        mean_radius = radius / np.maximum(count, 1.)
        valid &= (mean_radius >= 2.) & (mean_radius <= 160.)
        valid &= net.logit.detach()[:self.n, 0].sigmoid().cpu().numpy() >= .04
        score = summed / np.sqrt(np.maximum(count, 1.))
        eligible = np.flatnonzero(valid)
        order = eligible[np.argsort(-score[eligible], kind='stable')]
        # Limit temporary tensors if a camera sees almost the entire cloud.
        limit = min(BATCH, self.base+CAP-self.n)
        considered = split = 0
        remaining = limit
        blocks, pieces = [], {}
        while remaining and considered < len(order):
            top = order[considered:considered+4*BATCH]
            considered += len(top)
            chosen, nsplit, values = _children(net, top, mean_radius[top] >= 5., remaining)
            if not len(chosen):
                continue
            remaining -= len(chosen)
            split += nsplit
            blocks.append(chosen)
            for k,v in values.items():
                pieces.setdefault(k, []).append(v.view(2,len(chosen),-1))
        old, add = self.n, limit-remaining
        if add:
            ids = torch.cat(blocks)
            repl = {k:torch.cat(v,dim=1).reshape(2*add,-1) for k,v in pieces.items()}
            all_ids = torch.arange(self.n+self.dynamic, device=net.delta.device)
            mapping = torch.cat([all_ids[:old], ids, all_ids[old:]])
            changed = torch.cat([ids, all_ids[:add]+old])
            ancestry = torch.cat([all_ids[:self.base], self.extra])
            new_extra = torch.cat([self.extra, ancestry.index_select(0, ids)])
            _resize(net, opt, old+add, mapping, changed, repl)
            self.extra = new_extra
            self.n = old + add
            _validate(net, self.n, self.dynamic)
        self._clear()
        return dict(step=step, static_before=old, static_after=self.n, added=add, split=split,
                    clone=add-split, eligible=len(eligible), considered=considered,
                    dynamic=self.dynamic, cap=self.base+CAP)

    def state_dict(self, net):
        _validate(net, self.n, self.dynamic)
        return dict(schema=SCHEMA, enabled=self.enabled, base=self.base, n=self.n, dynamic=self.dynamic,
                    seed_id=self.seed_id, last=self.last, stats=self.stats.detach().to('cpu',copy=True),
                    extra=self.extra.detach().to('cpu',copy=True))

    @torch.no_grad()
    def load_state_dict(self, state, net, opt):
        check(state['schema'] == SCHEMA and self.seed_id == state['seed_id'] and
              self.enabled == state['enabled'] and self.base == state['base'] and
              self.dynamic == state['dynamic'] and self.n == self.base and self.last == 0,
              'resume into matching fresh Bank only')
        _validate(net, self.base, self.dynamic)
        n, last = state['n'], state['last']
        check(0 <= last <= 5000 and self.base <= n <= self.base + min(CAP,(last//PERIOD)*BATCH) and
              (self.enabled or n == self.base), 'count/step mismatch')
        extra, stats = state['extra'], state['stats']
        check(extra.dtype == torch.long and tuple(extra.shape) == (n-self.base,) and
              ((extra >= 0) & (extra < self.base)).all().item(), 'invalid seed lineage')
        check(stats.shape == (3,n if self.enabled else 0) and stats.dtype == torch.float32 and
              (torch.isfinite(stats) & (stats >= 0)).all().item(), 'invalid accumulated statistics')
        device = net.delta.device
        self.extra = extra.detach().to(device,copy=True)
        self.stats = stats.detach().to(device,copy=True)
        all_ids = torch.arange(self.base+self.dynamic,device=device)
        mapping = torch.cat([all_ids[:self.base], self.extra, all_ids[self.base:]])
        _resize(net, opt, n, mapping)
        self.n, self.last = n, last
        _validate(net, self.n, self.dynamic)
