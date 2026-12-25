"""ViewCrafter-16 single-clip diffusion teacher. No scene or DUSt3R dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

D = Path(os.environ.get("VC16_ENV", "/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225/teacher_env"))
V = D / "vendor"
CONFIG = V / "configs/inference_pvd_1024.yaml"
REV = "97cdb8634b28708cbd50912d57c52f23c5ffbf09"
WEIGHT_REV = "c89ced4a6d256429d7ab7a5907c838160388266f"
SHA = "d6f46e70d0297e510352d899a280dd7d805261dd6fdd5305306dec2149a76753"
NAMES = [f"{k:03d}.png" for k in range(16)]
sys.path[:0] = [str(V), str(D / "deps")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=str(D / "hf"),
                  TORCH_HOME=str(D / "torch"), XDG_CACHE_HOME=str(D / "cache"))
import numpy as np
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spatial_attention(self, x, context=None, mask=None):
    """Same query, text and image branches as vendor efficient_forward, via PyTorch SDPA."""
    if mask is not None or self.relative_position:
        raise ValueError("Unsupported spatial attention mode")
    def split(t):
        return t.reshape(t.shape[0], t.shape[1], self.heads, self.dim_head).transpose(1, 2)
    q = split(self.to_q(x))
    def attended(k, v):
        out = F.scaled_dot_product_attention(q, split(k), split(v), dropout_p=0.)
        return out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
    tokens = x if context is None else context[:, :self.text_context_len]
    result = attended(self.to_k(tokens), self.to_v(tokens))
    if self.image_cross_attention and context is not None:
        img = context[:, self.text_context_len:]
        scale = self.image_cross_attention_scale
        if self.image_cross_attention_scale_learnable:
            scale = scale * (torch.tanh(self.alpha) + 1)
        result = result + scale * attended(self.to_k_ip(img), self.to_v_ip(img))
    return self.to_out(result)


def build():
    import open_clip
    from omegaconf import OmegaConf
    from utils.diffusion_utils import instantiate_from_config
    import lvdm.modules.attention as attn

    create = open_clip.create_model_and_transforms
    register = nn.Module.register_parameter

    def empty_parameter(module, key, p):
        if p is not None:
            p = nn.Parameter(p.detach().to("meta"), requires_grad=p.requires_grad)
        register(module, key, p)

    def clip_topology(*args, **kwargs):
        # Official model.ckpt already carries both CLIP towers. Preserve CPU buffers.
        kwargs["pretrained"] = None
        with patch.object(nn.Module, "to", lambda obj, *a, **kw: obj):
            return create(*args, **kwargs)

    config = OmegaConf.load(CONFIG).model
    config.params.unet_config.params.use_checkpoint = False
    with patch.object(nn.Module, "register_parameter", empty_parameter), \
         patch.object(open_clip, "create_model_and_transforms", clip_topology), \
         patch.object(attn.CrossAttention, "efficient_forward", spatial_attention), \
         patch.object(attn, "XFORMERS_IS_AVAILBLE", True):
        model = instantiate_from_config(config)
    count = sum(getattr(m.forward, "__func__", None) is spatial_attention for m in model.modules())
    if not count:
        raise RuntimeError("Missing spatial attention")
    model.perframe_ae = True
    return model.eval().requires_grad_(False), count


def bind(model, path):
    if path.stat().st_size != 10437386879 or sha(path) != SHA:
        raise ValueError("Wrong checkpoint digest or length")
    state = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    else:
        state = {k[16:]: v for k, v in state["module"].items()}
    model.load_state_dict(state, strict=True, assign=True)
    if any(p.is_meta for p in list(model.parameters()) + list(model.buffers())):
        raise ValueError("Uninitialized tensor")
    return len(state)


def read_inputs(folder):
    if sorted(p.name for p in folder.glob("*.png")) != NAMES:
        raise ValueError("Expected 000.png to 015.png inclusive")
    frames, file_hash = [], {}
    for name in NAMES:
        p = folder / name
        with Image.open(p) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (1024, 576):
                raise ValueError(f"Wrong format for {name}, expected RGB PNG 1024x576")
            frames.append(np.array(image))
        file_hash[name] = sha(p)
    return torch.from_numpy(np.stack(frames)), file_hash


def verify_math():
    from lvdm.modules.attention import CrossAttention
    max_error = 0.
    with torch.no_grad():
        layer = CrossAttention(query_dim=32, heads=2, dim_head=16, image_cross_attention=True,
                               image_cross_attention_scale_learnable=True, text_context_len=5).eval()
        x = torch.randn(2, 12, 32)
        for ctx in (None, torch.randn(2, 9, 32)):
            ref = CrossAttention.forward(layer, x, ctx)
            out = spatial_attention(layer, x, ctx)
            torch.testing.assert_close(ref, out, rtol=1e-5, atol=1e-6)
            max_error = max(max_error, (ref - out).abs().max().item())
    return max_error


def infer(model, rgb, args, receipt):
    from utils.diffusion_utils import image_guided_synthesis
    from pytorch_lightning import seed_everything
    seed_everything(args.seed)
    torch.cuda.reset_peak_memory_stats()
    model.to("cuda")
    model.cond_stage_model.device = "cuda"
    videos = (rgb.to("cuda", torch.float32).div_(255).mul_(2).sub_(1)
              .permute(3, 0, 1, 2).unsqueeze(0))
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad(), torch.cuda.amp.autocast():
        samples = image_guided_synthesis(model, [args.prompt], videos, [1, 4, 16, 72, 128],
                                         n_samples=1, ddim_steps=args.steps, ddim_eta=1.,
                                         unconditional_guidance_scale=7.5, cfg_img=None, fs=10,
                                         text_input=True, multiple_cond_cfg=False,
                                         timestep_spacing="uniform_trailing", guidance_rescale=.7,
                                         condition_index=[0])
    if samples.shape != (1, 1, 3, 16, 576, 1024) or not torch.isfinite(samples).all():
        raise ValueError("Malformed or non-finite diffusion result")
    batch = samples[0, 0].permute(1, 2, 3, 0).float().clamp(-1, 1).add_(1).mul_(127.5).round_()
    frames = batch.byte().cpu().numpy()
    receipt.update(sampling_seconds=time.perf_counter() - start,
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   device=torch.cuda.get_device_name(), output_png_sha256={})
    for name, frame in zip(NAMES, frames):
        path = args.output / name
        Image.fromarray(frame, mode="RGB").save(path)
        with Image.open(path) as check:
            np.testing.assert_array_equal(np.array(check), frame)
        receipt["output_png_sha256"][name] = sha(path)
    receipt.update(status="inference_complete", gpu_forward=True)


@torch.no_grad()
def cpu_probe(model):
    """Verify both encoders, VAE and a spatially reduced U-Net pass, without DDIM."""
    result = {}
    model.cond_stage_model.device = "cpu"
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            for block in tensor.view(-1).split(1024 ** 2):
                if not torch.isfinite(block).all():
                    raise ValueError(f"Non-finite state {name}")
    result["finite_state_count"] = len(model.state_dict())
    text = model.get_learned_conditioning(["Rotating view of a scene"])
    image = model.image_proj_model(model.embedder(torch.zeros(1, 3, 576, 1024)))
    cond = torch.cat([text, image], dim=1)
    encoded = model.encode_first_stage(torch.zeros(1, 3, 64, 64))
    decoded = model.decode_first_stage(encoded.unsqueeze(2))
    x = encoded.unsqueeze(2).repeat(1, 2, 16, 1, 1)
    eps = model.model.diffusion_model(x, torch.tensor([500]), context=cond, fs=torch.tensor([10]))
    for key, t in dict(text=text, image=image, encoded=encoded, decoded=decoded, unet=eps).items():
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite {key}")
        result[key] = list(t.shape)
    if eps.shape != (1, 4, 16, 8, 8):
        raise ValueError("Unexpected U-Net output shape")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=D / "model.ckpt")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--prompt", default="Rotating view of a scene")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--verify", action="store_true", help="Strict CPU load only, optional --input")
    flags.add_argument("--dry-run", action="store_true", help="CPU model structure and attention test only")
    parser.add_argument("--probe", action="store_true", help="With --verify, check finite weights and small CPU pass")
    args = parser.parse_args()
    if args.probe and not args.verify:
        parser.error("--probe requires --verify")
    actually_infer = not args.dry_run and not args.verify
    if not (2 <= args.steps <= 1000) or not (0 <= args.seed < 2**32):
        parser.error("Use 2..1000 steps and 32-bit unsigned seed")
    if actually_infer and (not args.input or not args.output or not torch.cuda.is_available()):
        parser.error("Inference requires --input, --output and CUDA")
    if args.output and args.output.exists():
        parser.error("Output already exists")
    tic = time.perf_counter()
    rev = subprocess.check_output(["git", "-C", str(V), "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.check_output(["git", "-C", str(V), "status", "--porcelain", "--untracked-files=no"]):
        raise RuntimeError("Vendor checkout changed")
    torch.manual_seed(123)
    receipt = dict(model="Drexubery/ViewCrafter_16", vendor_revision=rev, checkpoint_revision=WEIGHT_REV,
                   runner_sha256=sha(__file__), config_sha256=sha(CONFIG), torch=torch.__version__,
                   dimensions=[16, 576, 1024, 3], attention="torch_sdpa_spatial", seed=args.seed,
                   first_image=0, frame_stride=10, cfg=7.5, guidance_rescale=.7, eta=1.,
                   perframe_ae=True, ddim_steps=args.steps, prompt=args.prompt, gpu_forward=False,
                   status="architecture_only", sdpa_cpu_max_error=verify_math())
    if args.input:
        rgb, receipt["input_png_sha256"] = read_inputs(args.input)
    model, receipt["spatial_sdpa_count"] = build()
    receipt["parameters"] = sum(p.numel() for p in model.parameters())
    receipt["state_count"] = len(model.state_dict())
    if not args.dry_run:
        receipt["loaded_state_count"] = bind(model, args.checkpoint)
        receipt.update(checkpoint_sha256=SHA, strict_load=True, status="strict_load_complete")
    if args.probe:
        receipt["reduced_cpu_pass"] = cpu_probe(model)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    if actually_infer:
        infer(model, rgb, args, receipt)
    receipt.update(total_seconds=time.perf_counter() - tic)
    serialized = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.output:
        (args.output / "receipt.json").write_text(serialized)
    print(serialized)


if __name__ == "__main__":
    main()

