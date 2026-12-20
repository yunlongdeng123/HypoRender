"""Experimental cutgate inference entry. Use the same arguments as fresh.py.

The two images remain independent grids. Only byte-identical patches within
one invocation share a projection. No activations survive to the next image.
Every cold process returns the original projection on its first invocation.
An exact full-tensor match is mandatory before subsequent calls can take the
fast path. Validate final decoded pixels independently with cold.py.
"""
import hashlib
import time
from pathlib import Path

import numpy as np


BLOCK = 512
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def same(torch, a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
            and torch.equal(a.contiguous().view(torch.uint8),
                            b.contiguous().view(torch.uint8)))


def compact(torch, x):
    # Compare every byte, including BF16 signed zero. A plain RGB threshold
    # or a hash could merge genuinely different edge patches. No disk cache.
    raw = x.detach().contiguous().view(torch.uint8).reshape(len(x), -1).cpu().numpy()
    keys = raw.view(np.dtype(("V", raw.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    first = torch.as_tensor(first, dtype=torch.long, device=x.device)
    inverse = torch.as_tensor(inverse.ravel(), dtype=torch.long, device=x.device)
    rows = x.index_select(0, first)
    if not same(torch, rows.index_select(0, inverse), x):
        raise RuntimeError("Patch byte round trip failed")
    return rows, first, inverse


def project(torch, conv, w, b, data, mode, reference=None):
    rows, first, inverse = data
    pieces = []
    for start in range(0, len(rows), BLOCK):
        chunk = rows[start:start + BLOCK]
        n = len(chunk)
        if n < BLOCK:
            chunk = torch.cat((chunk, chunk[:1].expand(BLOCK - n, -1, -1, -1, -1)))
        if mode == "packed":
            # With kernel=stride=(2,16,16), padding=0 and dilation=1, each
            # output depth slice sees precisely one independent input patch.
            c, t, h, width = chunk.shape[1:]
            packed = chunk.transpose(0, 1).contiguous().view(1, c, BLOCK*t, h, width)
            y = conv(packed, w, b).transpose(0, 2).contiguous()
        elif mode == "batch":
            y = conv(chunk.contiguous(), w, b)
        else:
            raise ValueError(mode)
        if tuple(y.shape) != (BLOCK, len(w), 1, 1, 1):
            raise RuntimeError("Unexpected Conv3d output shape")
        if reference is not None and not same(
                torch, y[:n], reference.index_select(0, first[start:start+n])):
            return None
        pieces.append(y[:n])
    return torch.cat(pieces).index_select(0, inverse)


class Checked:
    """One fixed CUDA engine per resident model, with fail-closed selection."""

    def __init__(self, torch, original):
        self.torch = torch
        self.original = original
        self.mode = self.signature = None

    def __call__(self, x, w, b, info):
        torch = self.torch
        signature = (x.device, x.dtype, tuple(x.shape), tuple(x.stride()),
                     w.device, w.dtype, tuple(w.shape), tuple(w.stride()),
                     None if b is None else (b.device, b.dtype, tuple(b.shape)),
                     torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic,
                     torch.are_deterministic_algorithms_enabled())
        if self.signature is None:
            self.signature = signature
        if self.signature != signature:
            self.mode = "original"
            info["patch_fallback"] = "changed_shape_dtype_or_backend"
        if self.mode == "original":
            return self.original(x, w, b)

        reference = None
        if self.mode is None:
            t = time.monotonic()
            reference = self.original(x, w, b)
            torch.cuda.synchronize(x.device)
            info.update(reference_check=True, original_projection_s=time.monotonic()-t)
        try:
            data = compact(torch, x)
            info.update(unique_patches=len(data[0]), patch_block=BLOCK,
                        padded_patches=((len(data[0])+BLOCK-1)//BLOCK)*BLOCK)
            if reference is None:
                return project(torch, self.original, w, b, data, self.mode)
            self.mode = "original"
            trials = info["patch_trials"] = {}
            for mode in ("packed", "batch"):
                t = time.monotonic()
                candidate = project(torch, self.original, w, b, data, mode, reference)
                equal = candidate is not None and same(torch, reference, candidate)
                torch.cuda.synchronize(x.device)
                duration = time.monotonic()-t
                trials[mode] = dict(exact=equal, seconds=duration)
                if equal and duration < info["original_projection_s"]:
                    self.mode = mode
                    break
            print("PATCH UNIQUE", self.mode, trials, len(data[0]), len(x), flush=True)
            return reference
        except RuntimeError as exc:
            # Discard this process's candidate on an unsupported kernel.
            # Never hide resource exhaustion or asynchronous CUDA failures.
            if isinstance(exc, torch.OutOfMemoryError) or "CUDA error" in str(exc):
                raise
            self.mode = "original"
            info["patch_fallback"] = str(exc)[:240]
            return reference if reference is not None else self.original(x, w, b)


def main():
    from fresh import Fresh, official

    class Unique(Fresh):
        def attach(self, pipe, cuda, torch):
            node = pipe.text_encoder.model.visual.patch_embed.proj
            # Capture native Conv3d before Projection installs its linear /
            # second-image experiment. Retain Fresh's grid and lifecycle checks.
            runner = Checked(torch, node._conv_forward)
            super().attach(pipe, cuda, torch)

            def forward(x, w, b):
                if (not x.is_cuda or x.dtype != torch.bfloat16 or w.dtype != x.dtype
                        or w.device != x.device or tuple(x.shape[1:]) != (3, 2, 16, 16)
                        or tuple(w.shape) != (1152, 3, 2, 16, 16)
                        or len(x) != sum(self.sizes) or min(self.sizes) <= 0):
                    raise ValueError("Unexpected Qwen visual patch projection")
                info = self.frame.stats
                info.update(mode="checked_unique_conv3d", patches=len(x),
                            script_sha256=SCRIPT_SHA, resident_sha256=self.original_sha,
                            reference_check=False)
                torch.cuda.synchronize(x.device)
                t = time.monotonic()
                result = runner(x, w, b, info)
                torch.cuda.synchronize(x.device)
                info.update(strategy=runner.mode, projection_s=time.monotonic()-t)
                return result

            self._wrap(node, "_conv_forward", forward)

    session = Unique()
    previous = official.denoise_residency
    official.denoise_residency = session.denoise_residency
    try:
        return official.main()
    finally:
        official.denoise_residency = previous
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
