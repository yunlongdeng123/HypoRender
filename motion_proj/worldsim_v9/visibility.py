"""独立静态编辑差值经原生联合 alpha*T 可见权重传递；RGB 使用 [0,1]。

W 是联合光栅化的可见贡献和，alpha 是独立层透明度，两者不能互换。
"""
import numpy as np
from PIL import Image

def display(rgb):
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)

def aligned_delta(edited, model_input, size):
    if edited.shape != model_input.shape:
        raise ValueError("Model input and edited output must share a pixel grid")
    height, width = edited.shape[:2]
    if width * size[1] != height * size[0]:
        raise ValueError("The edit must cover the full original frame with the same aspect ratio")
    delta = (edited.astype(np.float32) - model_input) / 255
    if (width, height) == size:
        return delta
    # Signed float channels preserve differences without a second quantization.
    return np.stack([
        np.asarray(Image.fromarray(channel).resize(size, Image.Resampling.BOX))
        for channel in delta.transpose(2, 0, 1)
    ], axis=-1)

def transfer(joint, weight, alpha, delta):
    if np.any((alpha == 0) & (weight != 0)):
        raise ValueError("Joint static weight on a ray with zero independent opacity")
    fraction = np.divide(weight, alpha, out=np.zeros_like(weight), where=alpha > 0)
    return joint + fraction[:, :, None] * delta
