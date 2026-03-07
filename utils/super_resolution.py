"""Real-ESRGAN super-resolution wrapper."""

import numpy as np
from PIL import Image

# Patch: basicsr imports torchvision.transforms.functional_tensor which was
# removed in torchvision >= 0.18. Register a shim in sys.modules so that
# "from torchvision.transforms.functional_tensor import ..." works.
import sys
import torchvision.transforms.functional as _F
if "torchvision.transforms.functional_tensor" not in sys.modules:
    sys.modules["torchvision.transforms.functional_tensor"] = _F

# Lazy-load heavy dependencies to speed up startup
_upsampler = None


def _get_upsampler(scale: int = 4, gpu_id: int | None = None):
    """Initialize Real-ESRGAN upsampler (singleton, lazy-loaded)."""
    global _upsampler

    if _upsampler is not None and _upsampler.scale == scale:
        return _upsampler

    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    # Determine device
    if gpu_id is not None:
        device = torch.device(f"cuda:{gpu_id}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    half = device.type == "cuda"

    if scale == 4:
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4,
        )
        model_name = "RealESRGAN_x4plus"
    elif scale == 2:
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=2,
        )
        model_name = "RealESRGAN_x2plus"
    else:
        raise ValueError(f"Unsupported scale: {scale}. Use 2 or 4.")

    # x4plus was released in v0.1.0, x2plus in v0.2.1
    release_tag = "v0.1.0" if scale == 4 else "v0.2.1"
    model_url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/{release_tag}/{model_name}.pth"

    _upsampler = RealESRGANer(
        scale=scale,
        model_path=model_url,
        model=model,
        tile=512,
        tile_pad=10,
        pre_pad=0,
        half=half,
        device=device,
    )
    return _upsampler


# Max longest-side pixels for input images. Larger images are downscaled
# before super-resolution to keep processing time reasonable on T4 GPUs.
MAX_INPUT_LONG_SIDE = 1500


def upscale(image: Image.Image, scale: int = 4) -> Image.Image:
    """Upscale a PIL Image using Real-ESRGAN.

    Args:
        image: Input PIL Image (RGB).
        scale: Upscale factor (2 or 4).

    Returns:
        Upscaled PIL Image.
    """
    w, h = image.size
    long_side = max(w, h)
    if long_side > MAX_INPUT_LONG_SIDE:
        ratio = MAX_INPUT_LONG_SIDE / long_side
        new_w, new_h = int(w * ratio), int(h * ratio)
        print(f"Input {w}x{h} exceeds limit, downscaling to {new_w}x{new_h} before SR")
        image = image.resize((new_w, new_h), Image.LANCZOS)

    upsampler = _get_upsampler(scale=scale)
    img_np = np.array(image)

    # Real-ESRGAN expects BGR numpy array
    img_bgr = img_np[:, :, ::-1]
    output_bgr, _ = upsampler.enhance(img_bgr, outscale=scale)

    # Convert back to RGB PIL Image
    output_rgb = output_bgr[:, :, ::-1]
    return Image.fromarray(output_rgb)
