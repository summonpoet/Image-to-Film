"""3D LUT film simulation using colour-science."""

from pathlib import Path

import colour
import numpy as np
from PIL import Image

# Directory containing .cube LUT files
LUTS_DIR = Path(__file__).parent.parent / "luts"


def list_available_luts() -> list[str]:
    """Return sorted list of available LUT names (without extension)."""
    if not LUTS_DIR.exists():
        return []
    luts = sorted(p.stem for p in LUTS_DIR.glob("*.cube"))
    return luts


def load_lut(name: str) -> colour.LUT3D:
    """Load a .cube LUT file by name.

    Args:
        name: LUT name (filename without .cube extension).

    Returns:
        colour.LUT3D object.
    """
    path = LUTS_DIR / f"{name}.cube"
    if not path.exists():
        raise FileNotFoundError(f"LUT not found: {path}")
    return colour.io.read_LUT(str(path))


def apply_lut(image: Image.Image, lut_name: str, intensity: float = 1.0) -> Image.Image:
    """Apply a 3D LUT to a PIL Image for film simulation.

    Args:
        image: Input PIL Image (RGB, 8-bit).
        lut_name: Name of the LUT file (without .cube extension).
        intensity: Blend factor 0.0 (original) to 1.0 (full LUT effect).

    Returns:
        PIL Image with LUT applied.
    """
    lut = load_lut(lut_name)

    # Convert to float [0, 1]
    img_array = np.array(image).astype(np.float32) / 255.0

    # Apply LUT
    img_lut = lut.apply(img_array)

    # Clamp values
    img_lut = np.clip(img_lut, 0.0, 1.0)

    # Blend with original based on intensity
    if intensity < 1.0:
        img_lut = img_array * (1.0 - intensity) + img_lut * intensity

    # Convert back to uint8
    result = (img_lut * 255.0).astype(np.uint8)
    return Image.fromarray(result)


def apply_lut_from_file(
    image: Image.Image, lut_path: str, intensity: float = 1.0
) -> Image.Image:
    """Apply a 3D LUT from an uploaded .cube file path.

    Args:
        image: Input PIL Image (RGB, 8-bit).
        lut_path: Path to the .cube LUT file.
        intensity: Blend factor 0.0 (original) to 1.0 (full LUT effect).

    Returns:
        PIL Image with LUT applied.
    """
    lut = colour.io.read_LUT(str(lut_path))

    img_array = np.array(image).astype(np.float32) / 255.0
    img_lut = lut.apply(img_array)
    img_lut = np.clip(img_lut, 0.0, 1.0)

    if intensity < 1.0:
        img_lut = img_array * (1.0 - intensity) + img_lut * intensity

    result = (img_lut * 255.0).astype(np.uint8)
    return Image.fromarray(result)
