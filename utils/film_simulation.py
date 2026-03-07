"""3D LUT film simulation — fast vectorised NumPy implementation."""

from pathlib import Path

import numpy as np
from PIL import Image

# Directory containing .cube LUT files
LUTS_DIR = Path(__file__).parent.parent / "luts"

# Cache parsed LUT tables to avoid re-reading from disk
_lut_cache: dict[str, np.ndarray] = {}


def list_available_luts() -> list[str]:
    """Return sorted list of available LUT names (without extension)."""
    if not LUTS_DIR.exists():
        return []
    luts = sorted(p.stem for p in LUTS_DIR.glob("*.cube"))
    return luts


def _parse_cube_file(path: str | Path) -> np.ndarray:
    """Parse a .cube LUT file and return the 3D table as (N, N, N, 3) float32."""
    size = None
    data_lines: list[list[float]] = []

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.upper().startswith("LUT_3D_SIZE"):
                size = int(line.split()[-1])
                continue
            if line.upper().startswith(("TITLE", "DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_SIZE")):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    data_lines.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue

    if size is None:
        size = round(len(data_lines) ** (1.0 / 3.0))

    table = np.array(data_lines, dtype=np.float32).reshape(size, size, size, 3)
    return table


def _load_lut_table(path: str | Path) -> np.ndarray:
    """Load and cache a .cube LUT table."""
    key = str(path)
    if key not in _lut_cache:
        _lut_cache[key] = _parse_cube_file(path)
    return _lut_cache[key]


def _trilinear_chunk(flat: np.ndarray, table: np.ndarray, max_idx: int) -> np.ndarray:
    """Trilinear interpolation for a flat (N, 3) chunk."""
    coords = flat * max_idx
    lo = np.floor(coords).astype(np.int32)
    np.clip(lo, 0, max_idx - 1, out=lo)
    hi = lo + 1
    frac = coords - lo.astype(np.float32)

    r0, g0, b0 = lo[:, 0], lo[:, 1], lo[:, 2]
    r1, g1, b1 = hi[:, 0], hi[:, 1], hi[:, 2]
    fr = frac[:, 0:1]
    fg = frac[:, 1:2]
    fb = frac[:, 2:3]

    return (
        table[r0, g0, b0] * (1 - fr) * (1 - fg) * (1 - fb)
        + table[r0, g0, b1] * (1 - fr) * (1 - fg) * fb
        + table[r0, g1, b0] * (1 - fr) * fg * (1 - fb)
        + table[r0, g1, b1] * (1 - fr) * fg * fb
        + table[r1, g0, b0] * fr * (1 - fg) * (1 - fb)
        + table[r1, g0, b1] * fr * (1 - fg) * fb
        + table[r1, g1, b0] * fr * fg * (1 - fb)
        + table[r1, g1, b1] * fr * fg * fb
    )


# Process LUT in chunks of 1M pixels to cap peak memory at ~100 MB
_CHUNK_SIZE = 1_000_000


def _apply_lut_fast(img_array: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Apply 3D LUT using vectorised trilinear interpolation (chunked).

    Args:
        img_array: (H, W, 3) float32 in [0, 1].
        table: (N, N, N, 3) float32 LUT table.

    Returns:
        (H, W, 3) float32 result in [0, 1].
    """
    n = table.shape[0]
    max_idx = n - 1
    h, w, _ = img_array.shape
    flat = img_array.reshape(-1, 3)
    total = flat.shape[0]

    out = np.empty_like(flat)
    for start in range(0, total, _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, total)
        out[start:end] = _trilinear_chunk(flat[start:end], table, max_idx)

    return np.clip(out.reshape(h, w, 3), 0.0, 1.0)


def apply_lut(image: Image.Image, lut_name: str, intensity: float = 1.0) -> Image.Image:
    """Apply a 3D LUT to a PIL Image for film simulation.

    Args:
        image: Input PIL Image (RGB, 8-bit).
        lut_name: Name of the LUT file (without .cube extension).
        intensity: Blend factor 0.0 (original) to 1.0 (full LUT effect).

    Returns:
        PIL Image with LUT applied.
    """
    path = LUTS_DIR / f"{lut_name}.cube"
    if not path.exists():
        raise FileNotFoundError(f"LUT not found: {path}")
    table = _load_lut_table(path)

    img_array = np.array(image).astype(np.float32) / 255.0
    img_lut = _apply_lut_fast(img_array, table)

    if intensity < 1.0:
        img_lut = img_array * (1.0 - intensity) + img_lut * intensity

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
    table = _load_lut_table(lut_path)

    img_array = np.array(image).astype(np.float32) / 255.0
    img_lut = _apply_lut_fast(img_array, table)

    if intensity < 1.0:
        img_lut = img_array * (1.0 - intensity) + img_lut * intensity

    result = (img_lut * 255.0).astype(np.uint8)
    return Image.fromarray(result)
