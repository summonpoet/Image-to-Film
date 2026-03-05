"""Download curated G'MIC Film Emulation LUTs from YahiaAngelo/Film-Luts.

Run this script to populate the luts/ directory with classic film stock LUTs.
On HuggingFace Spaces, this runs automatically on first startup.
"""

import os
import urllib.request
from pathlib import Path

LUTS_DIR = Path(__file__).parent / "luts"

# Curated selection of classic film stocks from YahiaAngelo/Film-Luts
# Repo: https://github.com/YahiaAngelo/Film-Luts
BASE_URL = "https://raw.githubusercontent.com/YahiaAngelo/Film-Luts/main/luts"

CURATED_LUTS = {
    # Color Negative - Classic
    "Kodak Portra 160": "negative_new/kodak_portra_160.cube",
    "Kodak Portra 400": "negative_new/kodak_portra_400.cube",
    "Kodak Portra 800": "negative_new/kodak_portra_800.cube",
    "Kodak Ektar 100": "negative_new/kodak_ektar_100.cube",
    "Kodak Gold 200": "negative_new/kodak_gold_200.cube",
    "Kodak Ultramax 400": "negative_new/kodak_ultramax_400.cube",
    "Kodak ColorPlus 200": "negative_new/kodak_colorplus_200.cube",
    # Color Negative - Fuji
    "Fuji Pro 160S": "negative_new/fuji_pro_160s.cube",
    "Fuji Pro 400H": "negative_new/fuji_pro_400h.cube",
    "Fuji Pro 800Z": "negative_new/fuji_pro_800z.cube",
    "Fuji Superia 400": "negative_new/fuji_superia_400.cube",
    "Fuji Superia 800": "negative_new/fuji_superia_800.cube",
    "Fuji Superia 1600": "negative_new/fuji_superia_1600.cube",
    # Slide Film
    "Kodak Ektachrome 100VS": "colorslide/kodak_ektachrome_100vs.cube",
    "Kodak Kodachrome 25": "colorslide/kodak_kodachrome_25.cube",
    "Kodak Kodachrome 64": "colorslide/kodak_kodachrome_64.cube",
    "Fuji Velvia 50": "colorslide/fuji_velvia_50.cube",
    "Fuji Provia 100F": "colorslide/fuji_provia_100f.cube",
    "Fuji Astia 100F": "colorslide/fuji_astia_100f.cube",
    # Black & White
    "Kodak Tri-X 400": "bw/kodak_tri-x_400.cube",
    "Kodak T-Max 400": "bw/kodak_t-max_400.cube",
    "Ilford HP5 Plus 400": "bw/ilford_hp5_plus_400.cube",
    "Ilford Delta 400": "bw/ilford_delta_400.cube",
    "Fuji Neopan 400": "bw/fuji_neopan_400.cube",
    "Fuji Neopan 1600": "bw/fuji_neopan_1600.cube",
    # Vintage / Old Negative
    "Kodak Kodacolor VR 200": "negative_old/kodak_kodacolor_vr_200.cube",
    "Agfa Vista 200": "negative_old/agfa_vista_200.cube",
    # Print Film
    "Kodak 2393": "print/kodak_2393.cube",
    "Fuji 3510": "print/fuji_3510.cube",
    # Fuji X-Trans III Simulations
    "Fuji Classic Chrome": "fujixtransiii/classic_chrome.cube",
    "Fuji Pro Neg Hi": "fujixtransiii/pro_neg_hi.cube",
    "Fuji Astia Soft": "fujixtransiii/astia_soft.cube",
    "Fuji Acros": "fujixtransiii/acros.cube",
}


def download_luts(force: bool = False) -> dict[str, str]:
    """Download curated LUT files.

    Args:
        force: Re-download even if files exist.

    Returns:
        Dict mapping LUT display name -> local file path.
    """
    LUTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    failed = []

    for display_name, rel_path in CURATED_LUTS.items():
        # Use display name (sanitized) as local filename
        safe_name = display_name.replace(" ", "_").replace("-", "_")
        local_path = LUTS_DIR / f"{safe_name}.cube"

        if local_path.exists() and not force:
            results[display_name] = str(local_path)
            continue

        url = f"{BASE_URL}/{rel_path}"
        try:
            urllib.request.urlretrieve(url, str(local_path))
            results[display_name] = str(local_path)
            print(f"  Downloaded: {display_name}")
        except Exception as e:
            failed.append((display_name, str(e)))
            print(f"  Failed: {display_name} - {e}")

    if failed:
        print(f"\n{len(failed)} LUTs failed to download. "
              "These may have different filenames in the repo.")
        print("You can manually add .cube files to the luts/ directory.")

    return results


if __name__ == "__main__":
    print("Downloading curated G'MIC Film Emulation LUTs...")
    results = download_luts()
    print(f"\nDone! {len(results)} LUTs available in {LUTS_DIR}")
