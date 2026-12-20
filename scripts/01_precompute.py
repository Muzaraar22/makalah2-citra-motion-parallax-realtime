"""
Hitung depth + tumpukan layer untuk semua citra di data/images (hasil di-cache),
sekalian simpan pratinjau depth (bilinear vs guided) ke results/depth/.

Pakai:
    python scripts/01_precompute.py
    python scripts/01_precompute.py --only foto__meja --layers 24
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from parallax import Config  # noqa: E402
from parallax.depth import get_raw_depth  # noqa: E402
from parallax.io_utils import RES_DIR, depth_to_color, list_images, save_rgb  # noqa: E402
from parallax.metrics import depth_edges  # noqa: E402
from parallax.pipeline import prepare  # noqa: E402
from parallax.refine import refine_depth  # noqa: E402


def preview(img, raw, cfg):
    """
    Pratinjau: atas = asli | depth bilinear | guided | sharp,
               bawah = asli | tepi depth (merah) untuk bilinear | guided | sharp.

    INPUT:
        img - citra kerja RGB
        raw - depth mentah
        cfg - Config
    OUTPUT:
        grid - citra pratinjau RGB
    """
    ds = [refine_depth(raw, img, m, cfg.guided_r, cfg.guided_eps)
          for m in ("bilinear", "guided", "sharp")]
    over = []
    for d in ds:
        o = img.copy()
        o[depth_edges(d)] = (255, 0, 0)
        over.append(o)
    top = np.hstack([img] + [depth_to_color(d) for d in ds])
    return np.vstack([top, np.hstack([img, *over])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="kunci citra, mis. foto__meja")
    ap.add_argument("--refine", default="sharp", choices=["bilinear", "guided", "sharp"])
    ap.add_argument("--inpaint", default="telea", choices=["telea", "ns"])
    ap.add_argument("--layers", type=int, default=16)
    args = ap.parse_args()

    items = list_images(only=args.only)
    if not items:
        print("Tidak ada citra di data/images/<domain>/. Lihat README.")
        return
    print("Kunci citra (dipakai di skrip lain):")
    for it in items:
        print(f"  {it['key']}")
    print()
    for it in items:
        cfg = Config(refine=args.refine, inpaint=args.inpaint, n_layers=args.layers)
        img, _, _, _ = prepare(it, cfg)
        raw = get_raw_depth(it["key"], img, cfg.model_id)
        save_rgb(preview(img, raw, cfg), RES_DIR / "depth" / f"{it['key']}.png")
    print("\nSelesai. Pratinjau depth: results/depth/")


if __name__ == "__main__":
    main()
