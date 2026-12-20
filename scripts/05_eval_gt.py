"""
(OPSIONAL) Evaluasi dengan ground truth: foto adegan dari tengah, lalu kamera digeser
ke kiri dan ke kanan (tanpa diputar). Render foto tengah seolah kamera digeser,
lalu bandingkan dengan foto asli.

Karena depth-nya relatif, besar pergeseran per satuan depth (skala) tidak diketahui:
    - skala DICARI di foto 'kiri' (grid search, PSNR maksimum)
    - lalu DIUJI di foto 'kanan' pakai skala yang sama (arah dibalik) -> adil
Pembanding: tanpa parallax (foto tengah apa adanya) dan geser global (semua layer sama).

Struktur data:
    data/gt/<adegan>/tengah.(png|jpg)
    data/gt/<adegan>/kiri.(png|jpg)     <- kamera digeser ke KIRI
    data/gt/<adegan>/kanan.(png|jpg)    <- kamera digeser ke KANAN

Pakai:
    python scripts/05_eval_gt.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from parallax import Config  # noqa: E402
from parallax.io_utils import GT_DIR, IMG_EXT, RES_DIR, load_rgb, save_rgb  # noqa: E402
from parallax.metrics import highlight_fill, psnr, ssim  # noqa: E402
from parallax.pipeline import prepare  # noqa: E402
from parallax.render import OpenCVRenderer, translate_transforms  # noqa: E402


def find(folder, stem):
    for p in folder.iterdir():
        if p.stem.lower() == stem and p.suffix.lower() in IMG_EXT:
            return p
    return None


def crop_border(a, m):
    """ buang tepi m piksel (tepi citra tergeser tidak punya isi di kedua foto) """
    return a[m:-m, m:-m] if m > 0 else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refine", nargs="+", default=["bilinear", "guided", "sharp"])
    ap.add_argument("--inpaint", default="telea", choices=["telea", "ns"])
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--max-shift", type=float, default=120, help="batas pencarian skala (px)")
    args = ap.parse_args()
    suffix = "" if args.inpaint == "telea" else f"_{args.inpaint}"  # telea = nama lama

    scenes = [d for d in sorted(GT_DIR.iterdir()) if d.is_dir()] if GT_DIR.exists() else []
    if not scenes:
        print("Tidak ada data di data/gt/<adegan>/{tengah,kiri,kanan}. Lihat README.")
        return
    rows = []
    for sc in scenes:
        paths = {s: find(sc, s) for s in ("tengah", "kiri", "kanan")}
        if None in paths.values():
            print(f"[skip] {sc.name}: butuh tengah, kiri, kanan")
            continue
        for ref in args.refine:
            cfg = Config(refine=ref, inpaint=args.inpaint, n_layers=args.layers)
            item = {"key": f"gt__{sc.name}", "domain": "gt", "path": paths["tengah"]}
            img, _, stack, _ = prepare(item, cfg)
            h, w = img.shape[:2]
            gts = {s: load_rgb(paths[s], cfg.max_side) for s in ("kiri", "kanan")}
            if any(g.shape != img.shape for g in gts.values()):
                print(f"[skip] {sc.name}: ukuran foto tidak sama")
                break
            ren = OpenCVRenderer(stack)
            m = int(args.max_shift) + 2
            # kamera geser ke kiri -> objek di citra bergeser ke KANAN (tanda +)
            best = (-np.inf, 0.0)
            for a in np.linspace(0, args.max_shift, 61):
                rgb, _, _ = ren.render(translate_transforms(stack["disp"], a))
                p = psnr(crop_border(rgb, m), crop_border(gts["kiri"], m))
                if p > best[0]:
                    best = (p, a)
            a = best[1]
            rgb, fill, _ = ren.render(translate_transforms(stack["disp"], -a))
            gt = gts["kanan"]
            # pembanding: geser global dengan pergeseran rata-rata
            glob = translate_transforms(np.full_like(stack["disp"], stack["disp"].mean()), -a)
            rgb_g, _, _ = ren.render(glob)
            rec = {"scene": sc.name, "refine": ref, "inpaint": args.inpaint, "scale_px": a,
                   "psnr_fit_kiri": best[0]}
            for name, im in (("parallax", rgb), ("tanpa_parallax", img), ("geser_global", rgb_g)):
                rec[f"psnr_{name}"] = psnr(crop_border(im, m), crop_border(gt, m))
                rec[f"ssim_{name}"] = ssim(crop_border(im, m), crop_border(gt, m))
            rows.append(rec)
            save_rgb(np.hstack([gt, rgb, highlight_fill(rgb, fill)]),
                     RES_DIR / "figures" / "gt" / f"{sc.name}_{ref}{suffix}.png")
            print(f"{sc.name} [{ref}] skala {a:.1f}px | PSNR kanan: parallax "
                  f"{rec['psnr_parallax']:.2f}, tanpa {rec['psnr_tanpa_parallax']:.2f}, "
                  f"global {rec['psnr_geser_global']:.2f}")
    if rows:
        df = pd.DataFrame(rows)
        out = RES_DIR / f"eval_gt{suffix}.csv"
        df.to_csv(out, index=False)
        print(f"\nDisimpan: {out}")


if __name__ == "__main__":
    main()
