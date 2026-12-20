"""
Evaluasi offline TANPA ground truth, untuk semua citra x konfigurasi:
    - keselarasan tepi depth vs tepi citra (bilinear vs guided)
    - luas area hasil inpainting yang terlihat (%) di tiap posisi kepala
    - pergeseran piksel bidang terdekat vs terjauh (bukti parallax, analitik)
    - waktu render per frame (renderer yang dipilih)
    - waktu precompute (layer + inpainting)
Gambar untuk makalah: strip kiri | tengah | kanan + garis bantu, dan versi area inpainting.

Output:
    results/eval_offline.csv, results/eval_ringkasan.csv
    results/figures/<kunci>/strip_<konfigurasi>.png, fill_<konfigurasi>.png

Pakai:
    python scripts/03_eval_offline.py
    python scripts/03_eval_offline.py --refine guided --inpaint telea ns --layers 8 16 32
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from parallax import Config  # noqa: E402
from parallax.io_utils import RES_DIR, list_images, save_rgb  # noqa: E402
from parallax.metrics import edge_alignment, guide_lines, highlight_fill  # noqa: E402
from parallax.pipeline import prepare  # noqa: E402
from parallax.render import head_transforms, make_renderer  # noqa: E402

E0 = 60.0  # jarak mata acuan ke layar (cm)


def time_render(ren, stack, cfg, w, n=30):
    """
    INPUT:
        ren   - renderer
        stack - tumpukan layer
        cfg   - Config
        w     - lebar citra
        n     - jumlah frame yang diukur
    OUTPUT:
        ms    - rata-rata waktu render per frame (ms), posisi kepala bergerak
    """
    xs = np.linspace(-8, 8, n)
    ren.render(head_transforms(stack["disp"], (0, 0, E0), E0, cfg, w))  # pemanasan
    t0 = time.time()
    for x in xs:
        ren.render(head_transforms(stack["disp"], (x, 0, E0), E0, cfg, w))
    return (time.time() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--refine", nargs="+", default=["bilinear", "guided", "sharp"])
    ap.add_argument("--inpaint", nargs="+", default=["telea", "ns"])
    ap.add_argument("--layers", type=int, nargs="+", default=[16])
    ap.add_argument("--offsets", type=float, nargs="+", default=[-8, -4, 0, 4, 8],
                    help="posisi kepala horizontal (cm); di luar margin_cm (8) tepi mulai kosong")
    ap.add_argument("--renderer", default="auto", choices=["auto", "torch", "opencv"])
    ap.add_argument("--name", default="eval_offline",
                    help="nama CSV hasil, mis. eval_ablasiK (ringkasan: <name>_ringkasan.csv)")
    ap.add_argument("--domains", nargs="+", default=None, help="batasi domain, mis. foto game")
    args = ap.parse_args()

    items = list_images(domains=args.domains, only=args.only)
    if not items:
        print("Tidak ada citra. Lihat README.")
        return
    rows = []
    for it, ref, inp, k in itertools.product(items, args.refine, args.inpaint, args.layers):
        cfg = Config(refine=ref, inpaint=inp, n_layers=k)
        img, d01, stack, info = prepare(it, cfg)
        h, w = img.shape[:2]
        ren = make_renderer(stack, args.renderer)
        edge = edge_alignment(img, d01)
        ms = time_render(ren, stack, cfg, w)
        fig_dir = RES_DIR / "figures" / it["key"]

        views, fills = {}, {}
        for x in args.offsets:
            tf = head_transforms(stack["disp"], (x, 0, E0), E0, cfg, w)
            rgb, fill, hole = ren.render(tf)
            views[x], fills[x] = rgb, fill
            present = stack["alpha"].reshape(len(stack["disp"]), -1).any(1)
            txs = tf[present, 1]
            rows.append({
                "image": it["key"], "domain": it["domain"], "refine": ref, "inpaint": inp,
                "layers": k, "head_x_cm": x, "fill_visible_pct": 100 * fill.mean(),
                "hole_pct": 100 * hole.mean(),
                "shift_near_px": float(txs[-1]), "shift_far_px": float(txs[0]),
                "render_ms": ms, "fps_render": 1000 / ms, "layers_s": info["layers_s"],
                "width": w, "height": h, "renderer": type(ren).__name__, **edge,
            })

        # strip kiri | tengah | kanan dengan garis bantu yang sama
        left, right = min(args.offsets), max(args.offsets)
        lines = [w * f for f in (0.25, 0.5, 0.75)]
        strip = np.hstack([guide_lines(views[v], lines) for v in (left, 0.0, right)
                           if v in views])
        save_rgb(strip, fig_dir / f"strip_{cfg.tag()}.png")
        fstrip = np.hstack([highlight_fill(views[v], fills[v]) for v in (left, right)])
        save_rgb(fstrip, fig_dir / f"fill_{cfg.tag()}.png")
        print(f"  render {ms:.1f} ms ({1000 / ms:.0f} FPS) | inpaint terlihat di x={right:+.0f} cm: "
              f"{100 * fills[right].mean():.1f}% | edge precision {edge['edge_precision']:.2f}")

    df = pd.DataFrame(rows)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES_DIR / f"{args.name}.csv", index=False)
    edge_x = max(args.offsets)
    ring = (df[df["head_x_cm"] == edge_x]
            .groupby(["domain", "refine", "inpaint", "layers"])
            .agg(n_citra=("image", "nunique"), fill_visible_pct=("fill_visible_pct", "mean"),
                 hole_pct=("hole_pct", "mean"), edge_precision=("edge_precision", "mean"), edge_f1=("edge_f1", "mean"),
                 render_ms=("render_ms", "mean"), layers_s=("layers_s", "mean"))
            .reset_index())
    # nama default tetap eval_ringkasan.csv (dipakai di README)
    ring_name = "eval_ringkasan" if args.name == "eval_offline" else f"{args.name}_ringkasan"
    ring.to_csv(RES_DIR / f"{ring_name}.csv", index=False)
    print(f"\nRingkasan (kepala di x = {edge_x:+.0f} cm):")
    print(ring.round(3).to_string(index=False))
    print(f"\nDetail: {RES_DIR / (args.name + '.csv')}\nGambar: {RES_DIR / 'figures'}")


if __name__ == "__main__":
    main()
