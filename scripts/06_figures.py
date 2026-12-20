"""
Gambar & video untuk makalah (offline, tanpa webcam). Pakai layer dari cache (jalankan 01/03 dulu).

    strip  - asli | depth | kiri | tengah | kanan (+ garis bantu)            -> fig_strip.png
    grid   - 9 posisi kepala (x = -8/0/+8 cm, y = +4/0/-4 cm) + asli          -> fig_grid3x3.png
             (vertikal cuma aman sampai ~margin_cm*h/w karena zoom margin dihitung horizontal)
    refine - ablasi bilinear | guided | sharp di x = +8 cm + crop zoom         -> fig_refine.png
    inpaint- ablasi Telea | Navier-Stokes (area inpainting magenta) + zoom     -> fig_inpaint.png
    layers - ablasi K = 8 | 16 | 32 (area inpainting magenta) + zoom           -> fig_layers.png
    video  - kepala bergerak melingkar (sintetis)                              -> sweep.mp4
Output: results/paper/<kunci>/

Pakai:
    python scripts/06_figures.py --only game__Screenshot-2026-02-11-181446 --what strip grid video
    python scripts/06_figures.py --domains foto --what strip refine inpaint
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from parallax import Config  # noqa: E402
from parallax.io_utils import RES_DIR, depth_to_color, list_images, save_rgb  # noqa: E402
from parallax.metrics import guide_lines, highlight_fill  # noqa: E402
from parallax.pipeline import prepare  # noqa: E402
from parallax.render import head_transforms, make_renderer  # noqa: E402

E0 = 60.0  # jarak mata acuan (cm), sama dengan 03


def label(img, text, h=34):
    """
    INPUT:
        img  - (h, w, 3) uint8 RGB
        text - teks label
        h    - tinggi pita label (piksel)
    OUTPUT:
        out  - citra dengan pita putih + teks di atas
    """
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, h / 40, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def pad_cat(tiles, axis, gap=8):
    """ gabung citra dengan celah putih """
    out = []
    for i, t in enumerate(tiles):
        if i:
            shp = list(t.shape)
            shp[axis] = gap
            out.append(np.full(shp, 255, np.uint8))
        out.append(t)
    return np.concatenate(out, axis)


def render_at(ren, stack, cfg, w, x, y=0.0):
    """
    OUTPUT:
        rgb, fill, hole - hasil render dengan mata di (x, y, E0) cm
    """
    return ren.render(head_transforms(stack["disp"], (x, y, E0), E0, cfg, w))


def best_crop(diff, size):
    """
    Pilih kotak crop di tempat perbedaan antar-varian paling besar.

    INPUT:
        diff - (h, w) float, besar perbedaan per piksel
        size - (cw, ch) ukuran kotak
    OUTPUT:
        (x0, y0, cw, ch)
    """
    cw, ch = size
    h, w = diff.shape
    score = cv2.boxFilter(diff.astype(np.float32), -1, (cw, ch), normalize=False)
    # pusat kotak harus muat di dalam citra
    m = np.full_like(score, -1)
    m[ch // 2:h - ch // 2, cw // 2:w - cw // 2] = score[ch // 2:h - ch // 2, cw // 2:w - cw // 2]
    cy, cx = np.unravel_index(np.argmax(m), m.shape)
    return cx - cw // 2, cy - ch // 2, cw, ch


def with_zoom(img, box, color=(255, 200, 0), zoom_w=None):
    """
    INPUT:
        img  - citra RGB
        box  - (x0, y0, cw, ch)
    OUTPUT:
        out  - citra (dengan kotak) di atas, crop diperbesar di bawah
    """
    x0, y0, cw, ch = box
    full = img.copy()
    cv2.rectangle(full, (x0, y0), (x0 + cw, y0 + ch), color, max(2, img.shape[1] // 300))
    zw = zoom_w or img.shape[1]
    crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (zw, round(zw * ch / cw)),
                      interpolation=cv2.INTER_NEAREST)
    return pad_cat([full, crop], 0)


def fig_strip(it, cfg, out):
    img, d01, stack, _ = prepare(it, cfg, verbose=False)
    w = img.shape[1]
    ren = make_renderer(stack)
    lines = [w * f for f in (0.25, 0.5, 0.75)]
    views = [render_at(ren, stack, cfg, w, x)[0] for x in (-8, 0, 8)]
    tiles = [label(img, "asli"), label(depth_to_color(d01), "depth (sharp)")]
    tiles += [label(guide_lines(v, lines), t) for v, t in
              zip(views, ("kepala x = -8 cm", "x = 0", "x = +8 cm"))]
    save_rgb(pad_cat(tiles, 1), out / "fig_strip.png")


def fig_grid(it, cfg, out, dx=8.0, dy=4.0):
    img, d01, stack, _ = prepare(it, cfg, verbose=False)
    w = img.shape[1]
    ren = make_renderer(stack)
    lines = [w * f for f in (0.25, 0.5, 0.75)]
    rows = []
    for y in (dy, 0.0, -dy):
        row = []
        for x in (-dx, 0.0, dx):
            v = render_at(ren, stack, cfg, w, x, y)[0]
            v = guide_lines(v, lines)
            # garis bantu horizontal juga, buat lihat geser vertikal
            for f in (0.25, 0.5, 0.75):
                cv2.line(v, (0, int(v.shape[0] * f)), (w, int(v.shape[0] * f)), (0, 255, 0), 1)
            row.append(label(v, f"x={x:+.0f}, y={y:+.0f} cm"))
        rows.append(pad_cat(row, 1))
    grid = pad_cat(rows, 0)
    # citra asli + depth di kiri, diskalakan setinggi grid
    side = pad_cat([label(img, "asli"), label(depth_to_color(d01), "depth")], 0)
    side = cv2.resize(side, (round(side.shape[1] * grid.shape[0] / side.shape[0]), grid.shape[0]))
    save_rgb(pad_cat([side, grid], 1), out / "fig_grid3x3.png")


def fig_refine(it, base, out, x=8.0):
    views, deps = {}, {}
    for ref in ("bilinear", "guided", "sharp"):
        cfg = Config(**{**base.as_dict(), "refine": ref})
        img, d01, stack, _ = prepare(it, cfg, verbose=False)
        views[ref] = render_at(make_renderer(stack), stack, cfg, img.shape[1], x)[0]
        deps[ref] = d01
    h, w = img.shape[:2]
    diff = (np.abs(views["bilinear"].astype(float) - views["sharp"]).mean(2)
            + np.abs(views["guided"].astype(float) - views["sharp"]).mean(2))
    box = best_crop(diff, (w // 5, h // 5))
    # acuan = view tengah (x = 0): koordinatnya sama dengan view lain (sudah ter-zoom margin)
    ref = render_at(make_renderer(stack), stack, cfg, w, 0.0)[0]
    tiles = [label(with_zoom(ref, box), "asli (x = 0)")]
    tiles += [label(with_zoom(views[r], box), f"{r} (x = +{x:.0f} cm)") for r in views]
    save_rgb(pad_cat(tiles, 1), out / "fig_refine.png")
    # baris depth (tanpa zoom) buat lampiran
    save_rgb(pad_cat([label(img, "asli")] + [label(depth_to_color(deps[r]), r) for r in deps], 1),
             out / "fig_refine_depth.png")


def fig_inpaint(it, base, out, x=8.0):
    views, fills = {}, {}
    for inp in ("telea", "ns"):
        cfg = Config(**{**base.as_dict(), "inpaint": inp})
        img, _, stack, _ = prepare(it, cfg, verbose=False)
        rgb, fill, _ = render_at(make_renderer(stack), stack, cfg, img.shape[1], x)
        views[inp], fills[inp] = rgb, fill
    h, w = img.shape[:2]
    diff = np.abs(views["telea"].astype(float) - views["ns"]).mean(2) * (fills["telea"] | fills["ns"])
    box = best_crop(diff, (w // 5, h // 5))
    # acuan = view tengah (x = 0): koordinatnya sama dengan view lain (sudah ter-zoom margin)
    ref = render_at(make_renderer(stack), stack, cfg, w, 0.0)[0]
    tiles = [label(with_zoom(ref, box), "asli (x = 0)")]
    names = {"telea": "Telea", "ns": "Navier-Stokes"}
    for k in views:
        tiles.append(label(with_zoom(views[k], box), f"{names[k]} (x = +{x:.0f} cm)"))
    for k in views:
        tiles.append(label(with_zoom(highlight_fill(views[k], fills[k]), box), f"{names[k]}: area isi"))
    save_rgb(pad_cat(tiles, 1), out / "fig_inpaint.png")


def fig_layers(it, base, out, x=8.0, ks=(8, 16, 32)):
    """ ablasi jumlah layer K: robekan di permukaan miring makin tipis saat K naik """
    views, fills = {}, {}
    for k in ks:
        cfg = Config(**{**base.as_dict(), "n_layers": k})
        img, _, stack, _ = prepare(it, cfg, verbose=False)
        rgb, fill, _ = render_at(make_renderer(stack), stack, cfg, img.shape[1], x)
        views[k], fills[k] = rgb, fill
    h, w = img.shape[:2]
    diff = np.abs(views[ks[0]].astype(float) - views[ks[-1]]).mean(2)
    box = best_crop(diff, (w // 5, h // 5))
    # acuan = view tengah (x = 0): koordinatnya sama dengan view lain (sudah ter-zoom margin)
    ref = render_at(make_renderer(stack), stack, cfg, w, 0.0)[0]
    tiles = [label(with_zoom(ref, box), "asli (x = 0)")]
    tiles += [label(with_zoom(highlight_fill(views[k], fills[k]), box), f"K = {k} (x = +{x:.0f} cm)")
              for k in ks]
    save_rgb(pad_cat(tiles, 1), out / "fig_layers.png")


def video_sweep(it, cfg, out, seconds=6.0, fps=30, rx=8.0, ry=4.0):
    """ kepala bergerak melingkar (rx, ry cm) dua putaran; kiri bawah ada citra asli kecil """
    img, _, stack, _ = prepare(it, cfg, verbose=False)
    h, w = img.shape[:2]
    ren = make_renderer(stack)
    vw = cv2.VideoWriter(str(out / "sweep.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    thumb = cv2.resize(img, (w // 5, h // 5))
    n = int(seconds * fps)
    for i in range(n):
        a = 2 * np.pi * 2 * i / n
        x, y = rx * np.cos(a), ry * np.sin(a)
        rgb = render_at(ren, stack, cfg, w, x, y)[0].copy()
        rgb[h - thumb.shape[0] - 10:h - 10, 10:10 + thumb.shape[1]] = thumb
        cv2.putText(rgb, f"kepala x={x:+.1f} y={y:+.1f} cm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    vw.release()


WHAT = {"strip": fig_strip, "grid": fig_grid, "refine": fig_refine, "inpaint": fig_inpaint,
        "layers": fig_layers, "video": video_sweep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None, help="kunci citra (boleh beberapa)")
    ap.add_argument("--domains", nargs="+", default=None)
    ap.add_argument("--what", nargs="+", default=["strip"], choices=list(WHAT))
    ap.add_argument("--layers", type=int, default=16)
    args = ap.parse_args()
    items = [it for it in list_images(domains=args.domains)
             if args.only is None or it["key"] in args.only]
    cfg = Config(n_layers=args.layers)
    for it in items:
        out = RES_DIR / "paper" / it["key"]
        out.mkdir(parents=True, exist_ok=True)
        for w in args.what:
            WHAT[w](it, cfg, out)
        print(f"  {it['key']}: {', '.join(args.what)} -> {out}")


if __name__ == "__main__":
    main()
