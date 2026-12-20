"""
Demo realtime "jendela 3D": webcam melacak kepala, foto dirender ulang sesuai posisi mata.

Pakai:
    python scripts/02_live.py --image foto__meja
    python scripts/02_live.py --image game__kota --tracker mouse        # tes tanpa webcam
    python scripts/02_live.py --image foto__meja --filter euro --log    # simpan log FPS/latensi

Tombol:
    c  kalibrasi (posisi kepala sekarang jadi titik tengah)
    d  tampilan depth            f  warnai area hasil inpainting (magenta)
    v  tampilkan kamera kecil    + / -  kekuatan parallax
    s  screenshot                r  mulai/berhenti rekam video
    q / Esc  keluar
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from parallax import Config  # noqa: E402
from parallax.io_utils import RES_DIR, depth_to_color, list_images  # noqa: E402
from parallax.metrics import highlight_fill  # noqa: E402
from parallax.pipeline import prepare  # noqa: E402
from parallax.render import head_transforms, make_renderer  # noqa: E402
from parallax.tracking import CameraThread, MouseTracker, make_filter, make_tracker  # noqa: E402

WIN = "Jendela 3D"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="kunci citra, mis. foto__meja (lihat 01)")
    ap.add_argument("--tracker", default="auto", choices=["auto", "mediapipe", "haar", "mouse"])
    ap.add_argument("--filter", default="euro", choices=["none", "ema", "euro"])
    ap.add_argument("--renderer", default="auto", choices=["auto", "torch", "opencv"])
    ap.add_argument("--refine", default="sharp", choices=["bilinear", "guided", "sharp"])
    ap.add_argument("--inpaint", default="telea", choices=["telea", "ns"])
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--log", action="store_true", help="catat FPS & latensi ke CSV")
    args = ap.parse_args()

    items = list_images(only=args.image)
    if not items:
        print(f"Citra '{args.image}' tidak ada. Kunci = <domain>__<nama file>.")
        return
    cfg = Config(refine=args.refine, inpaint=args.inpaint, n_layers=args.layers)
    img, d01, stack, _ = prepare(items[0], cfg)
    h, w = img.shape[:2]
    ren = make_renderer(stack, args.renderer)
    print(f"renderer: {type(ren).__name__}  ukuran: {w}x{h}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, w, h)
    if args.fullscreen:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cam = None
    if args.tracker == "mouse":
        tracker = MouseTracker(WIN, w, h)
    else:
        tracker = make_tracker(args.tracker, cfg)
        cam = CameraThread(cfg.cam_index)
    print(f"tracker: {tracker.name}  filter: {args.filter}")
    filt = make_filter(args.filter, cfg)

    ref = None            # posisi kepala acuan (kalibrasi)
    head = None
    last_count = -1
    show_depth = show_fill = show_cam = False
    writer = None
    log_rows = []
    fps_t, fps_n, fps = time.time(), 0, 0.0
    depth_vis = cv2.cvtColor(depth_to_color(d01), cv2.COLOR_RGB2BGR)

    while True:
        stamp = time.time()
        frame = None
        if cam is not None:
            frame, stamp, count = cam.latest()
            if frame is not None and count != last_count:
                last_count = count
                raw = tracker.detect(frame)
                if raw is not None:
                    head = filt(raw, stamp)
        else:
            head = filt(tracker.detect(), stamp)
        if head is not None and ref is None:
            ref = head.copy()                       # kalibrasi otomatis di deteksi pertama

        if head is not None and ref is not None:
            e0 = float(ref[2])
            eye = (head[0] - ref[0], head[1] - ref[1], float(head[2]))
        else:
            e0, eye = 60.0, (0.0, 0.0, 60.0)

        t0 = time.time()
        rgb, fill, _ = ren.render(head_transforms(stack["disp"], eye, e0, cfg, w))
        t_render = (time.time() - t0) * 1000

        if show_depth:
            out = depth_vis.copy()
        else:
            if show_fill:
                rgb = highlight_fill(rgb, fill)
            out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if show_cam and frame is not None:
            small = cv2.resize(frame, (w // 5, w // 5 * frame.shape[0] // frame.shape[1]))
            out[:small.shape[0], -small.shape[1]:] = cv2.flip(small, 1)

        fps_n += 1
        if time.time() - fps_t >= 0.5:
            fps, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0
        txt = (f"FPS {fps:4.1f} | render {t_render:4.1f} ms | gain {cfg.gain:.2f} | "
               f"mata ({eye[0]:+.1f},{eye[1]:+.1f},{eye[2]:.0f}) cm"
               + ("" if head is not None else " | WAJAH TIDAK TERDETEKSI"))
        cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.imshow(WIN, out)
        if writer is not None:
            writer.write(out)
        latency = (time.time() - stamp) * 1000   # frame kamera diambil -> tampil (tanpa delay kamera/monitor)
        if args.log:
            log_rows.append([time.time(), fps, t_render, latency, *eye])

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c") and head is not None:
            ref = head.copy()
        elif key == ord("d"):
            show_depth = not show_depth
        elif key == ord("f"):
            show_fill = not show_fill
        elif key == ord("v"):
            show_cam = not show_cam
        elif key in (ord("+"), ord("=")):
            cfg.gain *= 1.15
        elif key == ord("-"):
            cfg.gain /= 1.15
        elif key == ord("s"):
            p = RES_DIR / "screens" / f"{args.image}_{time.strftime('%H%M%S')}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), out)
            print(f"screenshot: {p}")
        elif key == ord("r"):
            if writer is None:
                p = RES_DIR / "recordings" / f"{args.image}_{time.strftime('%H%M%S')}.mp4"
                p.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                print(f"rekam: {p}")
            else:
                writer.release()
                writer = None
                print("rekam selesai")

    if writer is not None:
        writer.release()
    if cam is not None:
        cam.close()
    cv2.destroyAllWindows()
    if args.log and log_rows:
        p = RES_DIR / "live_logs" / f"{args.image}_{tracker.name}_{args.filter}_{type(ren).__name__}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "fps", "render_ms", "latency_ms", "eye_x", "eye_y", "eye_z"])
            wr.writerows(log_rows)
        arr = np.array(log_rows)[10:]  # buang frame awal (pemanasan)
        if len(arr):
            print(f"log: {p}\n  FPS rata-rata {arr[:, 1].mean():.1f} | render "
                  f"{arr[:, 2].mean():.1f} ms | latensi proses {arr[:, 3].mean():.1f} ms")


if __name__ == "__main__":
    main()
