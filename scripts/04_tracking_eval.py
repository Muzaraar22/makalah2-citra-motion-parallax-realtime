"""
Evaluasi pelacakan kepala: jitter (saat diam) dan lag (saat bergerak)
untuk tanpa filter, EMA, dan 1€ filter. Semua filter dihitung dari rekaman
posisi mentah yang SAMA, jadi perbandingannya adil.

Alur: jendela menampilkan instruksi
    1) DIAM   (default 8 detik)  - kepala diam menghadap layar
    2) GERAK  (default 8 detik)  - geser kepala kiri-kanan pelan
Output: results/tracking/<tracker>_<waktu>.csv + .png + ringkasan di terminal

Pakai:
    python scripts/04_tracking_eval.py
    python scripts/04_tracking_eval.py --tracker haar --seconds 10
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from parallax import Config  # noqa: E402
from parallax.io_utils import RES_DIR  # noqa: E402
from parallax.tracking import EMA, CameraThread, OneEuroFilter, make_tracker  # noqa: E402


def apply_filter(f, t, x):
    """
    INPUT:
        f - objek filter
        t - (n,) waktu (detik)
        x - (n, 3) posisi mentah
    OUTPUT:
        y - (n, 3) posisi setelah difilter
    """
    return np.array([f(xi, ti).copy() for ti, xi in zip(t, x)])


def lag_ms(t, raw, filt):
    """
    Lag = pergeseran waktu yang membuat sinyal terfilter paling mirip sinyal mentah
    (korelasi silang sumbu x, sinyal diinterpolasi ke grid 1 ms).

    INPUT:
        t, raw, filt - waktu & sinyal x (n,)
    OUTPUT:
        lag - ms (positif = filter tertinggal)
    """
    tg = np.arange(t[0], t[-1], 0.001)
    a = np.interp(tg, t, raw - raw.mean())
    b = np.interp(tg, t, filt - filt.mean())
    best, best_lag = -np.inf, 0
    for lag in range(0, 400, 2):
        c = np.dot(a[:len(a) - lag], b[lag:])
        if c > best:
            best, best_lag = c, lag
    return float(best_lag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", default="auto", choices=["auto", "mediapipe", "haar"])
    ap.add_argument("--seconds", type=float, default=8.0, help="durasi tiap fase")
    args = ap.parse_args()

    cfg = Config()
    tracker = make_tracker(args.tracker, cfg)
    cam = CameraThread(cfg.cam_index)
    rows, last = [], -1
    phases = [("diam", "DIAM - jangan gerakkan kepala"),
              ("gerak", "GERAK - geser kepala kiri-kanan pelan")]
    for phase, msg in phases:
        t_end = time.time() + args.seconds + 3
        while time.time() < t_end:
            frame, stamp, count = cam.latest()
            if frame is None:
                continue
            left = t_end - time.time()
            show = cv2.flip(frame, 1)
            label = f"{msg}  ({left:.0f} s)" if left <= args.seconds else f"Siap-siap: {msg}"
            cv2.putText(show, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Evaluasi tracking", show)
            cv2.waitKey(1)
            if count == last or left > args.seconds:
                continue
            last = count
            head = tracker.detect(frame)
            if head is not None:
                rows.append([phase, stamp, *head])
    cam.close()
    cv2.destroyAllWindows()

    df = pd.DataFrame(rows, columns=["phase", "t", "x", "y", "z"])
    out = RES_DIR / "tracking"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tracker.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    filters = {"none": None, "ema": lambda: EMA(cfg.ema_alpha),
               "euro": lambda: OneEuroFilter(cfg.euro_mincutoff, cfg.euro_beta, cfg.euro_dcutoff)}
    summary = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, phase in zip(axes, ["diam", "gerak"]):
        d = df[df["phase"] == phase]
        if len(d) < 10:
            continue
        t, x = d["t"].to_numpy(), d[["x", "y", "z"]].to_numpy()
        rate = (len(t) - 1) / (t[-1] - t[0])
        for name, mk in filters.items():
            y = x if mk is None else apply_filter(mk(), t, x)
            df.loc[d.index, [f"{name}_x", f"{name}_y", f"{name}_z"]] = y
            ax.plot(t - t[0], y[:, 0], label=name, lw=1)
            rec = {"phase": phase, "filter": name, "n": len(t), "rate_hz": rate}
            if phase == "diam":
                rec["jitter_x_cm"] = float(np.std(y[:, 0]))
                rec["jitter_y_cm"] = float(np.std(y[:, 1]))
                rec["jitter_z_cm"] = float(np.std(y[:, 2]))
            else:
                rec["lag_ms"] = 0.0 if mk is None else lag_ms(t, x[:, 0], y[:, 0])
            summary.append(rec)
        ax.set_title(f"fase {phase} ({rate:.0f} Hz)")
        ax.set_xlabel("detik")
        ax.set_ylabel("posisi x kepala (cm)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=150)
    df.to_csv(out / f"{stem}.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / f"{stem}_ringkasan.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(f"\nDisimpan di {out}")


if __name__ == "__main__":
    main()
