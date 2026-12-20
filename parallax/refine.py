"""
Merapikan depth: normalisasi + upsample ke resolusi citra.
    bilinear - upsample biasa (baseline, tepi depth blur/tidak sejajar tepi objek)
    guided   - upsample lalu guided filter dengan citra abu-abu sebagai pemandu
               (He dkk., 2013) supaya tepi depth "nempel" ke tepi objek
    sharp    - guided + penajaman tepi depth pakai morfologi grayscale: di zona tepi,
               tiap piksel "dijepret" ke nilai depan (dilasi) atau belakang (erosi) yang
               lebih dekat -> tidak ada depth peralihan yang bikin objek "melar"
"""
import cv2
import numpy as np


def normalize_robust(raw, lo=1, hi=99):
    """
    INPUT:
        raw    - depth mentah (nilai besar = dekat)
        lo, hi - persentil buat buang outlier
    OUTPUT:
        d01    - depth 0..1 (1 = paling dekat)
    """
    a, b = np.percentile(raw, [lo, hi])
    return np.clip((raw - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def guided_filter(guide, src, r, eps):
    """
    Guided filter versi box filter (rata-rata lokal).

    INPUT:
        guide - (h, w) float32 0..1, citra pemandu (abu-abu)
        src   - (h, w) float32, citra yang difilter (depth)
        r     - radius jendela
        eps   - regularisasi (makin kecil = makin ikut tepi pemandu)
    OUTPUT:
        q     - (h, w) float32 hasil filter
    """
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mean_i, mean_p = box(guide), box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)          # model linear lokal: q = a*I + b
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def snap_edges(d, radius=3, thr=0.08):
    """
    Penajaman tepi depth dengan morfologi grayscale.

    INPUT:
        d      - (h, w) depth 0..1
        radius - radius elemen struktur (piksel)
        thr    - beda maks-min lokal minimum supaya dianggap zona tepi
    OUTPUT:
        out    - (h, w) depth dengan tepi tajam
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    d_max = cv2.dilate(d, k)   # nilai paling dekat di sekitar
    d_min = cv2.erode(d, k)    # nilai paling jauh di sekitar
    edge = (d_max - d_min) > thr
    snapped = np.where(d_max - d < d - d_min, d_max, d_min)
    return np.where(edge, snapped, d).astype(np.float32)


def refine_depth(raw, img, method, r=8, eps=1e-3):
    """
    INPUT:
        raw    - (h', w') depth mentah resolusi jaringan
        img    - (h, w, 3) uint8 RGB, citra kerja
        method - 'bilinear' / 'guided' / 'sharp'
        r, eps - parameter guided filter
    OUTPUT:
        d01    - (h, w) float32 0..1 (1 = dekat)
    """
    h, w = img.shape[:2]
    up = cv2.resize(raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d = normalize_robust(up)
    if method == "bilinear":
        return d
    if method in ("guided", "sharp"):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        d = np.clip(guided_filter(gray, d, r, eps), 0, 1)
        return snap_edges(d, radius=r) if method == "sharp" else d  # radius = lebar peralihan guided
    raise ValueError(f"refine tidak dikenal: {method}")
