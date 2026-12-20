"""
Path proyek dan baca/tulis citra.
Citra uji ada di data/images/<domain>/ dengan domain = foto / game / ilustrasi (bebas tambah).
"""
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "images"
GT_DIR = ROOT / "data" / "gt"
MODEL_DIR = ROOT / "data" / "models"
CACHE_DIR = ROOT / "cache"
RES_DIR = ROOT / "results"
IMG_EXT = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".bmp", ".webp", ".tif", ".tiff"}


def safe_name(s):
    """ nama aman buat file: selain huruf/angka/_/- diganti '-' """
    return re.sub(r"[^A-Za-z0-9_\-]+", "-", s).strip("-")


def list_images(domains=None, only=None):
    """
    Daftar citra uji.

    INPUT:
        domains - list nama domain (subfolder) yang dipakai, None = semua
        only    - nama kunci citra tertentu (mis. 'foto__meja'), None = semua
    OUTPUT:
        items   - list dict {key, domain, path}, key = '<domain>__<nama>'
    """
    items = []
    for d in sorted(p for p in IMG_DIR.iterdir() if p.is_dir()):
        if domains and d.name not in domains:
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                key = f"{safe_name(d.name)}__{safe_name(p.stem)}"
                if only is None or key == only:
                    items.append({"key": key, "domain": d.name, "path": p})
    return items


def load_rgb(path, max_side=None):
    """
    INPUT:
        path     - path citra
        max_side - kalau diisi, citra diperkecil sampai sisi terpanjang <= max_side
    OUTPUT:
        img      - (h, w, 3) uint8 RGB
    """
    data = np.fromfile(str(path), dtype=np.uint8)  # aman untuk path Windows yang ada karakter aneh
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Gagal baca citra: {path}")
    if max_side:
        h, w = bgr.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(img, path):
    """
    INPUT:
        img  - (h, w, 3) uint8 RGB atau (h, w) uint8
        path - path tujuan
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    ok, buf = cv2.imencode(path.suffix or ".png", out)
    if not ok:
        raise IOError(f"Gagal simpan: {path}")
    buf.tofile(str(path))


def depth_to_color(d01):
    """
    INPUT:
        d01 - (h, w) depth ternormalisasi 0..1 (1 = dekat)
    OUTPUT:
        rgb - (h, w, 3) uint8 pakai colormap inferno
    """
    u8 = (np.clip(d01, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
