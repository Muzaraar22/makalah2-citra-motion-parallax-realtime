"""
Sekali pakai: pisahkan screenshot game jadi dua versi dengan NAMA FILE SAMA
    data/images/game/<nama>     - versi crop tanpa UI (hasil utama)
    data/images/game_ui/<nama>  - versi asli dengan UI (studi kasus), privasi disamarkan
                                  (UID ditutup hitam, title bar & taskbar Windows dibuang)
File asli disalin dulu ke cache/originals_game/ supaya bisa dikembalikan.
Elemen UI kecil yang tidak bisa di-crop (crosshair, hint tombol) di-inpaint (Telea).
Semua kotak dalam fraksi (x0, y0, x1, y1) dari lebar/tinggi citra asli.

Pakai:
    python scripts/prepare_game_crops.py            # pratinjau saja (results/prep/)
    python scripts/prepare_game_crops.py --apply    # tulis file
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from parallax.io_utils import CACHE_DIR, IMG_DIR, RES_DIR  # noqa: E402

# nama file -> aturan
#   crop    - kotak versi tanpa UI
#   inpaint - kotak UI kecil yang diisi inpainting (koordinat citra asli)
#   ui_crop - kotak versi game_ui (buang title bar / taskbar)
#   ui_mask - kotak yang ditutup hitam di versi game_ui (UID)
RULES = {
    "Screenshot 2025-09-07 215703.png": {      # Minecraft Nether
        "crop": (0, 0.03, 1, 0.78), "inpaint": [(0.490, 0.472, 0.512, 0.503)],
        "ui_crop": (0, 0.025, 1, 0.955), "ui_mask": []},
    "Screenshot 2025-09-07 221400.png": {      # Minecraft Nether
        "crop": (0, 0, 1, 0.765), "inpaint": [(0.489, 0.440, 0.511, 0.470)],
        "ui_crop": (0, 0, 1, 0.952), "ui_mask": []},
    "Screenshot 2026-03-02 183223.png": {      # Endfield, teks quest kiri atas
        "crop": (0.115, 0.05, 0.96, 1), "inpaint": [],
        "ui_crop": (0, 0, 1, 1), "ui_mask": []},
    "Screenshot 2026-03-07 225821.png": {      # Endfield, UID + ping kiri bawah
        "crop": (0, 0, 1, 0.95), "inpaint": [],
        "ui_crop": (0, 0, 1, 1), "ui_mask": [(0, 0.955, 0.15, 1)]},
    "Screenshot 2026-03-19 002840.png": {      # Endfield, subtitle + UID sebagian
        "crop": (0, 0, 1, 0.82), "inpaint": [],
        "ui_crop": (0, 0, 1, 1), "ui_mask": [(0, 0.955, 0.08, 1)]},
    "Screenshot 2026-10-02 141827.png": {      # Roblox, jam/status/nametag atas, hint 'C'
        "crop": (0, 0.19, 1, 1), "inpaint": [(0.750, 0.530, 0.789, 0.580)],
        "ui_crop": (0, 0, 1, 1), "ui_mask": []},
}


def px_box(box, w, h):
    """
    INPUT:
        box  - (x0, y0, x1, y1) fraksi
        w, h - ukuran citra
    OUTPUT:
        (x0, y0, x1, y1) piksel
    """
    x0, y0, x1, y1 = box
    return round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)


def make_versions(img, rule):
    """
    INPUT:
        img  - citra asli BGR
        rule - aturan dari RULES
    OUTPUT:
        clean - versi tanpa UI (untuk game/)
        ui    - versi dengan UI, privasi disamarkan (untuk game_ui/)
    """
    h, w = img.shape[:2]
    work = img.copy()
    if rule["inpaint"]:
        m = np.zeros((h, w), np.uint8)
        for b in rule["inpaint"]:
            x0, y0, x1, y1 = px_box(b, w, h)
            m[y0:y1, x0:x1] = 255
        work = cv2.inpaint(work, m, 5, cv2.INPAINT_TELEA)
    x0, y0, x1, y1 = px_box(rule["crop"], w, h)
    clean = work[y0:y1, x0:x1]

    ui = img.copy()
    for b in rule["ui_mask"]:
        bx0, by0, bx1, by1 = px_box(b, w, h)
        ui[by0:by1, bx0:bx1] = 0                       # tutup UID
    x0, y0, x1, y1 = px_box(rule["ui_crop"], w, h)
    return clean, ui[y0:y1, x0:x1]


def preview(img, rule):
    """ citra asli + kotak crop (hijau), inpaint (kuning), mask privasi (merah) """
    h, w = img.shape[:2]
    p = img.copy()
    t = max(2, w // 400)
    cv2.rectangle(p, *[px_box(rule["crop"], w, h)[i:i + 2] for i in (0, 2)], (0, 255, 0), t)
    cv2.rectangle(p, *[px_box(rule["ui_crop"], w, h)[i:i + 2] for i in (0, 2)], (255, 0, 255), t)
    for b in rule["inpaint"]:
        cv2.rectangle(p, *[px_box(b, w, h)[i:i + 2] for i in (0, 2)], (0, 255, 255), t)
    for b in rule["ui_mask"]:
        cv2.rectangle(p, *[px_box(b, w, h)[i:i + 2] for i in (0, 2)], (0, 0, 255), -1)
    return p


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    assert ok, path
    buf.tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="tulis file (default: pratinjau saja)")
    args = ap.parse_args()
    src_dir, ui_dir = IMG_DIR / "game", IMG_DIR / "game_ui"
    bak_dir = CACHE_DIR / "originals_game"
    for name, rule in RULES.items():
        # sumber: backup kalau sudah pernah dijalankan (biar tidak meng-crop dua kali)
        src = bak_dir / name if (bak_dir / name).exists() else src_dir / name
        if not src.exists():
            print(f"  lewati (tidak ada): {name}")
            continue
        img = imread(src)
        clean, ui = make_versions(img, rule)
        imwrite(RES_DIR / "prep" / f"{Path(name).stem}_kotak.jpg", preview(img, rule))
        imwrite(RES_DIR / "prep" / f"{Path(name).stem}_bersih.jpg", clean)
        print(f"  {name}: {img.shape[1]}x{img.shape[0]} -> bersih {clean.shape[1]}x{clean.shape[0]}, "
              f"ui {ui.shape[1]}x{ui.shape[0]}")
        if args.apply:
            if not (bak_dir / name).exists():
                bak_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_dir / name, bak_dir / name)
            imwrite(src_dir / name, clean)
            imwrite(ui_dir / name, ui)
    print("Pratinjau: results/prep/" + ("" if args.apply else "  (belum ditulis, pakai --apply)"))
    if args.apply:
        print("Hapus cache depth/layer citra game lama: cache/depth/game__*, cache/layers/game__*")


if __name__ == "__main__":
    main()
