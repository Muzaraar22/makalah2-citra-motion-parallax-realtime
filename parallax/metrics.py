"""
Metrik evaluasi (sebagian besar TIDAK butuh ground truth).
"""
import cv2
import numpy as np


def color_edges(img, lo=50, hi=150):
    """
    Tepi citra berwarna: Canny di tiap kanal R, G, B lalu digabung (OR),
    supaya batas dua warna yang kecerahannya mirip tetap terdeteksi.

    INPUT:
        img    - (h, w, 3) uint8 RGB
        lo, hi - ambang Canny
    OUTPUT:
        edges  - (h, w) bool
    """
    g = cv2.GaussianBlur(img, (5, 5), 0)
    e = np.zeros(img.shape[:2], bool)
    for c in range(3):
        e |= cv2.Canny(g[..., c], lo, hi) > 0
    return e


def depth_edges(d01, lo=10, hi=30):
    """
    INPUT:
        d01    - depth 0..1
        lo, hi - ambang Canny di skala 0..255
    OUTPUT:
        edges  - (h, w) bool, tepi diskontinuitas depth
    """
    u8 = (np.clip(d01, 0, 1) * 255).astype(np.uint8)
    return cv2.Canny(cv2.GaussianBlur(u8, (5, 5), 0), lo, hi) > 0


def edge_alignment(img, d01, tol=2):
    """
    Keselarasan tepi depth terhadap tepi citra.
    precision = porsi tepi depth yang jatuh dekat (<= tol piksel) tepi citra
    recall    = porsi tepi citra yang punya tepi depth di dekatnya
    (recall wajar rendah karena tekstur juga bikin tepi citra; precision yang utama)

    INPUT:
        img - (h, w, 3) uint8 RGB
        d01 - (h, w) depth 0..1
        tol - toleransi jarak (piksel)
    OUTPUT:
        dict precision, recall, f1, n_depth_edges
    """
    e_img = color_edges(img)
    e_dep = depth_edges(d01)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    near_img = cv2.dilate(e_img.astype(np.uint8), k).astype(bool)
    near_dep = cv2.dilate(e_dep.astype(np.uint8), k).astype(bool)
    nd, ni = e_dep.sum(), e_img.sum()
    p = (e_dep & near_img).sum() / nd if nd else np.nan
    r = (e_img & near_dep).sum() / ni if ni else np.nan
    f = 2 * p * r / (p + r) if (p + r) > 0 else np.nan
    return {"edge_precision": float(p), "edge_recall": float(r), "edge_f1": float(f),
            "n_depth_edges": int(nd)}


def psnr(a, b):
    """ PSNR dua citra uint8 """
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def ssim(a, b):
    """ SSIM dua citra RGB uint8 """
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def guide_lines(img, xs, color=(0, 255, 0)):
    """
    Gambar garis bantu vertikal (buat lihat pergeseran antar view).

    INPUT:
        img   - (h, w, 3) uint8 RGB
        xs    - list posisi x
        color - warna garis RGB
    OUTPUT:
        out   - salinan citra dengan garis
    """
    out = img.copy()
    for x in xs:
        cv2.line(out, (int(x), 0), (int(x), out.shape[0] - 1), color, 1, cv2.LINE_AA)
    return out


def highlight_fill(img, fill, color=(255, 0, 255), a=0.6):
    """
    Warnai piksel hasil inpainting yang terlihat (buat gambar makalah).

    INPUT:
        img  - (h, w, 3) uint8
        fill - (h, w) bool
    OUTPUT:
        out  - (h, w, 3) uint8
    """
    out = img.copy()
    out[fill] = (a * np.array(color) + (1 - a) * out[fill]).astype(np.uint8)
    return out
