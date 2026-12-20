"""
Ubah (citra, depth) jadi tumpukan K layer bidang kedalaman (mirip multi-plane image).

Ide singkat:
    - depth dibagi jadi K bin; layer k berisi piksel yang depth-nya masuk bin k
    - saat kepala bergeser, layer dekat & jauh bergeser beda -> muncul LUBANG di
      belakang objek depan (disoklusi)
    - supaya lubang tidak kosong, tiap layer DIPERLEBAR ke belakang objek yang lebih dekat:
        pita = dilasi(piksel layer k, lebar band_px) DAN piksel yang lebih dekat
      lalu warna di pita diisi inpainting (Telea / Navier-Stokes) dari piksel yang lebih jauh
    - layer paling jauh dijadikan "pelat latar" penuh (semua piksel di depannya di-inpaint)
Semua ini dihitung SEKALI (offline) karena citranya diam; tiap frame cuma geser + tumpuk.
"""
import time

import cv2
import numpy as np

INPAINT_FLAG = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


def _inpaint_scaled(img, mask, method, radius, scale):
    """
    Inpainting di resolusi lebih kecil lalu dikembalikan ke ukuran asli.

    INPUT:
        img    - (h, w, 3) uint8
        mask   - (h, w) bool, piksel yang mau diisi
        method - 'telea' / 'ns'
        radius - radius inpainting (piksel, di resolusi kecil)
        scale  - faktor skala (mis. 0.5)
    OUTPUT:
        out    - (h, w, 3) uint8 hasil inpainting
    """
    h, w = mask.shape
    if scale != 1.0:
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        img_s = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        # mask kecil diperlebar 1 piksel biar warna objek depan tidak ikut kebawa
        m_s = cv2.resize(mask.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        m_s = cv2.dilate(m_s, np.ones((3, 3), np.uint8))
        out_s = cv2.inpaint(img_s, m_s, radius, INPAINT_FLAG[method])
        return cv2.resize(out_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.inpaint(img, mask.astype(np.uint8) * 255, radius, INPAINT_FLAG[method])


def depth_to_bins(d01, k):
    """
    INPUT:
        d01 - (h, w) depth 0..1 (1 = dekat)
        k   - jumlah layer
    OUTPUT:
        bins    - (h, w) int, 0 = paling jauh, k-1 = paling dekat
        centers - (k,) nilai depth di tengah tiap bin
    """
    bins = np.clip((d01 * k).astype(np.int32), 0, k - 1)
    centers = (np.arange(k) + 0.5) / k
    return bins, centers


def build_layers(img, d01, cfg, verbose=True):
    """
    Bangun tumpukan layer.

    INPUT:
        img     - (h, w, 3) uint8 RGB
        d01     - (h, w) depth 0..1 (1 = dekat)
        cfg     - Config (n_layers, band_px, inpaint, inpaint_radius, inpaint_scale)
        verbose - print waktu
    OUTPUT:
        stack   - dict:
                  color (K, h, w, 3) uint8, alpha (K, h, w) uint8 0/255,
                  fill (K, h, w) uint8 0/255 (1 = piksel hasil inpainting),
                  disp (K,) depth tengah bin, bins (h, w), time_s
    """
    t0 = time.time()
    K = cfg.n_layers
    h, w = d01.shape
    bins, centers = depth_to_bins(d01, K)
    color = np.zeros((K, h, w, 3), np.uint8)
    alpha = np.zeros((K, h, w), np.uint8)
    fill = np.zeros((K, h, w), np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.band_px + 1,) * 2)

    present = [k for k in range(K) if (bins == k).any()]
    plate = present[0]  # layer terjauh yang ada isinya = pelat latar penuh
    for k in present:
        known = bins == k
        nearer = bins > k
        if k == plate:
            region = nearer
        else:
            region = cv2.dilate(known.astype(np.uint8), kernel).astype(bool) & nearer
        color[k][known] = img[known]
        alpha[k][known] = 255
        if region.any():
            filled = _inpaint_scaled(img, nearer, cfg.inpaint, cfg.inpaint_radius,
                                     cfg.inpaint_scale)
            color[k][region] = filled[region]
            alpha[k][region] = 255
            fill[k][region] = 255
    t = time.time() - t0
    if verbose:
        print(f"  layer: K={K}, terisi {len(present)}, pita {cfg.band_px}px, "
              f"inpaint {cfg.inpaint} -> {t:.1f} s")
    return {"color": color, "alpha": alpha, "fill": fill, "disp": centers.astype(np.float32),
            "bins": bins.astype(np.uint8), "time_s": t}


def save_stack(stack, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in stack.items()})


def load_stack(path):
    z = np.load(path)
    s = {k: z[k] for k in z.files}
    s["time_s"] = float(s["time_s"])
    return s
