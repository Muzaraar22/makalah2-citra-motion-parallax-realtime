"""
Render tumpukan layer dari posisi mata tertentu (head-coupled perspective).

Geometri (layar = bidang z=0, sumbu x kanan, y atas, mata di z > 0):
    bidang layer ada sejauh zk cm DI BELAKANG layar. Dilihat dari mata acuan
    E0 = (0, 0, e0) citra tampil apa adanya. Dari mata E = (ex, ey, ez):
        skala      s  = (e0 + zk) * ez / (e0 * (ez + zk))
        translasi  t  = (ex, ey) * zk / (ez + zk)        [cm di layar]
    Untuk bidang yang sejajar layar, proyeksi off-axis = skala + translasi (eksak).
    Bidang dekat (zk kecil) hampir diam, bidang jauh ikut bergeser searah kepala.
    zk negatif (near_cm < 0) = objek "keluar" di depan layar, bergeser berlawanan arah.
    Semua layer di-zoom sedikit (zoom_for_margin) supaya tepi citra tidak kelihatan kosong.

Dua renderer dengan hasil sama:
    OpenCVRenderer - CPU, warpAffine per layer (cadangan / evaluasi offline)
    TorchRenderer  - GPU, semua layer sekaligus pakai grid_sample (buat realtime)
"""
import numpy as np


def layer_depth_cm(disp, cfg):
    """
    Pemetaan depth relatif -> jarak virtual di belakang layar (linear, ditala).

    INPUT:
        disp - (K,) depth tengah bin 0..1 (1 = dekat)
        cfg  - Config (near_cm, depth_range_cm)
    OUTPUT:
        zk   - (K,) cm di belakang layar
    """
    return cfg.near_cm + (1.0 - disp) * cfg.depth_range_cm


def zoom_for_margin(disp, e0, cfg, w):
    """
    Zoom minimum supaya bidang terjauh tidak memperlihatkan tepi kosong
    selama kepala bergeser <= cfg.margin_cm.

    INPUT:
        disp - (K,) depth tengah bin
        e0   - jarak mata acuan (cm)
        cfg  - Config (margin_cm, gain, screen_width_cm, ...)
        w    - lebar citra (piksel)
    OUTPUT:
        zoom - faktor >= 1
    """
    zk = layer_depth_cm(disp, cfg)
    shift = cfg.gain * cfg.margin_cm * np.abs(zk / (e0 + zk)).max() * w / cfg.screen_width_cm
    return 1.0 + 2.0 * shift / w


def head_transforms(disp, eye, e0, cfg, w):
    """
    Hitung skala & translasi tiap layer untuk posisi mata tertentu.

    INPUT:
        disp - (K,) depth tengah bin
        eye  - (ex, ey, ez) posisi mata relatif ke titik acuan (cm), ez = jarak ke layar
        e0   - jarak mata acuan ke layar (cm)
        cfg  - Config (gain, screen_width_cm, near_cm, depth_range_cm)
        w    - lebar citra yang ditampilkan (piksel), buat konversi cm -> piksel
    OUTPUT:
        tf   - (K, 3) [s, tx_px, ty_px]
    """
    ex, ey, ez = eye
    zk = layer_depth_cm(disp, cfg)
    ppc = w / cfg.screen_width_cm                     # piksel per cm di layar
    s = (e0 + zk) * ez / (e0 * (ez + zk))
    s = (1.0 + cfg.gain * (s - 1.0)) * zoom_for_margin(disp, e0, cfg, w)
    f = zk / (ez + zk)
    tx = cfg.gain * ex * f * ppc
    ty = -cfg.gain * ey * f * ppc                     # sumbu y citra ke bawah
    return np.stack([s, tx, ty], axis=1).astype(np.float32)


def translate_transforms(disp, shift_px_per_disp):
    """
    Transformasi translasi murni (model kamera yang digeser), buat evaluasi ground truth.

    INPUT:
        disp              - (K,) depth tengah bin
        shift_px_per_disp - pergeseran piksel horizontal per satuan depth (boleh negatif)
    OUTPUT:
        tf                - (K, 3) [1, tx, 0]
    """
    k = len(disp)
    return np.stack([np.ones(k), disp * shift_px_per_disp, np.zeros(k)], axis=1).astype(np.float32)


class OpenCVRenderer:
    """
    Renderer CPU. Tiap layer di-warp (hanya kotak pembatasnya, biar cepat) lalu
    ditumpuk dari jauh ke dekat.

    INPUT (konstruktor):
        stack - dict hasil build_layers
    """

    def __init__(self, stack):
        import cv2
        self.cv2 = cv2
        self.h, self.w = stack["alpha"].shape[1:]
        self.layers = []
        for k in range(stack["alpha"].shape[0]):
            a = stack["alpha"][k]
            ys, xs = np.nonzero(a)
            if len(xs) == 0:
                self.layers.append(None)
                continue
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            # 5 kanal float: RGB*alpha, alpha, fill*alpha (premultiplied, 0..1)
            # premultiply supaya interpolasi bilinear di tepi layer tidak tercampur hitam
            # (tanpa ini batas antar-bin tampil sebagai garis kontur gelap)
            ac = a[y0:y1, x0:x1].astype(np.float32)[..., None] / 255.0
            col = stack["color"][k][y0:y1, x0:x1].astype(np.float32) / 255.0
            fil = stack["fill"][k][y0:y1, x0:x1].astype(np.float32)[..., None] / 255.0
            crop = np.dstack([col * ac, ac, fil * ac])
            self.layers.append((x0, y0, np.ascontiguousarray(crop)))

    def render(self, tf):
        """
        INPUT:
            tf   - (K, 3) [s, tx, ty] dari head_transforms / translate_transforms
        OUTPUT:
            rgb  - (h, w, 3) uint8
            fill - (h, w) bool, piksel yang tampil berasal dari hasil inpainting
            hole - (h, w) bool, piksel kosong (tidak tertutup layer mana pun)
        """
        cv2 = self.cv2
        h, w = self.h, self.w
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        out = np.zeros((h, w, 3), np.uint8)
        fill = np.zeros((h, w), bool)
        cover = np.zeros((h, w), bool)
        for k, item in enumerate(self.layers):
            if item is None:
                continue
            x0, y0, crop = item
            s, tx, ty = tf[k]
            ch, cw = crop.shape[:2]
            # titik tujuan = s * (titik asal - pusat) + pusat + t
            ox = s * (x0 - cx) + cx + tx
            oy = s * (y0 - cy) + cy + ty
            dx0, dy0 = max(int(np.floor(ox)), 0), max(int(np.floor(oy)), 0)
            dx1 = min(int(np.ceil(ox + s * cw)) + 1, w)
            dy1 = min(int(np.ceil(oy + s * ch)) + 1, h)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            m = np.array([[s, 0, ox - dx0], [0, s, oy - dy0]], np.float32)
            warped = cv2.warpAffine(crop, m, (dx1 - dx0, dy1 - dy0), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            wa = warped[..., 3]
            vis = wa > 0.5
            # un-premultiply: warna asli = (RGB*alpha) / alpha
            col = warped[..., :3][vis] / wa[vis][:, None]
            sub = out[dy0:dy1, dx0:dx1]
            sub[vis] = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
            fsub = fill[dy0:dy1, dx0:dx1]
            fsub[vis] = warped[..., 4][vis] / wa[vis] > 0.5
            cover[dy0:dy1, dx0:dx1] |= vis
        return out, fill, ~cover


class TorchRenderer:
    """
    Renderer GPU: semua layer di-warp sekaligus dengan grid_sample lalu dikomposisi
    depan-ke-belakang: w_k = a_k * prod_{j>k} (1 - a_j).

    INPUT (konstruktor):
        stack  - dict hasil build_layers
        device - 'cuda' / 'cpu'
        half   - pakai float16 (hemat memori GPU)
    """

    def __init__(self, stack, device="cuda", half=True):
        import torch
        import torch.nn.functional as F
        self.torch, self.F = torch, F
        self.device = device
        dtype = torch.float16 if (half and device == "cuda") else torch.float32
        self.dtype = dtype
        keep = [k for k in range(stack["alpha"].shape[0]) if stack["alpha"][k].any()]
        self.keep = keep
        col = torch.from_numpy(stack["color"][keep]).permute(0, 3, 1, 2).float() / 255.0  # K,3,H,W
        a = torch.from_numpy(stack["alpha"][keep])[:, None].float() / 255.0                 # K,1,H,W
        f = torch.from_numpy(stack["fill"][keep])[:, None].float() / 255.0
        # premultiplied (RGB*a, a, fill*a): interpolasi di tepi layer tidak tercampur hitam
        self.layers = torch.cat([col * a, a, f * a], 1).to(device, dtype)
        self.h, self.w = stack["alpha"].shape[1:]
        # koordinat ternormalisasi pusat piksel (align_corners=False), dipakai ulang tiap frame
        self.xs = (torch.arange(self.w, device=device, dtype=torch.float32) * 2 + 1) / self.w - 1
        self.ys = (torch.arange(self.h, device=device, dtype=torch.float32) * 2 + 1) / self.h - 1

    def render(self, tf):
        """
        INPUT:
            tf   - (K, 3) [s, tx, ty] (K = jumlah layer total; yang kosong diabaikan)
        OUTPUT:
            rgb  - (h, w, 3) uint8
            fill - (h, w) bool, piksel hasil inpainting
            hole - (h, w) bool, piksel kosong
        """
        torch, F = self.torch, self.F
        t = torch.from_numpy(np.asarray(tf)[self.keep]).to(self.device, torch.float32)
        s, tx, ty = t[:, 0], t[:, 1], t[:, 2]
        n = len(s)
        # koordinat ternormalisasi (align_corners=False): asal = (tujuan - 2t/W) / s
        # transformasi cuma skala + translasi -> x asal hanya bergantung kolom, y hanya baris,
        # jadi grid dibangun dengan broadcast (setara affine_grid, tanpa matmul K x H x W)
        gx = (self.xs[None, :] - 2.0 * tx[:, None] / self.w) / s[:, None]       # (n, W)
        gy = (self.ys[None, :] - 2.0 * ty[:, None] / self.h) / s[:, None]       # (n, H)
        grid = torch.stack([gx[:, None, :].expand(n, self.h, self.w),
                            gy[:, :, None].expand(n, self.h, self.w)], -1).to(self.dtype)
        warped = F.grid_sample(self.layers, grid, mode="bilinear",
                               padding_mode="zeros", align_corners=False)
        a = warped[:, 3:4].clamp(0, 1)
        trans = torch.cumprod((1 - a).flip(0), 0).flip(0)        # prod_{j>=k}(1-a_j)
        trans = torch.cat([trans[1:], torch.ones_like(trans[:1])], 0)  # prod_{j>k}
        # warna sudah premultiplied: C = sum_k trans_k * (a_k c_k)
        cov = (a * trans).sum(0)                                  # total alpha
        rgb = (trans * warped[:, :3]).sum(0) / cov.clamp_min(1e-3)
        fill = (trans * warped[:, 4:5]).sum(0)[0] / cov[0].clamp_min(1e-3) > 0.5
        hole = cov[0] < 0.5
        rgb = (rgb.clamp(0, 1) * 255).byte().permute(1, 2, 0)
        return rgb.cpu().numpy(), fill.cpu().numpy(), hole.cpu().numpy()


def make_renderer(stack, kind="auto"):
    """
    INPUT:
        stack - tumpukan layer
        kind  - 'torch' / 'opencv' / 'auto' (torch kalau ada CUDA)
    OUTPUT:
        renderer
    """
    if kind in ("auto", "torch"):
        try:
            import torch
            if torch.cuda.is_available():
                return TorchRenderer(stack, "cuda")
            if kind == "torch":
                return TorchRenderer(stack, "cpu", half=False)
        except ImportError:
            if kind == "torch":
                raise
    return OpenCVRenderer(stack)
