"""
Estimasi depth monokular pakai Depth Anything V2 (pretrained, tanpa training).
Hasil mentah (resolusi jaringan) di-cache ke cache/depth/<key>.npy supaya
eksperimen lain tidak perlu menjalankan model lagi.
"""
import time

import numpy as np

from .io_utils import CACHE_DIR


class DepthAnything:
    """
    Pembungkus model Depth Anything V2 dari Hugging Face transformers.

    INPUT (konstruktor):
        model_id - nama model di Hugging Face
        device   - 'cuda' / 'cpu' / None (otomatis)
    """

    def __init__(self, model_id, device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def predict(self, img):
        """
        INPUT:
            img - (h, w, 3) uint8 RGB
        OUTPUT:
            raw - (h', w') float32 inverse depth RELATIF di resolusi jaringan
                  (nilai besar = dekat), BELUM di-upsample
            t   - waktu inferensi (detik)
        """
        torch = self.torch
        inputs = self.proc(images=img, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = self.model(**inputs).predicted_depth  # (1, h', w')
        if self.device == "cuda":
            torch.cuda.synchronize()
        return out[0].float().cpu().numpy(), time.time() - t0


_MODEL = None


def get_raw_depth(key, img, model_id):
    """
    Ambil depth mentah dari cache, atau jalankan model kalau belum ada.

    INPUT:
        key      - kunci citra
        img      - (h, w, 3) uint8 RGB
        model_id - nama model
    OUTPUT:
        raw      - (h', w') float32
    """
    global _MODEL
    path = CACHE_DIR / "depth" / f"{key}.npy"
    if path.exists():
        return np.load(path)
    if _MODEL is None:
        print("  memuat Depth Anything V2 ...")
        _MODEL = DepthAnything(model_id)
    raw, t = _MODEL.predict(img)
    print(f"  depth: {raw.shape[1]}x{raw.shape[0]} dalam {t * 1000:.0f} ms")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, raw)
    return raw
