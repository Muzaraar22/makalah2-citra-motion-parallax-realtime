"""
Semua parameter yang bisa ditala ada di sini, biar gampang dicatat di Bab Metodologi.
Satuan: cm untuk ukuran fisik, piksel untuk ukuran citra.
"""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- citra kerja ---
    max_side: int = 1280          # sisi terpanjang citra kerja (piksel)

    # --- depth ---
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    refine: str = "sharp"         # 'bilinear' / 'guided' / 'sharp' (guided + tepi dijepret)
    guided_r: int = 8             # radius jendela guided filter (piksel)
    guided_eps: float = 1e-3      # regularisasi guided filter (skala depth 0-1)

    # --- layer (multi-plane) ---
    n_layers: int = 16            # jumlah bidang kedalaman K
    band_px: int = 48             # lebar pita perluasan layer ke belakang objek depan (piksel)
    inpaint: str = "telea"        # 'telea' atau 'ns'
    inpaint_radius: int = 5
    inpaint_scale: float = 0.5    # inpainting dikerjakan di resolusi lebih kecil (lebih cepat)

    # --- geometri "jendela" ---
    near_cm: float = 2.0          # bidang terdekat ada sekian cm di belakang layar
    depth_range_cm: float = 40.0  # jarak bidang terdekat ke terjauh (makin besar = parallax makin kuat)
    screen_width_cm: float = 34.5 # lebar fisik layar laptop (15,6" ~ 34,5 cm)
    gain: float = 1.0             # pengali kekuatan parallax (bisa diubah live)
    margin_cm: float = 8.0        # simpangan kepala horizontal yang masih aman tanpa tepi hitam
                                  # (citra di-zoom sedikit, seperti bingkai jendela)

    # --- kamera & pelacakan ---
    cam_index: int = 0
    cam_fov_deg: float = 60.0     # FOV horizontal webcam (perkiraan)
    ipd_cm: float = 6.3           # jarak antar pupil (MediaPipe)
    face_width_cm: float = 15.0   # lebar wajah (Haar)
    ema_alpha: float = 0.3
    euro_mincutoff: float = 1.0
    euro_beta: float = 0.1
    euro_dcutoff: float = 1.0

    def tag(self):
        """
        OUTPUT:
            tag - string pendek penanda konfigurasi layer (dipakai nama file cache)
        """
        return f"{self.refine}_{self.inpaint}_K{self.n_layers}_b{self.band_px}"

    def as_dict(self):
        return asdict(self)
