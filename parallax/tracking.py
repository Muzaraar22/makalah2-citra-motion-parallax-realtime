"""
Pelacakan kepala dari webcam + penghalus (smoothing).

Tracker:
    MediaPipeTracker - landmark wajah MediaPipe (pakai titik tengah iris kiri-kanan)
    HaarTracker      - deteksi wajah Haar cascade OpenCV (cadangan)
    MouseTracker     - posisi mouse sebagai "kepala" (buat tes tanpa webcam)
Posisi kepala dikembalikan dalam cm, koordinat layar: x kanan, y atas, z = jarak ke kamera.

Penghalus:
    EMA          - rata-rata eksponensial biasa
    OneEuroFilter- low-pass dengan cutoff adaptif terhadap kecepatan (Casiez dkk., 2012)
"""
import math
import threading
import time

import cv2
import numpy as np

from .io_utils import MODEL_DIR

MP_MODEL = MODEL_DIR / "face_landmarker.task"
HAAR_FILE = "haarcascade_frontalface_default.xml"


def focal_px(width, fov_deg):
    """ panjang fokus kamera (piksel) dari FOV horizontal """
    return (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def pixel_to_head(u, v, size_px, size_cm, w, h, fov_deg):
    """
    Ubah posisi wajah di citra kamera jadi posisi kepala 3D (model pinhole).

    INPUT:
        u, v    - posisi titik acuan wajah di citra kamera (piksel)
        size_px - ukuran acuan di citra (jarak antar pupil / lebar wajah, piksel)
        size_cm - ukuran acuan sebenarnya (cm)
        w, h    - ukuran citra kamera
        fov_deg - FOV horizontal kamera
    OUTPUT:
        (x, y, z) - cm; x positif = ke kanan penonton (citra kamera itu cermin)
    """
    f = focal_px(w, fov_deg)
    z = f * size_cm / max(size_px, 1e-6)
    x = -(u - w / 2.0) * z / f
    y = -(v - h / 2.0) * z / f
    return np.array([x, y, z], np.float64)


class CameraThread:
    """
    Baca webcam di thread terpisah supaya render tidak menunggu kamera.

    INPUT (konstruktor):
        index - nomor kamera
        w, h  - resolusi yang diminta
    """

    def __init__(self, index=0, w=640, h=480):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if not self.cap.isOpened():
            raise RuntimeError(f"Webcam {index} tidak bisa dibuka")
        self.frame, self.stamp, self.count = None, 0.0, 0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, fr = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.stamp = fr, time.time()
                    self.count += 1

    def latest(self):
        """
        OUTPUT:
            frame, stamp, count - frame BGR terbaru, waktu ambil, nomor frame
        """
        with self.lock:
            return self.frame, self.stamp, self.count

    def close(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


class MediaPipeTracker:
    """
    INPUT (konstruktor):
        cfg - Config (ipd_cm, cam_fov_deg)
    Butuh: pip install mediapipe + file data/models/face_landmarker.task
    """

    name = "mediapipe"

    def __init__(self, cfg):
        import mediapipe as mp
        if not MP_MODEL.exists():
            raise FileNotFoundError(f"Model MediaPipe belum ada: {MP_MODEL} (lihat README)")
        self.mp = mp
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MP_MODEL)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1)
        self.lm = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
        self.cfg = cfg
        self.t0 = time.time()
        self.last_ms = -1

    def detect(self, frame_bgr):
        """
        INPUT:
            frame_bgr - frame kamera BGR
        OUTPUT:
            head      - (x, y, z) cm atau None kalau wajah tidak ketemu
        """
        h, w = frame_bgr.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        # mode VIDEO wajib timestamp naik ketat; dua panggilan di ms yang sama bikin error
        ms = max(int((time.time() - self.t0) * 1000), self.last_ms + 1)
        self.last_ms = ms
        res = self.lm.detect_for_video(img, ms)
        if not res.face_landmarks:
            return None
        p = res.face_landmarks[0]
        # 468 & 473 = titik tengah iris (model face landmarker punya 478 titik)
        a, b = p[468], p[473]
        u, v = (a.x + b.x) / 2 * w, (a.y + b.y) / 2 * h
        d = math.hypot((a.x - b.x) * w, (a.y - b.y) * h)
        return pixel_to_head(u, v, d, self.cfg.ipd_cm, w, h, self.cfg.cam_fov_deg)


class HaarTracker:
    """
    INPUT (konstruktor):
        cfg - Config (face_width_cm, cam_fov_deg)
    Cari file cascade di OpenCV, kalau tidak ada di data/models/ (lihat README).
    """

    name = "haar"

    def __init__(self, cfg):
        cands = [MODEL_DIR / HAAR_FILE]
        if hasattr(cv2, "data"):
            cands.insert(0, cv2.data.haarcascades + HAAR_FILE)
        path = next((str(c) for c in cands if __import__("os").path.exists(str(c))), None)
        if path is None:
            raise FileNotFoundError(f"{HAAR_FILE} tidak ketemu (lihat README)")
        self.cc = cv2.CascadeClassifier(path)
        self.cfg = cfg

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        sc = 320.0 / w
        g = cv2.cvtColor(cv2.resize(frame_bgr, None, fx=sc, fy=sc), cv2.COLOR_BGR2GRAY)
        faces = self.cc.detectMultiScale(g, 1.15, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3]) / sc
        return pixel_to_head(x + fw / 2, y + fh * 0.4, fw, self.cfg.face_width_cm,
                             w, h, self.cfg.cam_fov_deg)


class MouseTracker:
    """
    Mouse di jendela tampilan dianggap posisi kepala (rentang +-range_cm).

    INPUT (konstruktor):
        window   - nama jendela OpenCV
        w, h     - ukuran jendela
        dist_cm  - jarak kepala tetap ke layar
        range_cm - simpangan maksimum
    """

    name = "mouse"

    def __init__(self, window, w, h, dist_cm=60.0, range_cm=15.0):
        self.pos = (w / 2, h / 2)
        self.w, self.h, self.dist, self.range = w, h, dist_cm, range_cm
        cv2.setMouseCallback(window, self._cb)

    def _cb(self, event, x, y, flags, param):
        self.pos = (x, y)

    def detect(self, frame_bgr=None):
        x = (self.pos[0] / self.w - 0.5) * 2 * self.range
        y = -(self.pos[1] / self.h - 0.5) * 2 * self.range
        return np.array([x, y, self.dist])


class EMA:
    """
    INPUT (konstruktor):
        alpha - bobot nilai baru (0..1), makin kecil makin halus tapi makin telat
    """

    def __init__(self, alpha):
        self.alpha, self.y = alpha, None

    def __call__(self, x, t=None):
        self.y = x.copy() if self.y is None else self.alpha * x + (1 - self.alpha) * self.y
        return self.y


class OneEuroFilter:
    """
    1€ filter: cutoff = mincutoff + beta * |kecepatan|.
    Saat diam cutoff rendah (jitter hilang), saat bergerak cutoff naik (lag kecil).

    INPUT (konstruktor):
        mincutoff - cutoff minimum (Hz)
        beta      - seberapa cepat cutoff naik terhadap kecepatan
        dcutoff   - cutoff untuk turunan (Hz)
    """

    def __init__(self, mincutoff=1.0, beta=0.1, dcutoff=1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.x, self.dx, self.t = None, None, None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        ad = self._alpha(self.dcutoff, dt)
        self.dx = ad * dx + (1 - ad) * self.dx
        cutoff = self.mincutoff + self.beta * np.abs(self.dx)
        a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class NoFilter:
    def __call__(self, x, t=None):
        return x


def make_filter(kind, cfg):
    """
    INPUT:
        kind - 'none' / 'ema' / 'euro'
        cfg  - Config
    OUTPUT:
        filter yang dipanggil f(x, t)
    """
    if kind == "ema":
        return EMA(cfg.ema_alpha)
    if kind == "euro":
        return OneEuroFilter(cfg.euro_mincutoff, cfg.euro_beta, cfg.euro_dcutoff)
    return NoFilter()


def make_tracker(kind, cfg):
    """
    INPUT:
        kind - 'mediapipe' / 'haar' / 'auto' (mediapipe kalau bisa, kalau tidak haar)
        cfg  - Config
    OUTPUT:
        tracker dengan method detect(frame_bgr)
    """
    if kind in ("mediapipe", "auto"):
        try:
            return MediaPipeTracker(cfg)
        except Exception as e:  # noqa: BLE001
            if kind == "mediapipe":
                raise
            print(f"[info] MediaPipe tidak dipakai ({e}); pakai Haar")
    return HaarTracker(cfg)
