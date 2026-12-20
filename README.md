# Makalah 2 — Jendela 3D: Motion Parallax Realtime dari Citra Tunggal

*Pembangkitan Motion Parallax Realtime dari Citra Tunggal Menggunakan Estimasi Kedalaman Monokular dan Pelacakan Kepala* — IF4073 Pemrosesan Citra Digital.

Webcam melacak posisi kepala, lalu satu foto dirender ulang sesuai sudut pandang mata, sehingga layar laptop terasa seperti jendela. **Tidak ada training**: depth dari Depth Anything V2 (pretrained), wajah dari MediaPipe (pretrained), sisanya pemrosesan citra klasik.

## Cara kerja

```
foto ─► depth (Depth Anything V2) ─► rapikan depth ─► bagi jadi K layer ─► perluas layer + inpainting
                                     bilinear/guided/sharp        (bin)        (dilasi + Telea/NS)
                                                                                    │  (sekali, di-cache)
webcam ─► posisi kepala (MediaPipe/Haar) ─► smoothing (EMA / 1€) ─► geser+skala tiap layer ─► tumpuk ─► tampil
```

- Tiap layer = bidang sejajar layar pada jarak `zk` cm di belakang layar. Untuk mata di (ex, ey, ez): skala `s = (e0+zk)·ez / (e0·(ez+zk))`, translasi `t = (ex, ey)·zk/(ez+zk)`. Bidang dekat hampir diam, bidang jauh ikut bergeser searah kepala.
- Lubang di belakang objek (disoklusi) ditutup dengan memperlebar tiap layer ke belakang objek yang lebih dekat (dilasi selebar `band_px`), lalu diisi inpainting. Layer terjauh dijadikan pelat latar penuh.
- `sharp` = guided filter + penajaman tepi depth dengan morfologi grayscale (dilasi/erosi), supaya pinggiran objek tidak tersebar ke banyak layer (artefak "melar").
- Citra di-zoom sedikit (`margin_cm`) supaya tepi gambar tidak kosong saat kepala bergeser.

## Struktur

```
parallax/
  config.py     semua parameter (catat di Bab Metodologi)
  depth.py      Depth Anything V2 + cache depth mentah
  refine.py     bilinear / guided filter / sharp (morfologi)
  layers.py     bin depth -> layer, dilasi pita, inpainting
  render.py     transformasi head-coupled; renderer OpenCV (CPU) & Torch (GPU)
  tracking.py   webcam thread, MediaPipe / Haar / mouse, EMA, 1€ filter
  metrics.py    keselarasan tepi, PSNR/SSIM, garis bantu, highlight inpainting
  pipeline.py   citra -> depth -> refine -> layer (dengan cache)
scripts/
  01_precompute.py    depth + layer semua citra, pratinjau depth
  02_live.py          demo realtime (webcam / mouse)
  03_eval_offline.py  evaluasi tanpa ground truth + gambar untuk makalah
  04_tracking_eval.py jitter & lag pelacakan (tanpa filter vs EMA vs 1€)
  05_eval_gt.py       (opsional) evaluasi dengan foto geser sebagai ground truth
  06_figures.py       gambar makalah: strip, grid 3x3, ablasi refine/inpaint/K + crop zoom, video sweep
  prepare_game_crops.py (sekali pakai) game/ tanpa UI + game_ui/ dengan UID disamarkan
data/
  images/foto/  images/game/  images/ilustrasi/   <- TARUH CITRA DI SINI
  gt/<adegan>/tengah, kiri, kanan                 <- opsional
  models/face_landmarker.task                     <- model MediaPipe
cache/   results/   (otomatis)
```

## Instalasi

1. **Python 3.10–3.12** (MediaPipe biasanya belum mendukung versi Python terbaru).
2. **PyTorch dengan CUDA** dari https://pytorch.org/get-started/locally/
3. Paket lain:
   ```
   pip install -r requirements.txt
   ```
4. **Model MediaPipe** (±4 MB) → simpan sebagai `data/models/face_landmarker.task`:
   https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
5. Model Depth Anything V2 Small terunduh otomatis dari Hugging Face saat pertama kali dijalankan.

Cadangan kalau MediaPipe bermasalah: tracker Haar. Kalau OpenCV-mu tidak menyertakan file cascade, unduh `haarcascade_frontalface_default.xml` dari repo OpenCV (`https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml`) ke `data/models/`.

## Memasukkan data

Cukup taruh file citra di **satu folder per domain**, tidak perlu dipecah lagi:

```
data/images/foto/       foto sendiri (jepret biasa, HP)
data/images/game/       screenshot game (photo mode, HUD mati, DOF & motion blur mati)
data/images/ilustrasi/  manhwa/webtoon berwarna, manga (crop SATU panel)
```

- Nama file bebas. Kunci citra = `<domain>__<nama file>`, mis. `data/images/foto/meja kerja.jpg` → `foto__meja-kerja`. Daftar kunci dicetak oleh skrip 01.
- Nama folder domain bebas (boleh tambah, mis. `images/anime/`); dipakai untuk pengelompokan hasil di tabel.
- Citra besar otomatis diperkecil ke sisi terpanjang 1280 px.

Ground truth (opsional): untuk tiap adegan buat folder `data/gt/<nama adegan>/` berisi `tengah`, `kiri`, `kanan` (.png/.jpg). Foto `kiri` = kamera digeser ke kiri (±5 cm), `kanan` = digeser ke kanan, **tanpa memutar kamera** (tripod atau HP di atas meja + penggaris).

## Urutan menjalankan

```
# 1. depth + layer (sekali; hasil di-cache). Lihat results/depth/ untuk pratinjau
python scripts/01_precompute.py

# 2. tes tanpa webcam (mouse = kepala)
python scripts/02_live.py --image foto__meja --tracker mouse

# 3. demo webcam (tekan c untuk kalibrasi saat duduk di posisi normal)
python scripts/02_live.py --image foto__meja
python scripts/02_live.py --image foto__meja --log          # catat FPS & latensi

# 4. evaluasi offline (semua citra x bilinear/guided/sharp x telea/ns)
python scripts/03_eval_offline.py
python scripts/03_eval_offline.py --refine sharp --inpaint telea --layers 8 16 32   # ablasi K

# 5. evaluasi pelacakan (ikuti instruksi DIAM lalu GERAK di jendela)
python scripts/04_tracking_eval.py

# 6. (opsional) ground truth
python scripts/05_eval_gt.py
python scripts/05_eval_gt.py --inpaint ns        # -> eval_gt_ns.csv

# 7. gambar & video makalah -> results/paper/<kunci>/
python scripts/06_figures.py --domains foto game ilustrasi --what strip
python scripts/06_figures.py --only game__Screenshot-2026-02-11-181446 --what grid video refine inpaint layers
```

Tombol di `02_live.py`: `c` kalibrasi · `d` depth · `f` warnai area inpainting · `v` kamera kecil · `+`/`-` kekuatan parallax · `s` screenshot · `r` rekam · `q` keluar.

## Output → makalah

| File | Isi |
|---|---|
| `results/depth/<kunci>.png` | asli \| depth bilinear \| guided \| sharp + tepi depth (merah) |
| `results/figures/<kunci>/strip_*.png` | view kiri \| tengah \| kanan + garis bantu (bukti parallax) |
| `results/figures/<kunci>/fill_*.png` | area hasil inpainting yang terlihat (magenta) |
| `results/eval_offline.csv`, `eval_ringkasan.csv` | % area inpainting terlihat, % lubang kosong, keselarasan tepi, pergeseran piksel dekat vs jauh, waktu render, waktu precompute |
| `results/live_logs/*.csv` | FPS, waktu render, latensi proses saat demo live |
| `results/tracking/*` | jitter (diam) & lag (gerak) untuk none / EMA / 1€ + grafik |
| `results/eval_gt.csv`, `results/figures/gt/` | (opsional) PSNR/SSIM vs foto geser |
| `results/recordings/`, `results/screens/` | rekaman & screenshot dari tampilan |
| `results/paper/<kunci>/` | fig_strip, fig_grid3x3, fig_refine(_depth), fig_inpaint, fig_layers, sweep.mp4 |

Untuk **bukti gerak di makalah**: webcam tetap melacak wajahmu, jadi pegang HP tepat di depan salah satu mata lalu gerakkan kepala dan HP bersama-sama sambil merekam layar. Tampilkan 3 frame berdampingan di makalah (atau strip dari skrip 03), video lengkapnya di link Drive/YouTube.

## Catatan metodologi

- Depth Anything memberi **inverse depth relatif**, bukan meter → pemetaan ke jarak virtual `zk = near_cm + (1 − d)·depth_range_cm` (linear, ditala). `near_cm < 0` membuat objek terdekat "keluar" dari layar.
- Latensi yang dicatat = waktu dari frame kamera diambil sampai frame ditampilkan (tanpa delay internal kamera & monitor).
- Keselarasan tepi: Canny per kanal RGB vs Canny pada depth; **precision** (porsi tepi depth yang dekat tepi citra) metrik utamanya. Recall wajar rendah karena tekstur juga membuat tepi citra.
- Evaluasi GT memakai model kamera digeser (pergeseran ∝ depth), skalanya dicari di foto kiri lalu diuji di foto kanan.

## Kalau ada masalah

- **Webcam tidak terbuka / lambat dibuka di Windows**: ganti `cam_index` di `parallax/config.py`, atau tutup aplikasi lain yang memakai kamera.
- **FPS rendah**: pastikan renderer `TorchRenderer` (dicetak saat start); kurangi `--layers` atau `max_side`.
- **Efek terlalu kuat / lemah**: tombol `+`/`-`, atau ubah `depth_range_cm` / `gain`.
- **Tepi hitam saat kepala bergeser jauh**: naikkan `margin_cm` (gambar ter-zoom sedikit lebih besar).
