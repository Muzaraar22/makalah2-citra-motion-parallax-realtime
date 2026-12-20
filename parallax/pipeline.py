"""
Satu fungsi untuk semua skrip: citra -> depth -> refine -> layer (dengan cache).
"""
import time

from .depth import get_raw_depth
from .io_utils import CACHE_DIR, load_rgb
from .layers import build_layers, load_stack, save_stack
from .refine import refine_depth


def prepare(item, cfg, verbose=True):
    """
    INPUT:
        item    - dict {key, domain, path} dari list_images
        cfg     - Config
        verbose - print progres
    OUTPUT:
        img     - (h, w, 3) uint8 citra kerja
        d01     - (h, w) depth yang sudah dirapikan
        stack   - tumpukan layer
        info    - dict waktu (depth_ms tidak dihitung kalau dari cache)
    """
    if verbose:
        print(f"[{item['key']}] {cfg.tag()}")
    img = load_rgb(item["path"], cfg.max_side)
    raw = get_raw_depth(item["key"], img, cfg.model_id)
    t0 = time.time()
    d01 = refine_depth(raw, img, cfg.refine, cfg.guided_r, cfg.guided_eps)
    t_ref = time.time() - t0
    path = CACHE_DIR / "layers" / f"{item['key']}__{cfg.tag()}_{img.shape[1]}.npz"
    if path.exists():
        stack = load_stack(path)
    else:
        stack = build_layers(img, d01, cfg, verbose)
        save_stack(stack, path)
    return img, d01, stack, {"refine_ms": t_ref * 1000, "layers_s": stack["time_s"]}
