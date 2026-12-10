"""Make the before and after images and numbers shown on the project page.

Test photos: Chelsea the cat and the coffee cup from scikit-image's sample
data. Both are CC0 (no copyright restrictions), per scikit-image's own notes.

How it works: shrink a sharp photo by the model's factor, upscale it back
with plain bicubic resizing and with the model, then compare both with the
sharp original (PSNR, higher is closer). Timings are the median of 5 runs
after one warm-up run.

Run from the repository folder:
    pip install -r requirements.txt scikit-image
    python demo/make_demo.py
"""
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import skimage
import skimage.data

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from upscaler import decode_image, encode_png, load_model  # noqa: E402

OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)


def psnr(a, b):
    return float(cv2.PSNR(a, b))


def timed(fn, runs=5):
    fn()  # warm-up
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t)
    return result, statistics.median(times)


def main():
    photos = {
        "cat": cv2.cvtColor(skimage.data.chelsea()[:296, :448], cv2.COLOR_RGB2BGR),
        "coffee": cv2.cvtColor(skimage.data.coffee(), cv2.COLOR_RGB2BGR),
    }
    models = {"EDSR x4": load_model("EDSR x4"), "LapSRN x8": load_model("LapSRN x8")}
    rows = []
    for name, sharp in photos.items():
        h, w = sharp.shape[:2]
        if name == "cat":
            cv2.imwrite(str(OUT / f"{name}_original.png"), sharp)
        for label, sr in models.items():
            s = 8 if "x8" in label else 4
            small = cv2.resize(sharp, (w // s, h // s), interpolation=cv2.INTER_AREA)
            bicubic = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            out, secs = timed(lambda: sr.upsample(small))
            tag = f"{name}_x{s}"
            if name == "cat":
                cv2.imwrite(str(OUT / f"{tag}_input.png"), small)
                cv2.imwrite(str(OUT / f"{tag}_bicubic.png"), bicubic)
                cv2.imwrite(str(OUT / f"{tag}_{label.split()[0].lower()}.png"), out)
            rows.append({
                "photo": name, "model": label,
                "input": f"{small.shape[1]}x{small.shape[0]}",
                "output": f"{out.shape[1]}x{out.shape[0]}",
                "seconds": round(secs, 3),
                "psnr_bicubic": round(psnr(bicubic, sharp), 2),
                "psnr_model": round(psnr(out, sharp), 2),
            })
        # A bigger job: upscale the full photo, to show how time grows.
        if name == "coffee":
            for label, sr in models.items():
                out, secs = timed(lambda: sr.upsample(sharp), runs=3)
                rows.append({
                    "photo": name, "model": label,
                    "input": f"{w}x{h}", "output": f"{out.shape[1]}x{out.shape[0]}",
                    "seconds": round(secs, 3),
                    "psnr_bicubic": None, "psnr_model": None,
                })
    # What one upload in the app costs, stage by stage (cat, EDSR x4).
    upload = encode_png(cv2.resize(photos["cat"], (112, 74), interpolation=cv2.INTER_AREA))
    t = time.perf_counter()
    fresh = load_model("EDSR x4")
    load_secs = time.perf_counter() - t
    small, decode_secs = timed(lambda: decode_image(upload))
    big, up_secs = timed(lambda: fresh.upsample(small))
    _, enc_secs = timed(lambda: encode_png(big))
    stages = {
        "load_model_seconds": round(load_secs, 3),
        "decode_seconds": round(decode_secs, 4),
        "upscale_seconds": round(up_secs, 3),
        "encode_png_seconds": round(enc_secs, 4),
    }
    info = {
        "machine": f"{platform.machine()} {platform.system()} {platform.mac_ver()[0]}",
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "scikit_image": skimage.__version__,
        "runs": "median of 5 runs after a warm-up (3 runs for full-size coffee)",
        "rows": rows,
        "app_stages_cat_112x74_edsr_x4": stages,
    }
    (OUT.parent / "results.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
