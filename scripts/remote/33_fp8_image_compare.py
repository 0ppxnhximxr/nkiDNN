"""GPU에서 만든 FP8 모의 이미지(23_quality_set.py --fp8)를 같은 프롬프트의 GPU FP32, GPU BF16과 비교한다.

    ~/venvs/anima/bin/python ~/nkidnn/remote/33_fp8_image_compare.py

~/nkidnn/out/q_*/reference/ 아래의 anima_fp32, anima_bf16, anima_bf16_fp8-<이름>을 읽는다. 값은 모두
GPU FP32 대비 차이다(최종 latent 상대 L2, PNG PSNR). 비율은 그 구성의 latent 차이를 BF16의 latent
차이로 나눈 것이다. 지금까지의 합격선은 이 비율이 1 근처(0.6~1.3)인 것이다.
"""

import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

OUT = os.path.expanduser("~/nkidnn/out")


def latent(path):
    return torch.load(path, weights_only=False)["samples"].float()


def psnr(a, b):
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    mse = ((x - y) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    table, ratios = [], {}
    for ref_dir in sorted(glob.glob(os.path.join(OUT, "q_*", "reference"))):
        name = os.path.basename(os.path.dirname(ref_dir))
        f32 = os.path.join(ref_dir, "anima_fp32_latent.pt")
        b16 = os.path.join(ref_dir, "anima_bf16_latent.pt")
        fp8 = sorted(glob.glob(os.path.join(ref_dir, "anima_bf16_fp8-*_latent.pt")))
        if not (os.path.exists(f32) and os.path.exists(b16) and fp8):
            continue
        ref = latent(f32)
        row = {"prompt": name}
        d16 = ((latent(b16) - ref).norm() / ref.norm()).item()
        row["bf16"] = {"latent": d16, "psnr": psnr(os.path.join(ref_dir, "anima_bf16.png"),
                                                    os.path.join(ref_dir, "anima_fp32.png"))}
        for path in fp8:
            label = os.path.basename(path)[len("anima_bf16_fp8-"):-len("_latent.pt")]
            lat = latent(path)
            png = path[:-len("_latent.pt")] + ".png"
            d = ((lat - ref).norm() / ref.norm()).item()
            row[label] = {"latent": d, "psnr": psnr(png, os.path.join(ref_dir, "anima_fp32.png")),
                          "ratio_to_bf16": d / d16, "finite": bool(torch.isfinite(lat).all())}
            ratios.setdefault(label, []).append(d / d16)
        table.append(row)
        cols = "  ".join(f"{k}: {v['latent'] * 100:5.2f}% / {v['psnr']:5.2f} dB"
                         + (f" (x{v['ratio_to_bf16']:.2f})" if "ratio_to_bf16" in v else "")
                         for k, v in row.items() if k != "prompt")
        print(f"{name:28s} {cols}")
    summary = {k: {"n": len(v), "min": round(min(v), 2), "median": round(float(np.median(v)), 2),
                   "mean": round(float(np.mean(v)), 2), "max": round(max(v), 2)} for k, v in ratios.items()}
    print(json.dumps(summary, indent=1))
    with open(os.path.join(OUT, "fp8_image_compare.json"), "w") as f:
        json.dump({"rows": table, "ratio_to_bf16": summary}, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
