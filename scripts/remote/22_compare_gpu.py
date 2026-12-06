"""최종 이미지를 Nvidia GPU FP32 기준과 비교한다. Trn2 인스턴스에서 실행한다(torch와 PIL만 쓴다).

    ~/venvs/anima/bin/python ~/nkidnn/remote/22_compare_gpu.py

GPU 기준은 GPU 인스턴스에서 04_capture_reference.py --device cuda 로 만들어 가져다 둔다. 프롬프트마다
경로별 최종 latent의 상대 L2와 PNG의 PSNR을 GPU FP32, GPU BF16 각각에 대해 낸다. 합격선은 같은
프롬프트의 "GPU BF16 대 GPU FP32"이고, 마지막 열이 그 폭에 대한 비율이다. 끝에 Trn2 구성(tag)별로
프롬프트에 걸친 비율의 범위를 모은다.
"""

import glob
import json
import os

import numpy as np
import torch
from PIL import Image

OUT = os.path.expanduser("~/nkidnn/out")

# 프롬프트 이름 -> GPU 기준 폴더, Trn2 결과 폴더, 그 밖의 비교 대상
SETS = {
    "default_seed42": {
        "gpu": "gpu_default/reference", "trn2": "trn2",
        "extra": {"CPU FP32": "reference/anima_fp32", "CPU BF16": "reference/anima_bf16"},
    },
    "scenery_seed3": {
        "gpu": "gpu_scenery/reference", "trn2": "ref_scenery/trn2",
        "extra": {"CPU FP32": "ref_scenery/reference/anima_fp32", "CPU BF16": "ref_scenery/reference/anima_bf16"},
    },
}


def add_quality_sets():
    """23_quality_set.py가 만든 q_<이름>/ 폴더를 찾아 비교 대상에 더한다."""
    for d in sorted(glob.glob(os.path.join(OUT, "q_*"))):
        name = os.path.basename(d)
        SETS[name[2:]] = {"gpu": f"{name}/reference", "trn2": f"{name}/trn2", "extra": {}}


def latent(stem):
    return torch.load(os.path.join(OUT, stem + "_latent.pt"))["samples"].float()[:1]


def png(stem):
    return np.asarray(Image.open(os.path.join(OUT, stem + ".png")).convert("RGB")).astype(np.float64)


def rel_l2(a, b):
    return ((a - b).norm() / b.norm()).item()


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def main():
    add_quality_sets()
    result = {}
    by_tag = {}
    for name, cfg in SETS.items():
        g32 = cfg["gpu"] + "/anima_fp32"
        g16 = cfg["gpu"] + "/anima_bf16"
        if not os.path.exists(os.path.join(OUT, g32 + "_latent.pt")):
            continue
        paths = {"GPU BF16": g16, **cfg["extra"]}
        # Trn2 결과: 생성 스크립트의 기본 tag(trn2_...)만 센다. 같은 폴더의 다른 프롬프트 결과는 뺀다.
        for lat in sorted(glob.glob(os.path.join(OUT, cfg["trn2"], "anima_trn2_*_latent.pt"))):
            tag = os.path.basename(lat)[len("anima_"):-len("_latent.pt")]
            paths[tag] = f"{cfg['trn2']}/anima_{tag}"
        l32, p32, l16, p16 = latent(g32), png(g32), latent(g16), png(g16)
        band = rel_l2(l16, l32)
        rows = {}
        gpu_name = json.load(open(os.path.join(OUT, g32 + "_run.json")))["model"].get("device_name")
        print(f"\n== {name}  (GPU: {gpu_name})")
        print(f"{'path':28s} {'vs GPU FP32':>20s} {'vs GPU BF16':>20s} {'x band':>7s}")
        for label, stem in paths.items():
            if not (os.path.exists(os.path.join(OUT, stem + "_latent.pt"))
                    and os.path.exists(os.path.join(OUT, stem + ".png"))):
                continue
            la, pa = latent(stem), png(stem)
            r = {"vs_gpu_fp32": {"latent_rel_l2": rel_l2(la, l32), "png_psnr_db": round(psnr(pa, p32), 2)},
                 "vs_gpu_bf16": {"latent_rel_l2": rel_l2(la, l16), "png_psnr_db": round(psnr(pa, p16), 2)}}
            r["ratio_to_gpu_bf16_band"] = round(r["vs_gpu_fp32"]["latent_rel_l2"] / band, 3)
            rows[label] = r
            if label.startswith("trn2_"):
                by_tag.setdefault(label, {})[name] = r["ratio_to_gpu_bf16_band"]
            a, b = r["vs_gpu_fp32"], r["vs_gpu_bf16"]
            print(f"{label:28s} {a['latent_rel_l2'] * 100:8.2f}% {a['png_psnr_db']:7.2f} dB "
                  f"{b['latent_rel_l2'] * 100:8.2f}% {b['png_psnr_db']:7.2f} dB {r['ratio_to_gpu_bf16_band']:7.2f}")
        result[name] = rows

    print("\n== Trn2 구성별: GPU FP32까지의 거리 / GPU BF16의 거리 (프롬프트에 걸친 범위)")
    summary = {}
    for tag, per in sorted(by_tag.items()):
        vals = sorted(per.values())
        summary[tag] = {"n": len(vals), "min": vals[0], "median": vals[len(vals) // 2], "max": vals[-1],
                        "mean": round(sum(vals) / len(vals), 3), "per_prompt": per}
        print(f"{tag:28s} n={len(vals)}  min {vals[0]:.2f}  median {vals[len(vals) // 2]:.2f}  "
              f"max {vals[-1]:.2f}  mean {sum(vals) / len(vals):.2f}")
    result["_summary"] = summary
    with open(os.path.join(OUT, "gpu_comparison.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
