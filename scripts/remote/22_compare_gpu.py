"""최종 이미지를 Nvidia GPU FP32 기준과 비교한다. Trn2 인스턴스에서 실행한다(torch와 PIL만 쓴다).

    ~/venvs/anima/bin/python ~/nkidnn/remote/22_compare_gpu.py

GPU 기준은 GPU 인스턴스에서 04_capture_reference.py --device cuda 로 만들어
~/nkidnn/out/gpu_<이름>/reference/ 에 가져다 둔다. 경로마다 최종 latent의 상대 L2와 PNG의 PSNR을
GPU FP32, GPU BF16 각각에 대해 낸다. 합격선은 "GPU BF16 대 GPU FP32"의 차이다.
"""

import json
import os

import numpy as np
import torch
from PIL import Image

OUT = os.path.expanduser("~/nkidnn/out")

SETS = {
    "default_seed42": {
        "gpu": "gpu_default/reference",
        "paths": {
            "GPU BF16": "gpu_default/reference/anima_bf16",
            "CPU FP32": "reference/anima_fp32",
            "CPU BF16": "reference/anima_bf16",
            "Trn2 kernels, 1 core (block chain)": "trn2/anima_trn2_runner_chain",
            "Trn2 kernels, 2 cores (CFG split)": "trn2/anima_trn2_runner_2core",
            "Trn2 kernels, 2 cores (CFG split, block chain)": "trn2/anima_trn2_runner_2core_chain",
            "Trn2 kernels, 4 cores (2 images)": "trn2/anima_trn2_runner_4core",
            "Trn2 stock compile": "trn2/anima_trn2_compile",
        },
    },
    "scenery_seed3": {
        "gpu": "gpu_scenery/reference",
        "paths": {
            "GPU BF16": "gpu_scenery/reference/anima_bf16",
            "CPU FP32": "ref_scenery/reference/anima_fp32",
            "CPU BF16": "ref_scenery/reference/anima_bf16",
            "Trn2 kernels, 1 core (block chain)": "ref_scenery/trn2/anima_trn2_runner",
            "Trn2 kernels, 2 cores (CFG split, block chain)": "ref_scenery/trn2/anima_trn2_runner_2core_chain",
            "Trn2 stock compile": "ref_scenery/trn2/anima_trn2_compile",
        },
    },
}


def add_quality_sets():
    """23_quality_set.py가 만든 q_<이름>/ 폴더를 찾아 비교 대상에 더한다."""
    import glob
    for d in sorted(glob.glob(os.path.join(OUT, "q_*"))):
        name = os.path.basename(d)
        if not os.path.exists(os.path.join(d, "reference", "anima_fp32_latent.pt")):
            continue
        paths = {"GPU BF16": f"{name}/reference/anima_bf16"}
        for lat in sorted(glob.glob(os.path.join(d, "trn2", "anima_*_latent.pt"))):
            tag = os.path.basename(lat)[len("anima_"):-len("_latent.pt")]
            paths[f"Trn2 {tag}"] = f"{name}/trn2/anima_{tag}"
        SETS[name[2:]] = {"gpu": f"{name}/reference", "paths": paths}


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
    ratios = {}
    for name, cfg in SETS.items():
        g32 = cfg["gpu"] + "/anima_fp32"
        g16 = cfg["gpu"] + "/anima_bf16"
        if not os.path.exists(os.path.join(OUT, g32 + "_latent.pt")):
            continue
        l32, p32, l16, p16 = latent(g32), png(g32), latent(g16), png(g16)
        band = rel_l2(l16, l32)
        rows = {}
        print(f"\n== {name}  (GPU: {json.load(open(os.path.join(OUT, g32 + '_run.json')))['model'].get('device_name')})")
        print(f"{'path':48s} {'vs GPU FP32':>20s} {'vs GPU BF16':>20s} {'x band':>7s}")
        for label, stem in cfg["paths"].items():
            if not os.path.exists(os.path.join(OUT, stem + "_latent.pt")):
                continue
            la, pa = latent(stem), png(stem)
            r = {"vs_gpu_fp32": {"latent_rel_l2": rel_l2(la, l32), "png_psnr_db": round(psnr(pa, p32), 2)},
                 "vs_gpu_bf16": {"latent_rel_l2": rel_l2(la, l16), "png_psnr_db": round(psnr(pa, p16), 2)}}
            r["ratio_to_gpu_bf16_band"] = round(r["vs_gpu_fp32"]["latent_rel_l2"] / band, 3)
            rows[label] = r
            if label.startswith("Trn2") and "stock" not in label:
                ratios.setdefault(name, []).append(r["ratio_to_gpu_bf16_band"])
            a, b = r["vs_gpu_fp32"], r["vs_gpu_bf16"]
            print(f"{label:48s} {a['latent_rel_l2'] * 100:8.2f}% {a['png_psnr_db']:7.2f} dB "
                  f"{b['latent_rel_l2'] * 100:8.2f}% {b['png_psnr_db']:7.2f} dB {r['ratio_to_gpu_bf16_band']:7.2f}")
        result[name] = rows
    if ratios:
        # 프롬프트마다 Trn2 커널 경로(여러 구성이면 평균)의 "GPU BF16 폭 대비 비율"
        per = {k: sum(v) / len(v) for k, v in ratios.items()}
        vals = sorted(per.values())
        print()
        print("Trn2 kernel path / GPU BF16 band, per prompt: " + ", ".join(f"{k} {v:.2f}" for k, v in per.items()))
        print(f"min {vals[0]:.2f}  median {vals[len(vals) // 2]:.2f}  max {vals[-1]:.2f}  mean {sum(vals) / len(vals):.2f}  (n={len(vals)})")
        result["_summary"] = {"per_prompt": per, "min": vals[0], "max": vals[-1], "mean": sum(vals) / len(vals)}
    with open(os.path.join(OUT, "gpu_comparison.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
