"""Anima 체크포인트의 q_norm/k_norm 가중치로 어텐션 점수의 상한을 계산한다. 인스턴스에서 실행한다.

    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention_bound.py [체크포인트 경로]

ComfyUI comfy/ldm/cosmos/predict2.py의 Attention은 q, k에 head별 RMSNorm(eps 1e-6, 학습 가중치 w)을
적용하고, 셀프 어텐션에서는 그 뒤에 RoPE(앞 절반과 뒤 절반을 짝지은 2차원 회전)를 건다.
점수는 s = q.k / sqrt(dh)이다.

- RMSNorm 뒤 ||x/rms(x)||^2 = dh * m/(m+eps) <= dh 이므로 ||q|| <= sqrt(dh) * max|w_q|.
- 코시-슈바르츠: |s| <= ||q|| ||k|| / sqrt(dh) <= sqrt(dh) * max|w_q| * max|w_k|.
- 더 조이는 상한: RoPE는 평면 (d, d+dh/2)마다 회전만 하므로 평면별로 묶으면
  |s| <= sqrt(dh) * max_p(m_q[p] * m_k[p]), m[p] = max(|w[d]|, |w[d+dh/2]|).
  RoPE가 없는 크로스 어텐션은 성분별로 |s| <= sqrt(dh) * max_d |w_q[d] w_k[d]|.
입력이 bf16으로 반올림되는 몫(상대 2^-8씩)은 여유로 더한다.
"""

import json
import math
import os
import re
import sys

import numpy as np
from safetensors import safe_open


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
    rows = {}
    with safe_open(path, framework="pt") as f:
        keys = [k for k in f.keys() if re.search(r"(q_norm|k_norm)\.weight$", k)]
        for k in keys:
            # DiT 블록만. llm_adapter.blocks.N.self_attn... 도 같은 꼴이라 접두사로 거른다.
            m = re.search(r"(?:^|net\.)blocks\.(\d+)\.(\w+)\.(q_norm|k_norm)\.weight$", k)
            if k.startswith("llm_adapter") or ".llm_adapter." in k:
                continue
            if not m:
                print("skip", k)
                continue
            blk, attn, which = int(m.group(1)), m.group(2), m.group(3)
            w = f.get_tensor(k)
            rows.setdefault((attn, blk), {})[which] = w.float().numpy()

    out = {}
    margin = (1 + 2.0 ** -8) ** 2
    for attn in sorted({a for a, _ in rows}):
        per_block = []
        for blk in sorted(b for a, b in rows if a == attn):
            wq, wk = rows[(attn, blk)]["q_norm"], rows[(attn, blk)]["k_norm"]
            dh = wq.shape[0]
            half = dh // 2
            cs = math.sqrt(dh) * float(np.abs(wq).max()) * float(np.abs(wk).max())
            mq = np.maximum(np.abs(wq[:half]), np.abs(wq[half:]))
            mk = np.maximum(np.abs(wk[:half]), np.abs(wk[half:]))
            plane = math.sqrt(dh) * float((mq * mk).max())
            elem = math.sqrt(dh) * float(np.abs(wq * wk).max())
            # 무작위 방향일 때 점수 표준편차(가늠용): sqrt(sum(wq^2 wk^2)/dh)
            sigma = math.sqrt(float((wq ** 2 * wk ** 2).sum()) / dh)
            per_block.append({"block": blk, "dh": dh, "max_wq": float(np.abs(wq).max()),
                              "max_wk": float(np.abs(wk).max()), "cs_bound": cs * margin,
                              "plane_bound": plane * margin, "elem_bound": elem * margin, "sigma_random": sigma})
        out[attn] = per_block
        for key in ("cs_bound", "plane_bound", "elem_bound", "sigma_random"):
            vals = [r[key] for r in per_block]
            print(f"{attn:12s} {key:12s} max {max(vals):8.3f} min {min(vals):8.3f}")
    with open(os.path.expanduser("~/nkidnn/out/attention_bound.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({a: [(r["block"], round(r["cs_bound"], 2), round(r["plane_bound"], 2), round(r["elem_bound"], 2))
                          for r in v] for a, v in out.items()}))


if __name__ == "__main__":
    main()
