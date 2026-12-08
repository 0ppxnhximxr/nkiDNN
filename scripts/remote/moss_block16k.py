"""(CPU, 코어 없음) MOSS 2048²(16512토큰 = 16384 + 버킷 128) 결합 블록의 칩 출력(stages 칸 + head 묶음, 키 마스크)을
호스트 FP32 계약 계산과 대조한다.

입력: moss_trn2_pass.py pass --dump-blocks 12 13 39 40의 덤프(유효 토큰 [D, H·W + L] fp32). 블록 13(빠른 경로)과
40(일반 경로)의 입력은 같은 통과의 블록 12·39 칩 출력이다(실제 점수 분포).
계약: moss_wiring.attn_half_math + glu_half_math(배선의 타일 배치 가중치를 되돌린 것, 접은 변조, 커널 배치 RoPE 표),
FP32, 정확한 길이(채운 키 없이: 버킷의 키 마스크가 채운 키를 빼는 것과 같은 계산).
기준: 같은 입력의 기준 구현 블록(moss_image.JointBlock) FP32와 BF16(공식 BF16 정책: 잔차·변조·RoPE 표 bf16).
판정: 칩 대 계약의 갱신항 상대 오차, 칩의 FP32 기준 대비 오차 / BF16의 FP32 기준 대비 오차(커널 합격 기준 1.5배).

인자: 덤프 파일, 출력 json, [이미지 id], [스텝]."""
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.environ["NKIDNN_SRC"], "scripts", "remote"))
import moss_trn2_common as mc  # noqa: E402

import torch  # noqa: E402

from nkidnn.models.specs import moss_wiring as mw  # noqa: E402

dump_path, out_path = sys.argv[1], sys.argv[2]
image = sys.argv[3] if len(sys.argv) > 3 else "p062_2048x2048_s4003"
step = int(sys.argv[4]) if len(sys.argv) > 4 else 25
torch.set_num_threads(int(os.environ.get("BLOCK_THREADS", "8")))
PAIRS = ((12, 13), (39, 40))

dump = torch.load(dump_path, map_location="cpu", weights_only=True)
cap = mc.load_capture(image)
si = cap["steps"].index(step)
t = float(cap["timesteps"][si])
H, W = int(cap["x"].shape[-2]), int(cap["x"].shape[-1])
w = mc.make_wiring("fp32", "shared", buckets=128)          # CPU(장치로 옮기지 않는다)
ref = mc.load_ref(torch.bfloat16)                           # 기준 블록용(배선과 따로 읽은 것)
with torch.no_grad():
    m = w.fold_modulation(*w.host_modulation(torch.tensor([t])))
    mod16, _ = ref.modulation(torch.tensor([t]), 1, torch.device("cpu"))
    mod32, _ = copy.deepcopy(ref.modulation).float()(torch.tensor([t]), 1, torch.device("cpu"))
inv = torch.argsort(w._order)


def rel(a, b):
    return mc.rel_l2(a, b)


def contract_block(i, x, rope_T):
    def g(name):
        return getattr(w, f"b{i}_{name}")
    x = mw.attn_half_math(x, m["s1p_a"][i, 0], m["shift_a"][0], m["gate_a"][0], mw.untile(g("wq").float())[inv],
                          mw.untile(g("wk").float())[inv], mw.untile(g("wv").float()), g("qn"), g("kn"),
                          mw.untile(g("wo").float()), rope_T, w.heads, w.eps, w.eps, key_valid=None)
    wu, wg = mw.untile_glu(g("w1").float())
    return mw.glu_half_math(x, m["s1p_f"][i, 0], m["shift_f"][0], m["gate_f"][0], wu, wg, mw.untile(g("w2").float()),
                            betas=w.betas, eps=w.eps)


res = {"image": image, "step": step, "timestep": t, "grid": [H, W], "constants": {}, "rows": []}
for key_kind in ("cond", "uncond"):
    for prev, i in PAIRS:
        kin, kout = f"{image}|{step}|{key_kind}|{prev}", f"{image}|{step}|{key_kind}|{i}"
        if kin not in dump or kout not in dump:
            continue
        x, y_chip = dump[kin].float(), dump[kout].float()
        L = int(x.shape[1]) - H * W
        t0 = time.time()
        with torch.no_grad():
            rope_T = mw.rope_kernel_table(H, W, L, w.head_dim, w.rope_base, length=L)
            y_c = contract_block(i, x, rope_T)
            cos, sin = ref.rope(H, W, L)
            blk = ref.blocks[i]
            y16 = blk(x.t()[None].to(torch.bfloat16), cos.to(torch.bfloat16), sin.to(torch.bfloat16), mod16)[0]
            y16 = y16.float().t()
            b32 = copy.deepcopy(blk).float()
            y32 = b32(x.t()[None], cos, sin, mod32)[0].t()
            del b32
        upd = (y32 - x).norm()
        row = {"kind": key_kind, "block": i, "path": "fast" if w.c_self[i] is not None else "general",
               "constant": w.c_self[i], "L": L, "N_valid": int(x.shape[1]),
               "chip_vs_contract": rel(y_chip, y_c),
               "chip_vs_contract_update": float((y_chip - y_c).norm() / (y_c - x).norm()),
               "contract_vs_ref32": rel(y_c, y32),
               "chip_vs_ref32": rel(y_chip, y32), "bf16_vs_ref32": rel(y16, y32),
               "chip_update_rel": float((y_chip - y32).norm() / upd), "bf16_update_rel": float((y16 - y32).norm() / upd),
               "chip_finite": bool(torch.isfinite(y_chip).all()), "seconds": round(time.time() - t0, 1)}
        row["ratio"] = row["chip_vs_ref32"] / row["bf16_vs_ref32"]
        row["pass"] = row["ratio"] <= 1.5 and row["chip_finite"]
        res["rows"].append(row)
        mc.log(json.dumps(row))
res["all_pass"] = bool(res["rows"]) and all(r["pass"] for r in res["rows"])
mc.write_json(out_path, res)
mc.log(json.dumps({"all_pass": res["all_pass"], "rows": len(res["rows"])}))
