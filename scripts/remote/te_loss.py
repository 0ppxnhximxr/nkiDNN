"""te_time.py 결과(time_<tag>.json)에서 통과 시간의 손실 구성을 계산한다. 칩을 쓰지 않는다.

    python te_loss.py <time_*.json> [--gdn ours]

부품마다(부품마다 동기화한 분해, breakdown_ms) 행렬곱 연산량으로 이상 시간(BF16 피크 157.2 TFLOPS, 논리 코어 하나)을
계산하고 손실(= 시간 - 이상 시간)을 적는다. 동기화 분해는 호출마다 동기화 비용 o가 더 붙으므로, 부품 시간을
(동기화 시간 - 호출 수 × o)로 잡고 o는 그 합이 비동기 통과 시간(best_ms)과 같아지게 정한다(추정: o가 부품마다
같다고 본다). 연산량은 te_time.flops와 같은 모형이다:
선형층 13.837 GFLOP/토큰(GDN 층 24개: 투영 101.2 + 출력 33.6 MFLOP, attention 층 8개: 투영 83.9 + 출력 33.6,
FFN 32개 302.0), attention 65,536 · L(L + 1), GDN 핵심 24 × 32 head × L/128 × 33.6 MFLOP.
"""

import argparse
import json

PEAK = 157.2e12
MF = 1e6


def ideal_ms(part: str, L: int) -> float:
    """부품 이름(실행기 timing 키) -> 이상 시간(ms). 연산량 모형이 없는 부품(정규화, 전치, 호스트)은 0."""
    p = part
    if p.startswith("ffn(") or p.startswith("ffn "):
        f = 32 * 302.0 * MF * L
    elif p.startswith("gdn_proj"):
        f = 24 * 101.2 * MF * L
    elif p.startswith("attn_proj"):
        f = 8 * 83.9 * MF * L
    elif p.startswith("out_proj"):
        f = (24 + 8) * 33.6 * MF * L
    elif p.startswith("attention("):
        f = 65536.0 * L * (L + 1)
    elif p.startswith("gdn(") or p.startswith("gdn_core"):
        f = 24 * 32 * (-(-L // 128)) * 33.6 * MF
    else:
        f = 0.0
    return f / PEAK * 1e3


def n_calls(part: str) -> int:
    """통과 한 번에서 부품이 불리는 횟수(Qwen3.5-9B: 층 32개 = GDN 24 + attention 8)."""
    if part.startswith(("gdn_", "gdn(")):
        return 24
    if part.startswith(("attn_", "attention(")):
        return 8
    if part.startswith(("embed", "download", "final_norm")):
        return 1
    return 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--gdn", default=None, help="이 GDN 경로의 행만(ours|nkilib)")
    ap.add_argument("--impl", default=None,
                    help="이 번갈아 재기 이름의 행만(te_time의 impl: ours, nkilib, fused, compiler)")
    a = ap.parse_args()
    d = json.load(open(a.path, encoding="utf-8"))
    for r in d["rows"]:
        if a.gdn and r.get("gdn") != a.gdn:
            continue
        if a.impl and r.get("impl", r.get("gdn")) != a.impl:
            continue
        L, best = r["L"], r["best_ms"]
        bd = r["breakdown_ms"]
        tot = sum(bd.values())
        o = (tot - best) / sum(n_calls(k) for k in bd)
        print(f"== {r.get('impl', r.get('gdn'))} (gdn {r.get('gdn')}, proj {r.get('proj_norm', 'compiler')}) L {L}:"
              f" best {best:.1f} ms, util {r['util_best'] * 100:.1f}%"
              f" (synced sum {tot:.1f} ms, per-call sync cost {o:.3f} ms)")
        rows = []
        for k, v in bd.items():
            t = max(v - n_calls(k) * o, 0.0)
            ide = ideal_ms(k, L)
            rows.append((t - ide, k, t, ide))
        ideal_total = sum(x[3] for x in rows)
        for loss, k, t, ide in sorted(rows, reverse=True):
            print(f"   {k:<42} {t:8.1f} ms ({t / best * 100:5.1f}%)  ideal {ide:7.1f}  loss {loss:7.1f}"
                  f" ({loss / best * 100:5.1f}% of pass)  per call {t / n_calls(k):6.2f} ms")
        print(f"   ideal total {ideal_total:.1f} ms -> {ideal_total / best * 100:.1f}% of best")


if __name__ == "__main__":
    main()
