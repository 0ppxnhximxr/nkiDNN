"""K1-T6 확인: attn_front_fm의 키 마스크(key_mask, mask_tail). 마스크된 토큰의 k·v가 정확히 0이고 나머지가 그대로인가.

    # 시뮬레이터(WSL)
    NKIDNN_SRC=<트리> NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/k1_front_mask_check.py --mode sim <구성>...
    # 칩(인스턴스). 구성 하나 = 잠금 래퍼 호출 하나
    NKIDNN_SRC=<트리> bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh k1_front_mask_check.py --mode chip \
        <구성> [--neff-dir <폴더>]

구성: "<front 문제>|tail=<mask_tail>|pads=<샘플 0의 채움 수>/<샘플 1의 채움 수>...[|rms][|junk=<n>]"
    front 문제는 bench 드라이버(nkidnn/bench/drivers/front.py)의 기술자다(proj=qkv: 셀프 q·k·v, v는 토큰 우선).
    pads: 샘플 b의 마지막 pads[b]개 토큰이 채움(마스크 0). rms: 잔차 정규화를 RMSNorm으로(x_norm="rms", MOSS).
    junk=n: 꼬리 구간 바로 앞 n개 토큰의 마스크도 0으로 넘긴다. 커널은 꼬리 밖 값을 읽지 않아야 하므로(attention2_fm과 같은
    계약) 판정은 그 토큰을 유효로 본다.
판정(PASS 조건 넷):
    1. 마스크된 토큰(꼬리 안의 0)의 k 출력이 모두 ±0(bf16 비트에서 부호 비트를 뺀 값이 0).
    2. 같은 토큰의 v 출력이 모두 ±0.
    3. q 전체가 마스크 없는 실행과 바이트 동일.
    4. 유효 토큰의 k, v가 마스크 없는 실행과 바이트 동일.
    마스크 없는 실행의 마스크된 토큰 k·v가 0이 아닌 비율도 적는다(검사가 의미 있는지).
변형(--variant, 기대 FAIL. 판정은 늘 참 마스크로 한다):
    nomask  커널에 마스크를 주지 않는다.
    swap    샘플의 마스크 행을 뒤바꿔 넘긴다(샘플이 둘 이상이고 채움 수가 달라야 한다).
    short   mask_tail을 128(타일 하나) 짧게 넘긴다(채움이 tail - 128보다 길어야 드러난다).
    k만 0으로 하고 v는 두는 변형은 커널을 고친 사본 트리로 base를 돌린다(--expect fail).
--neff-dir를 주면(칩) NEFF를 <폴더>/nomask/<구성>/, <폴더>/mask/<구성>/에 남긴다(k1_time.py --tags nomask,mask로 번갈아 잰다).
결과는 JSON 한 줄(--out에 덧붙인다)과 사람이 읽는 줄. 종료 코드: 모든 줄이 기대와 맞으면 0.

드라이버 편입(V 트랙): front 기술자에 키 mask_tail·pads(·junk)를 더하고, kernel_call이 key_mask[B, L]과 mask_tail을 넘기고,
outputs_items 대신(또는 더해) 위 네 조건을 비트 판정 항목으로 넣으면 된다. 마스크 없는 실행이 기준이므로 드라이버는 같은
문제를 key_mask 없이 한 번 더 부른다. 틀린 변형 nomask·swap·short는 Wrong으로 그대로 옮긴다.
"""

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))
sys.path.insert(0, SRC)
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np  # noqa: E402

VARIANTS = ("base", "nomask", "swap", "short")


def _safe(name):
    return re.sub(r"[^A-Za-z0-9=._-]", "_", name)[:150]


def parse_case(spec):
    parts = spec.split("|")
    opts = {"rms": False, "junk": 0}
    for o in parts[1:]:
        if o == "rms":
            opts["rms"] = True
        else:
            k, v = o.split("=", 1)
            opts[k] = v
    return parts[0], int(opts["tail"]), [int(v) for v in opts["pads"].split("/")], opts["rms"], int(opts["junk"])


def build(spec):
    from nkidnn.bench.drivers._common import build_call
    from nkidnn.bench.problem import driver_module, parse
    prob, tail, pads, rms, junk = parse_case(spec)
    p = parse(prob)
    assert p.driver == "front" and p.proj == "qkv", "front:...,proj=qkv only"
    assert len(pads) == p.B, "one pad count per sample"
    m = driver_module(p.driver)
    x = m.make_inputs(p, np.random.default_rng(p.seed))
    call = build_call(m, p, x)
    if rms:
        call.kw["x_norm"] = "rms"
    L = p.L
    true_mask = np.ones((p.B, L), np.float32)      # 판정이 쓰는 마스크(꼬리 안의 채움만 0)
    for b, n in enumerate(pads):
        assert 0 <= n <= tail <= L
        true_mask[b, L - n:] = 0.0
    in_mask = true_mask.copy()                      # 커널에 넘기는 마스크(junk면 꼬리 밖에도 0)
    if junk:
        in_mask[:, L - tail - junk:L - tail] = 0.0
    return p, call, tail, true_mask, in_mask


def run(call, mode, art=None):
    """sim: nki.simulate. chip: TorchNeuron eager(추적·NEFF 캐시를 쓴다). chip + art: nki.execute로 NEFF를 art에 남긴다."""
    from nkidnn.bench.drivers._common import run_call
    if mode == "sim":
        return run_call(call, "sim")
    if art:
        os.makedirs(art, exist_ok=True)
        return run_call(call, "execute", art_dir=art)
    return run_call(call, "chip")


def _bits(a):
    a = np.asarray(a)
    assert a.dtype.itemsize == 2, a.dtype
    return a.view(np.uint16)


def judge(p, outs0, outs1, true_mask):
    """outs0: 마스크 없는 실행, outs1: 마스크 실행. 반환 (verdict, 세부)."""
    B, L, F = p.B, p.L, p.F
    q0, k0, v0 = (_bits(o) for o in outs0)
    q1, k1, v1 = (_bits(o) for o in outs1)
    kk0 = k0.reshape(B, F, L)
    kk1 = k1.reshape(B, F, L)
    vv0 = v0.reshape(L, B, F)
    vv1 = v1.reshape(L, B, F)
    pad = true_mask == 0                                       # [B, L]
    k_pad1 = kk1.transpose(0, 2, 1)[pad]                       # [n_pad, F]
    v_pad1 = vv1.transpose(1, 0, 2)[pad]
    k_pad0 = kk0.transpose(0, 2, 1)[pad]
    v_pad0 = vv0.transpose(1, 0, 2)[pad]
    val = ~pad
    d = {
        "n_pad": int(pad.sum()),
        "k_pad_nonzero": int(((k_pad1 & 0x7FFF) != 0).sum()),
        "v_pad_nonzero": int(((v_pad1 & 0x7FFF) != 0).sum()),
        "q_diff": int((q0 != q1).sum()),
        "k_valid_diff": int((kk0.transpose(0, 2, 1)[val] != kk1.transpose(0, 2, 1)[val]).sum()),
        "v_valid_diff": int((vv0.transpose(1, 0, 2)[val] != vv1.transpose(1, 0, 2)[val]).sum()),
        "unmasked_kv_pad_nonzero_frac": round(float(((k_pad0 & 0x7FFF) != 0).mean() if k_pad0.size else 0.0), 4),
        "unmasked_v_pad_nonzero_frac": round(float(((v_pad0 & 0x7FFF) != 0).mean() if v_pad0.size else 0.0), 4),
        "k_pad_neg_zero": int((k_pad1 == 0x8000).sum()),
        "v_pad_neg_zero": int((v_pad1 == 0x8000).sum()),
    }
    ok = (d["k_pad_nonzero"] == 0 and d["v_pad_nonzero"] == 0 and d["q_diff"] == 0 and d["k_valid_diff"] == 0
          and d["v_valid_diff"] == 0)
    return ("PASS" if ok else "FAIL"), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--mode", choices=("sim", "chip"), default="sim")
    ap.add_argument("--variants", default="base")
    ap.add_argument("--expect", choices=("auto", "pass", "fail"), default="auto",
                    help="auto: base는 PASS, 나머지 변형은 FAIL")
    ap.add_argument("--neff-dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    bad = 0
    for spec in a.cases:
        p, call, tail, true_mask, in_mask = build(spec)
        t0 = time.time()
        art0 = os.path.join(a.neff_dir, "nomask", _safe(spec)) if a.neff_dir else None
        outs0 = run(call, a.mode, art0)
        t_nomask = round(time.time() - t0, 1)
        for var in a.variants.split(","):
            assert var in VARIANTS, var
            c = type(call)(call.kernel, dict(call.args), dict(call.kw))
            km = in_mask
            mt = tail
            if var == "swap":
                assert p.B >= 2
                km = np.ascontiguousarray(in_mask[::-1])
            if var == "short":
                mt = tail - 128
                assert mt > 0
            if var != "nomask":
                c.kw["key_mask"] = km
                c.kw["mask_tail"] = mt
            t1 = time.time()
            art1 = os.path.join(a.neff_dir, "mask", _safe(spec)) if (a.neff_dir and var == "base") else None
            outs1 = run(c, a.mode, art1)
            verdict, d = judge(p, outs0, outs1, true_mask)
            want = a.expect.upper() if a.expect != "auto" else ("PASS" if var == "base" else "FAIL")
            ok = verdict == want
            bad += not ok
            rec = {"case": spec, "variant": var, "mode": a.mode, "src": SRC, "verdict": verdict, "want": want,
                   "ok": ok, **d, "sec_nomask": t_nomask, "sec": round(time.time() - t1, 1)}
            print(("OK  " if ok else "BAD ") + f"{verdict} (want {want}) {spec} [{var}] " + " ".join(
                f"{k}={v}" for k, v in d.items()), flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
