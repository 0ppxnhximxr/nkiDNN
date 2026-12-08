"""T-T3: 텍스트 인코더 Trn2 경로(nkidnn.models.te_runner)의 정확성. 인스턴스에서 잠금 래퍼로 부른다.

    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/te/remote/te_check.py <명령> [인자]

명령:
  layers   층 단위 국소 대조: C32 층별 출력 i를 장치의 층 i에 넣고 나온 값을 C32 층 i+1과 비교한다.
           같은 입력으로 우리 기준 구현(CPU)의 FP32(기준 확인)와 bf16 모드(잔차 fp32 / bf16)도 돌려 BF16 폭을 같이 적는다.
  full     프롬프트마다 한 번 통과: C_trn 대 C32(우리 T-T1 CPU FP32 HF), C16(R 트랙의 A10 BF16 HF) 대 C32.
           판정(스펙 8.1, 판정 23·35): C_trn ≤ 1.5 × C16. 길이 구간(L ≤ 512, L ≥ 1000)별로 적고, 긴 쪽은
           "C16보다 나쁘지 않다(1.0배 이하)"를 함께 적는다. --layer-ids의 프롬프트는 층별 진단(C32 층별 대비,
           CPU BF16 층별 오차와 나란히).
  bucket   버킷 대조: 같은 프롬프트를 두 버킷(bucket_for(L)과 그다음 버킷)으로 돌린 유효 토큰 상대 L2 ≤
           0.1 × C16의 C32 대비 오차. 채운 토큰 출력이 유한한지도 본다.
  wrong    일부러 틀린 실행기(RoPE 방향 반대, attention causal 끔, conv 탭 역순, q·gate 뒤바꿈, 그리고 GDN 경로에
           맞춘 변형: --gdn ours면 커널 소스 변형(청크 사이 상태 감쇠 누락, causal 마스크 열기, head 공유 방향,
           β = 1), --gdn nkilib이면 β = 1. --proj-norm fused면 투영 앞 RMSNorm에 (1+w) 대신 w)가 full 판정에서
           걸러지는지.
모든 명령은 --gdn ours|nkilib(기본 ours, T-T6)로 GDN 경로를 고른다.

입력(TE_OUT, 기본 ~/nkidnn/out/te): prompts.json(T-T1), c32/(C32), c32_layers/, c16cpu_layers/(CPU BF16 층별),
c16a10/(R 트랙의 C16, moss_common.save_cond 형식). 가중치 TE_MODEL(기본 ~/models/moss_image)/text_encoder.
결과: TE_OUT/check_<명령>.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from nkidnn.models import qwen35_text as qt  # noqa: E402
from nkidnn.models import te_runner as tr  # noqa: E402

MODEL = Path(os.path.expanduser(os.environ.get("TE_MODEL", "~/models/moss_image")))
TE_DIR = MODEL / "text_encoder"
OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))
torch.set_num_threads(int(os.environ.get("TE_THREADS", "4")))


def log(*a):
    print(*a, flush=True)


def rel(a, b) -> float:
    a = a.detach().double()
    b = b.detach().double()
    n = b.norm()
    return float((a - b).norm() / n) if n > 0 else float((a - b).norm())


def compare(out, ref) -> dict:
    o, r = out.detach().double(), ref.detach().double()
    tok = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    w = int(tok.argmax())
    return {"rel": rel(o, r), "rel_excl0": rel(o[1:], r[1:]) if o.shape[0] > 1 else None,
            "worst_token_rel": float(tok[w]), "worst_token": w, "finite": bool(torch.isfinite(out).all())}


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def load_prompts(ids_arg=None):
    rows = json.loads((OUT / "prompts.json").read_text())["prompts"]
    if not ids_arg:
        return rows
    if ids_arg.startswith("L:"):
        out = []
        for t in (int(s) for s in ids_arg[2:].split(",")):
            best = min(rows, key=lambda r: abs(r["L"] - t))
            if best not in out:
                out.append(best)
        return out
    by = {r["id"]: r for r in rows}
    return [by[s] for s in ids_arg.split(",")]


def c32(r):
    rec = torch.load(OUT / "c32" / f"{r['id']}.pt", weights_only=True)
    assert rec["token_sha256"] == r["token_sha256"], r["id"]
    return rec["hidden"]


def c16(r):
    """R 트랙의 A10 BF16 조건(embeds [1, L, D] bf16). 토큰 해시는 R의 index.json으로 대조한다."""
    idx = json.loads((OUT / "c16a10" / "index.json").read_text())["conds"]
    info = idx[r["id"]]
    assert info["token_sha256"] == r["token_sha256"], r["id"]
    rec = torch.load(OUT / "c16a10" / f"{r['id']}.pt", weights_only=True)
    return rec["embeds"][0]


def env(runner=None) -> dict:
    import hashlib
    h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    d = {"te_runner_sha256": h(tr.__file__), "qwen35_text_sha256": h(qt.__file__),
         "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES"), "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
         "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if runner is not None:
        d.update(device_weight_gib=runner.device_weight_bytes / 2 ** 30, load_seconds=round(runner.load_seconds, 1),
                 buckets=list(runner.buckets), gdn=runner.gdn_impl, gdn_conv=runner.gdn_conv,
                 gdn_rstd=runner.gdn_rstd, proj_norm=runner.proj_norm_impl)
        try:
            from nkidnn.kernels import gdn as gk
            d["gdn_kernel_sha256"] = h(gk.__file__)
        except ImportError:
            pass
    return d


GDN_OPTS = {}      # main()이 --gdn-conv, --gdn-rstd, --proj-norm을 넣는다


def make_runner(only_layers=None, buckets=tr.DEFAULT_BUCKETS, gdn="ours"):
    """검사용 실행기. 결과 캐시는 끈다(틀린 변형이 가중치를 제자리에서 바꾸므로 캐시가 예전 출력을 돌려줄 수 있다)."""
    cfg, state = qt.load_weights(TE_DIR, torch.bfloat16)
    r = tr.TeRunner(TE_DIR, cfg=cfg, state=state, only_layers=only_layers, buckets=buckets, gdn=gdn, cache_size=0,
                    **GDN_OPTS)
    log(f"runner loaded in {r.load_seconds:.1f}s, device weights {r.device_weight_bytes / 2 ** 30:.2f} GiB, gdn {gdn}"
        f" {GDN_OPTS}")
    return r, cfg, state


# --------------------------------------------------------------------------- layers


def ref_one_layer(cfg, state, i, x_in, dtype, residual_dtype):
    """우리 기준 구현으로 층 i 하나(입력 잔차 x_in [L, D] fp32) -> 층 i 출력(마지막 정규화 전) fp32."""
    c1 = dataclasses.replace(cfg, layers=1, layer_types=(cfg.layer_types[i],))
    sub = {"embed_tokens.weight": state["embed_tokens.weight"], "norm.weight": state["norm.weight"]}
    pre = f"layers.{i}."
    for k, v in state.items():
        if k.startswith(pre):
            sub["layers.0." + k[len(pre):]] = v.to(dtype)
    m = qt.Qwen35Text(c1, sub, dtype=dtype, residual_dtype=residual_dtype)
    got = {}

    def tap(name, layer, value):
        if name == "layer_out":
            got["x"] = value.float().clone()
    m.forward(None, inputs_embeds=x_in, tap=tap)
    return got["x"]


def cmd_layers(args):
    r = load_prompts(args.id)[0]
    layers = [int(s) for s in args.layers.split(",")]
    lp = OUT / "c32_layers" / f"{r['id']}.pt"
    c32l = torch.load(lp, weights_only=True)["layers"]           # [33, L, D]
    runner, cfg, state = make_runner(only_layers=set(layers), gdn=args.gdn)
    rows = []
    for i in layers:
        x_in = c32l[i]
        want = c32l[i + 1]
        t0 = time.time()
        timing = {}
        dev = runner.forward(r["ids"], x_in=x_in, start=i, layers=1, timing=timing)
        sec = time.time() - t0
        ref32 = ref_one_layer(cfg, state, i, x_in, torch.float32, None)
        refb_r32 = ref_one_layer(cfg, state, i, x_in, torch.bfloat16, torch.float32)
        refb_rb = ref_one_layer(cfg, state, i, x_in, torch.bfloat16, None)
        # 층이 더한 몫(출력 - 입력)으로도 본다: 잔차가 크면 출력 전체의 상대 오차는 작게 보인다.
        upd = want - x_in
        row = {"layer": i, "type": cfg.layer_types[i], "L": r["L"], "bucket": tr.bucket_for(r["L"], runner.buckets),
               "trn_vs_c32": rel(dev, want), "trn_update_rel": rel(dev - x_in, upd),
               "ref32_vs_c32": rel(ref32, want),
               "bf16_res32_update_rel": rel(refb_r32 - x_in, upd), "bf16_resbf16_update_rel": rel(refb_rb - x_in, upd),
               "finite": bool(torch.isfinite(dev).all()), "seconds_first_call": round(sec, 1),
               "timing": {k: round(v * 1e3, 2) for k, v in timing.items()}}
        row["update_ratio_to_bf16_res32"] = row["trn_update_rel"] / row["bf16_res32_update_rel"]
        rows.append(row)
        log(f"layer {i:2d} {row['type'][:4]}: trn update rel {row['trn_update_rel']:.3e}"
            f" | bf16(res32) {row['bf16_res32_update_rel']:.3e} bf16(resbf16) {row['bf16_resbf16_update_rel']:.3e}"
            f" | ratio {row['update_ratio_to_bf16_res32']:.2f} | ref32 {row['ref32_vs_c32']:.1e} | {sec:.1f}s")
    write_json(OUT / f"check_layers_{r['id']}.json", {"env": env(runner), "prompt": r["id"], "rows": rows})


# --------------------------------------------------------------------------- full


def band(L):
    return "short(<=512)" if L <= 512 else ("long(>=1000)" if L >= 1000 else "mid")


def run_full(runner, prompts, layer_ids=(), label="trn"):
    rows = []
    for r in prompts:
        want_layers = r["id"] in layer_ids
        t0 = time.time()
        res = runner.forward(r["ids"], layer_outputs=want_layers)
        sec = time.time() - t0
        out, lay = res if want_layers else (res, None)
        ref = c32(r)
        e16 = compare(c16(r), ref)
        et = compare(out, ref)
        row = {"id": r["id"], "L": r["L"], "band": band(r["L"]), "bucket": tr.bucket_for(r["L"], runner.buckets),
               "trn_vs_c32": et, "c16_vs_c32": e16, "ratio": et["rel"] / e16["rel"],
               "ratio_excl0": (et["rel_excl0"] / e16["rel_excl0"]) if r["L"] > 1 else None,
               "seconds": round(sec, 2),
               "out_sha256": hashlib.sha256(out.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()}
        row["pass_1.5"] = bool(et["finite"] and row["ratio"] <= 1.5)
        row["meets_1.0"] = bool(et["finite"] and row["ratio"] <= 1.0)
        if want_layers:
            l32 = torch.load(OUT / "c32_layers" / f"{r['id']}.pt", weights_only=True)["layers"]
            lb = OUT / "c16cpu_layers" / f"{r['id']}.pt"
            l16 = torch.load(lb, weights_only=True)["layers"].float() if lb.exists() else None
            row["layer_diag"] = [{"index": k, "trn_vs_c32": rel(lay[k], l32[k]),
                                  "cpu_bf16_vs_c32": rel(l16[k], l32[k]) if l16 is not None else None}
                                 for k in range(l32.shape[0])]
        rows.append(row)
        log(f"[{label}] {r['id']:>9} L {r['L']:>4} b{row['bucket']:>4}: C_trn {et['rel']:.4e} (excl0 {et['rel_excl0']})"
            f" | C16 {e16['rel']:.4e} | ratio {row['ratio']:.3f} {'PASS' if row['pass_1.5'] else 'FAIL'}"
            f" | worst tok {et['worst_token_rel']:.3e}@{et['worst_token']} | {sec:.2f}s")
    return rows


def summarize(rows):
    import math
    out = {}
    for b in ("short(<=512)", "mid", "long(>=1000)"):
        rs = [r for r in rows if r["band"] == b]
        if not rs:
            continue
        ratios = [r["ratio"] for r in rs]
        out[b] = {"n": len(rs), "pass_1.5": sum(r["pass_1.5"] for r in rs), "meets_1.0": sum(r["meets_1.0"] for r in rs),
                  "ratio_max": max(ratios), "ratio_geomean": math.exp(sum(math.log(x) for x in ratios) / len(ratios))}
    out["all_pass_1.5"] = all(r["pass_1.5"] for r in rows)
    return out


def cmd_full(args):
    prompts = load_prompts(args.ids)
    runner, _, _ = make_runner(buckets=tuple(int(b) for b in args.buckets.split(",")), gdn=args.gdn)
    layer_ids = set(s for s in (args.layer_ids or "").split(",") if s)
    rows = run_full(runner, prompts, layer_ids)
    summ = summarize(rows)
    log(json.dumps(summ))
    write_json(OUT / f"check_full{args.tag}.json", {"env": env(runner), "rows": rows, "summary": summ})


# --------------------------------------------------------------------------- bucket


def leak_test(runner, ids, L, bucket, gen, o1=None):
    """같은 버킷에서 채운 자리의 토큰을 무작위로 바꾸거나(중립화 유지) 채운 토큰의 a, b를 그대로 둬도(중립화 끔)
    유효 토큰 출력이 비트까지 같은지. o1: 채운 토큰 0으로 낸 출력(없으면 여기서 낸다)."""
    if o1 is None:
        o1 = runner.forward(ids, bucket=bucket)
    rnd = torch.randint(0, runner.cfg.vocab, (bucket - L,), generator=gen)
    o_rnd = runner.forward(ids, bucket=bucket, pad_ids=rnd)
    o_open = runner.forward(ids, bucket=bucket, pad_ids=rnd, neutral_pad=False)
    return {"random_pad_tokens_bitwise_equal": bool(torch.equal(o_rnd, o1)),
            "gates_not_neutralized_bitwise_equal": bool(torch.equal(o_open, o1)),
            "random_pad_rel": rel(o_rnd, o1), "gates_open_rel": rel(o_open, o1)}


def cmd_bucket(args):
    """버킷 대조.

    (1) 누출: 같은 버킷에서 채운 자리의 토큰을 바꾸거나(0 / 무작위) 채운 토큰의 a, b를 그대로 둬도(g·β 중립화 끔)
        유효 토큰 출력이 비트까지 같아야 한다(모든 단계가 causal이거나 토큰별이고, 행렬 크기는 같다).
    (2) 버킷 사이: bucket_for(L)과 그다음 버킷의 유효 토큰 상대 L2와, 둘 각각의 C32 대비 오차. 플랜의 문턱
        0.1 × (C16의 C32 대비 오차)도 적는다. 버킷 길이가 바뀌면 커널의 타일 나눔이 바뀌어 bf16 반올림 자리가
        달라질 수 있으므로, 두 결과가 처음 갈리는 층을 같이 적는다."""
    prompts = load_prompts(args.ids)
    bks = tuple(int(b) for b in args.buckets.split(","))
    runner, _, _ = make_runner(buckets=bks, gdn=args.gdn)
    gen = torch.Generator().manual_seed(0)
    rows = []
    for r in prompts:
        b1 = tr.bucket_for(r["L"], bks)
        b2 = min(b for b in bks if b > b1) if any(b > b1 for b in bks) else b1 + 128
        o1, l1 = runner.forward(r["ids"], bucket=b1, layer_outputs=True)
        leak = leak_test(runner, r["ids"], r["L"], b1, gen, o1) if b1 > r["L"] else {}
        o2, l2 = runner.forward(r["ids"], bucket=b2, layer_outputs=True)
        ref = c32(r)
        e16 = rel(c16(r), ref)
        d = rel(o2, o1)
        lay = [rel(l2[k], l1[k]) for k in range(l1.shape[0])]
        first = next((k for k, x in enumerate(lay) if x > 0), None)
        row = {"id": r["id"], "L": r["L"], "bucket_a": b1, "bucket_b": b2, **leak,
               "leak_pass": all(v for k, v in leak.items() if k.endswith("bitwise_equal")) if leak else None,
               "rel_between_buckets": d, "c16_vs_c32": e16, "plan_limit": 0.1 * e16,
               "plan_pass": bool(d <= 0.1 * e16), "trn_a_vs_c32": rel(o1, ref), "trn_b_vs_c32": rel(o2, ref),
               "ratio_a": rel(o1, ref) / e16, "ratio_b": rel(o2, ref) / e16,
               "first_diverging_layer_index": first, "layer_rel_between_buckets": lay}
        rows.append(row)
        log(f"{r['id']:>9} L {r['L']:>4}: leak test {leak if leak else '(no pads)'}")
        log(f"{'':>9}          bucket {b1} vs {b2}: {d:.3e} (plan limit {0.1 * e16:.3e}"
            f" {'PASS' if row['plan_pass'] else 'FAIL'}); vs C32 {row['trn_a_vs_c32']:.3e} / {row['trn_b_vs_c32']:.3e}"
            f" (ratio to C16 {row['ratio_a']:.2f} / {row['ratio_b']:.2f}); first diverging layer index {first}"
            f" (rel there {lay[first] if first is not None else 0:.2e})")
    write_json(OUT / "check_bucket.json", {"env": env(runner), "rows": rows,
                                           "leak_pass": all(x["leak_pass"] in (True, None) for x in rows),
                                           "plan_pass": all(x["plan_pass"] for x in rows)})


# 부품 출력에서 토큰 축(유효 토큰을 잘라 비교할 축). 튜플 출력은 원소마다.
TOKEN_AXIS = {
    "norm1(compiler)": 1, "gdn_proj(gemm_fm)": 1, "gdn_conv1d(nkilib)": 2, "gdn_prep(compiler)": (2, 2, 2, 2, 2),
    "gdn_core(nkilib gdn_cte)": 2, "gdn_post(compiler)": 1, "gdn(ours gdn_fused_fm)": 1, "gdn(ours gdn_fused_fm, conv fused)": 1,
    "attn_proj(gemm_fm)": 1, "gdn_proj(attn_front_fm rms)": 1, "attn_proj(attn_front_fm rms)": 1,
    "attn_prep(compiler)": (2, 2, 1), "attention(nkilib attention_cte)": 2, "attn_post(compiler)": 1,
    "out_proj+residual(attn_back_fm)": 1, "norm2+transpose(compiler)": 1, "ffn(nkilib mlp)": 1,
    "ffn_residual+transpose(compiler)": 1,
}


def cmd_diag(args):
    """두 버킷에서 같은 층 하나를 같은 입력(C32 층별 출력)으로 돌려 부품마다 유효 토큰 출력을 비교한다.
    앞 부품이 모두 비트까지 같은데 처음 달라지는 부품이 버킷에 따라 반올림이 달라지는 곳이다."""
    r = load_prompts(args.id)[0]
    layers = [int(s) for s in args.layers.split(",")]
    bks = [int(b) for b in args.buckets.split(",")]
    c32l = torch.load(OUT / "c32_layers" / f"{r['id']}.pt", weights_only=True)["layers"]
    runner, cfg, _ = make_runner(only_layers=set(layers), buckets=tuple(bks), gdn=args.gdn)
    L = r["L"]
    rows = []
    for i in layers:
        caps = []
        for b in bks:
            cap = {}
            runner.forward(r["ids"], bucket=b, x_in=c32l[i], start=i, layers=1, capture=cap)
            caps.append(cap)
        parts = []
        for name in caps[0]:
            ax = TOKEN_AXIS.get(name)
            if ax is None:
                continue
            a, b = caps[0][name], caps[1][name]
            if not isinstance(a, (tuple, list)):
                a, b, ax = (a,), (b,), (ax,)
            diffs = []
            for ta, tb, k in zip(a, b, ax):
                if isinstance(ta, (tuple, list)):
                    ta, tb = ta[0], tb[0]
                ta = ta.float().cpu().narrow(k, 0, L)
                tb = tb.float().cpu().narrow(k, 0, L)
                diffs.append({"bitwise_equal": bool(torch.equal(ta, tb)), "rel": rel(tb, ta),
                              "max_abs": float((tb - ta).abs().max())})
            parts.append({"part": name, "outputs": diffs})
            log(f"layer {i} {name:<40} " + " | ".join(
                f"{'same' if d['bitwise_equal'] else 'DIFF'} rel {d['rel']:.2e}" for d in diffs))
        rows.append({"layer": i, "type": cfg.layer_types[i], "parts": parts})
    write_json(OUT / f"check_diag_{r['id']}.json", {"env": env(runner), "prompt": r["id"], "buckets": bks,
                                                    "rows": rows})


# --------------------------------------------------------------------------- wrong


def gdn_kernel_mutant(pairs, name):
    """nkidnn/kernels/gdn.py 소스의 글귀들(각각 정확히 한 번 있어야 한다)을 바꾼 모듈의 gdn_fused_fm. 임시 파일로 써서
    불러온다."""
    import importlib.util
    import tempfile
    from nkidnn.kernels import gdn as gk
    src = Path(gk.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        if src.count(old) != 1:
            raise RuntimeError(f"gdn mutant snippet count {src.count(old)} != 1: {old!r}")
        src = src.replace(old, new)
    path = Path(tempfile.mkdtemp(prefix="gdn_mut_")) / f"gdn_mut_{name}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"gdn_mut_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.gdn_fused_fm


CAUSAL_OPEN = (("op1=nl.multiply, operand1=UINC)", "op1=nl.multiply, operand1=ONES)"),)


def cmd_wrong(args):
    """실행기를 일부러 틀리게 만든 변형. 같은 올린 가중치를 쓰고 변형마다 원래대로 되돌린다.
    GDN 변형은 실행기 경로에 맞춘다: gdn=ours면 커널 소스를 고친 변형(청크 사이 상태 감쇠 누락, causal 마스크 열기,
    head 공유 방향, β = 1)을 runner.gdn_kernel에 끼우고, gdn=nkilib이면 예전 컴파일러 경로 β = 1 변형을 쓴다."""
    prompts = load_prompts(args.ids)
    runner, cfg, _ = make_runner(buckets=tuple(int(b) for b in args.buckets.split(",")), gdn=args.gdn)
    import importlib
    ac_mod = importlib.import_module("nkilib.core.attention.attention_cte")

    orig_glue = dict(tr.GLUE)
    orig_attn_cte = ac_mod.attention_cte
    orig_gdn_kernel = runner.gdn_kernel

    def reset():
        tr.GLUE.clear()
        tr.GLUE.update(orig_glue)
        runner._glue.clear()
        runner._rope.clear()
        ac_mod.attention_cte = orig_attn_cte
        runner.gdn_kernel = orig_gdn_kernel

    def gdn_src(name, *pairs):
        def apply():
            runner.gdn_kernel = gdn_kernel_mutant(pairs, name)
        return apply

    def m_rope_direction():
        f = orig_glue["attn_prep"]
        tr.GLUE["attn_prep"] = lambda q, k, v, qs, ks, cos, sin, *a: f(q, k, v, qs, ks, cos, -sin, *a)

    def m_causal_off():
        class _NoCausal:
            def __getitem__(self, grid):
                return lambda *a, **kw: orig_attn_cte[grid](*a, **{**kw, "causal_mask": False})
        ac_mod.attention_cte = _NoCausal()

    def m_beta_one():
        f = orig_glue["gdn_prep"]

        def g(*a):
            q, k, v, gg, beta = f(*a)
            return q, k, v, gg, torch.ones_like(beta)
        tr.GLUE["gdn_prep"] = g

    def m_gate_is_q():
        tr.GLUE["attn_post"] = lambda o, gate: orig_glue["attn_post"](o, o.reshape(gate.shape))

    def m_conv_reversed():
        for lw in runner.layers:
            if lw is not None and lw["type"] == "linear_attention":
                lw["conv"] = lw["conv"].flip(1).contiguous()

    def undo_conv():
        m_conv_reversed()

    saved_n1 = [lw["n1_row"] if lw is not None else None for lw in runner.layers]

    def m_proj_norm_w_not_1p():
        """투영 앞 RMSNorm에 (1 + w) 대신 w를 넘긴다(0 중심 가중치를 그대로 쓰는 실수)."""
        for lw in runner.layers:
            if lw is not None:
                lw["n1_row"] = lw["n1_row"] - 1.0

    def undo_n1():
        for lw, v in zip(runner.layers, saved_n1):
            if lw is not None:
                lw["n1_row"] = v

    mutants = [("rope_direction", m_rope_direction, None), ("attention_causal_off", m_causal_off, None),
               ("attn_gate_uses_attention_output", m_gate_is_q, None), ("conv_taps_reversed", m_conv_reversed, undo_conv)]
    if runner.proj_norm_impl == "fused":
        mutants.append(("proj_rmsnorm_w_instead_of_1p_w", m_proj_norm_w_not_1p, undo_n1))
    if args.gdn == "nkilib":
        mutants.insert(2, ("gdn_beta_one", m_beta_one, None))
    else:
        mutants += [
            # 청크 사이 상태 감쇠 e^{Γ_C}를 빼먹는다
            ("gdn_state_decay_missing", gdn_src("decay", ('operand0=ch["e_tot"][0:D, j:j + 1], op1=nl.add',
                                                          "operand0=1.0, op1=nl.add")), None),
            # 청크 안 q·k 점수의 causal 마스크 [s ≤ r]를 연다
            ("gdn_causal_mask_open", gdn_src("causal", *CAUSAL_OPEN), None),
            # v head -> k head를 h // rep(이웃한 v head가 k head 하나) 대신 h % nk(번갈아)로
            ("gdn_head_share_mod", gdn_src(
                "share", ("khs = sorted(set((h0 + j) // rep for j in grp))",
                          'khs = sorted(set(kh0 + j % k["nk"] for j in grp))'),
                ("khj = {j: (h0 + j) // rep for j in grp}", 'khj = {j: kh0 + j % k["nk"] for j in grp}')), None),
            # β = 1(유효 토큰)
            ("gdn_beta_one", gdn_src("beta", ("nisa.tensor_tensor(dst=b_all, data1=sg, data2=val, op=nl.multiply)",
                                              "nisa.tensor_tensor(dst=b_all, data1=val, data2=val, op=nl.multiply)")),
             None)]
    rows = []
    control = run_full(runner, prompts, label="control")
    for name, apply, undo in mutants:
        runner._glue.clear()                 # 컴파일해 둔 함수를 버려야 바꾼 함수가 쓰인다
        apply()
        try:
            res = run_full(runner, prompts, label=name)
        finally:
            if undo:
                undo()
            reset()
        applied = any(a["trn_vs_c32"]["rel"] != b["trn_vs_c32"]["rel"] for a, b in zip(res, control))
        caught = applied and any(not x["pass_1.5"] for x in res)
        rows.append({"mutant": name, "applied": applied, "caught": caught,
                     "ratios": {x["id"]: x["ratio"] for x in res},
                     "rels": {x["id"]: x["trn_vs_c32"]["rel"] for x in res}})
        log(f"mutant {name}: {'caught' if caught else 'NOT caught'}{'' if applied else ' (NOT APPLIED: same output)'}")
    leak_rows = []
    padded = next((x for x in prompts if tr.bucket_for(x["L"], runner.buckets) > x["L"]), None)
    if args.gdn != "nkilib" and padded is not None:
        # 버킷 대조(누출 검사) 자체의 검증: 청크 안 causal 마스크를 연 변형에서 누출 검사가 걸려야 한다(T-T6 리뷰
        # 권고 3. 중립화를 끈 경우에서 드러난다). 원래 커널은 걸리지 않아야 한다.
        for label, kernel in (("control", orig_gdn_kernel), ("gdn_causal_mask_open", None)):
            r = padded
            b1 = tr.bucket_for(r["L"], runner.buckets)
            runner.gdn_kernel = kernel if kernel is not None else gdn_kernel_mutant(CAUSAL_OPEN, "causal_leak")
            try:
                lk = leak_test(runner, r["ids"], r["L"], b1, torch.Generator().manual_seed(0))
            finally:
                reset()
            leaked = not (lk["random_pad_tokens_bitwise_equal"] and lk["gates_not_neutralized_bitwise_equal"])
            leak_rows.append({"kernel": label, "id": r["id"], "L": r["L"], "bucket": b1, **lk, "leak_detected": leaked})
            log(f"leak test [{label}] {r['id']} L {r['L']} b{b1}: random pads rel {lk['random_pad_rel']:.3e}, "
                f"gates open rel {lk['gates_open_rel']:.3e} -> {'LEAK' if leaked else 'no leak'}")
    after = run_full(runner, prompts, label="control-after")
    same = all(a["trn_vs_c32"]["rel"] == b["trn_vs_c32"]["rel"] for a, b in zip(control, after))
    leak_ok = all(x["leak_detected"] == (x["kernel"] != "control") for x in leak_rows)
    write_json(OUT / "check_wrong.json", {"env": env(runner), "control": control, "control_after": after,
                                          "control_unchanged": same, "rows": rows, "leak_rows": leak_rows,
                                          "leak_check_ok": leak_ok,
                                          "all_caught": all(x["caught"] for x in rows)})
    log(f"wrong: {sum(x['caught'] for x in rows)}/{len(rows)} caught, control unchanged after restore: {same}"
        + (f", leak test catches the causal-mask mutant and passes the control: {leak_ok}" if leak_rows else ""))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("layers")
    a.add_argument("--id", default="L:512")
    a.add_argument("--layers", default="0,3")
    a = sp.add_parser("full")
    a.add_argument("--ids", default=None)
    a.add_argument("--layer-ids", default="p062,p512")
    a.add_argument("--buckets", default=",".join(map(str, tr.DEFAULT_BUCKETS)))
    a.add_argument("--tag", default="")
    a = sp.add_parser("bucket")
    a.add_argument("--ids", default="neg_empty,p062,p150,p512")
    a.add_argument("--buckets", default=",".join(map(str, tr.DEFAULT_BUCKETS)))
    a = sp.add_parser("diag")
    a.add_argument("--id", default="p062")
    a.add_argument("--layers", default="0,3")
    a.add_argument("--buckets", default="128,256")
    a = sp.add_parser("wrong")
    a.add_argument("--ids", default="p062,p512")
    a.add_argument("--buckets", default=",".join(map(str, tr.DEFAULT_BUCKETS)))
    for a in sp.choices.values():
        a.add_argument("--gdn", default="ours", choices=("ours", "nkilib"),
                       help="GDN 경로: ours(gdn_fused_fm) 또는 nkilib(예전 경로)")
        a.add_argument("--gdn-conv", default="fused", choices=("fused", "nkilib"))
        a.add_argument("--gdn-rstd", default="lnexp", choices=("lnexp", "gpsimd"))
        a.add_argument("--proj-norm", default="compiler", choices=("fused", "compiler"),
                       help="층 입력 RMSNorm과 투영: compiler(기본, 컴파일러 RMSNorm + gemm_fm) "
                            "또는 fused(attn_front_fm x_norm=rms)")
    args = p.parse_args()
    GDN_OPTS.update(gdn_conv=args.gdn_conv, gdn_rstd=args.gdn_rstd, proj_norm=args.proj_norm)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"== te_check {args.cmd}")
    {"layers": cmd_layers, "full": cmd_full, "bucket": cmd_bucket, "wrong": cmd_wrong, "diag": cmd_diag}[args.cmd](args)
    log(f"== done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
