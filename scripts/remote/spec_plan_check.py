"""L-T3 검증: 계획기(nkidnn/spec/planner.py). WSL 시뮬레이터 환경(nki, numpy)이나 인스턴스에서 돈다.

    rules   계획 규칙 시험(호스트, 빠름): Anima 1024² 배치 1은 커널 하나(폴백 없음, 일정 인자 없음, 장벽 0·1),
            bf16 배치 2와 고르게 안 나뉘는 토큰 수는 알려진 실패 표로 나뉨(폴백 기록), fp32는 나뉘지 않음, 긴 context는
            크로스 세 커널(폴백 아님), 안 들어가는 shape는 assert가 아니라 컴파일러 경로와 이유, barriers="all",
            KernelDiT의 선택 규칙(cross_half_fits, 셀프 상수)과 같은지. MOSS 결합·텍스트 블록의 일정과 폴백 이유.
            단계 분할 규칙(토큰 커널끼리 같은 식, 어텐션은 다름, gate형 FFN은 모름 -> 앞뒤 장벽), 모든 구간의 장벽이
            분할이 바뀌는 경계를 덮는지, 허용 목록 밖의 계획 인자(layout, o_layout, out_dtype, ...) 거부, 인자 값 정규화.
    계획기 일정의 컴파일 시점 코어 장벽 검사는 인스턴스에서 spec_block_check.py barrier-check --variants plan으로 한다.
    trace   MOSS 폭(D 3072, head 24, gate형 은닉 8192)의 단계 커널을 추적해(compile to BIR, 실행 없음) SBUF assert가 없는지 본다:
            해상도 {1024², 1456², 2048²} x 텍스트 버킷 {128, 512, 4096}. 단계 인자는 계획기가 그 길이에 고른 것이다.
            attention2_fm은 head를 줄여(SBUF는 head 수와 무관) 빠른·일반 경로 둘 다. ffn_glu_fm(SiTU, RMSNorm)도.

  wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/link && NKIDNN_SRC=. NEURON_LOGICAL_NC_CONFIG=2 \\
      bash scripts/sim.sh scripts/remote/spec_plan_check.py rules"
종료 코드 0이면 통과.
"""

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
sys.path.insert(0, SRC)

from nkidnn.kernels.cross_half import cross_half_fits  # noqa: E402
from nkidnn.models.specs.anima import ANIMA_NUM_BLOCKS, anima_block  # noqa: E402
from nkidnn.spec import AttnHalf, BlockSpec, FfnHalf  # noqa: E402
from nkidnn.spec.planner import PlanInput, plan_block  # noqa: E402

MOSS_HW = {"1024": 4096, "1456": 8281, "2048": 16384}
BUCKETS = (128, 512, 4096)


def moss_specs():
    joint = BlockSpec(dim=3072, residual="fp32", halves=(
        AttnHalf(kind="self", heads=24, kv_heads=24, head_dim=128, norm="rms", norm_eps=1e-6, qk_norm="rms",
                 qk_norm_eps=1e-6, rope="split_half", qkv_bias=False, out_bias=False, key_mask=True,
                 softmax_scale=None, fused=False),
        FfnHalf(norm="rms", norm_eps=1e-6, hidden=8192, kind="glu", act="situ", act_params=(4.0, 25.0), bias=False),
    ))
    text = dataclasses.replace(joint, halves=(
        dataclasses.replace(joint.halves[0], qkv_bias=True, out_bias=True),
        dataclasses.replace(joint.halves[1], bias=True)))
    return joint, text


class Checks:
    def __init__(self):
        self.items = []

    def __call__(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)

    @property
    def failed(self):
        return [c["name"] for c in self.items if not c["ok"]]


def kerneldit_choice(spec, inp, c_self):
    """지금 KernelDiT(chain=block, fused_cross=True, attention=a2)가 블록 하나에 고르는 것(runner.py _blocks와 같은 규칙):
    크로스 융합 여부 = cross_half_fits(D, F, dh, n_ctx, B, cores=lnc, x_bytes), 셀프 상수 = 블록 상수(창은 상수
    계산에서 이미 걸렀다), 일정 인자 없음(커널 기본값)."""
    h = spec.halves[1]
    F = h.heads * h.head_dim
    xb = 4 if spec.residual == "fp32" else 2
    fused = cross_half_fits(spec.dim, F, h.head_dim, inp.n_ctx, inp.batch, cores=inp.lnc, x_bytes=xb)
    return {"cross_fused": fused, "self_score_max": c_self, "params": {}}


def plan_choice(sched):
    """일정에서 같은 항목을 뽑는다(구간 하나일 때). 셀프 상수는 절반 0의 attention2_fm 단계에서."""
    seg = sched.segments[0]
    params = {(s.half, s.kernel): dict(s.params) for s in seg.plan.stages
              if s.params and set(dict(s.params)) - {"score_max"}}
    self_attn = [dict(s.params) for s in seg.plan.stages if s.half == 0 and s.kernel == "attention2_fm"]
    return {"cross_fused": any(s.kernel == "cross_half_fm" for s in seg.plan.stages),
            "self_score_max": self_attn[0].get("score_max") if self_attn else None, "params": params}


def cmd_rules(a):
    ck = Checks()
    out = {}
    # ---- Anima 1024² 배치 1: 커널 하나, 폴백 없음. KernelDiT와 같은 선택
    for res in ("bf16", "fp32"):
        spec = anima_block(res)
        for c in (27.725887222397812, 44.36141955583649, None):
            inp = PlanInput(tokens=4096, batch=1, lnc=2, n_ctx=512)
            s = plan_block(spec, inp, c, 16.6, barriers="split")
            tag = f"anima_{res}_c{None if c is None else round(c, 2)}"
            ck(f"{tag}:single_kernel", s.single_kernel and not s.fallbacks, json.dumps(s.describe())[:300])
            seg = s.segments[0]
            kern = [st.kernel for st in seg.plan.stages]
            ck(f"{tag}:stages", kern == ["attn_front_fm", "attention2_fm", "attn_back_fm", "cross_half_fm",
                                         "ffn_half_fm"], str(kern))
            ck(f"{tag}:barriers_split", seg.plan.barriers == (0, 1), str(seg.plan.barriers))
            ck(f"{tag}:same_as_kerneldit", plan_choice(s) == kerneldit_choice(spec, inp, c),
               f"{plan_choice(s)} vs {kerneldit_choice(spec, inp, c)}")
            out[tag] = s.describe()
        s_all = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 27.7, 16.6, barriers="all")
        ck(f"anima_{res}:barriers_all", s_all.segments[0].plan.barriers == (0, 1, 2, 3))
    # ---- 사다리: 이미 아는 구성은 표의 칸으로 바로(폴백 기록), 모르는 구성은 default
    from nkidnn.spec import measured
    from nkidnn.models.specs.anima import KNOWN_B2_RUNG
    from nkidnn.spec.planner import RUNGS, kernel_key, next_rung, shape_key
    for res, B, L, want in (("bf16", 2, 4096, KNOWN_B2_RUNG), ("bf16", 1, 4160, "relaxed"),
                            ("bf16", 1, 3952, "default"), ("fp32", 2, 4096, "default"), ("fp32", 1, 4160, "default"),
                            ("bf16", 1, 9216, "default"), ("bf16", 1, 4096, "default")):
        s = plan_block(anima_block(res), PlanInput(tokens=L, batch=B, n_ctx=512), 27.7, 16.6)
        ck(f"anima_{res}_B{B}_L{L}:rung=={want}", s.rung == want and (s.rung == "default") == (not s.fallbacks),
           json.dumps(s.describe())[:300])
    # 칸마다 모양: relaxed는 커널 하나에 크로스 n_hn 1, split은 (0,), (1, 2), stages는 단계 커널 따로
    spec = anima_block("bf16")
    inp = PlanInput(tokens=4096, batch=2, n_ctx=512)
    by = {r: plan_block(spec, inp, 27.7, 16.6, rung=r) for r in RUNGS}
    st = {x.kernel: dict(x.params) for x in by["relaxed"].segments[0].plan.stages}
    ck("ladder:relaxed", by["relaxed"].single_kernel and st["cross_half_fm"] == measured.RELAX_PARAMS["cross_half_fm"]
       and all(dict(p) == ({"score_max": 27.7} if k == "attention2_fm" else {}) for k, p in st.items()
               if k != "cross_half_fm"), str(st))
    ck("ladder:split", [(g.kind, g.halves) for g in by["split"].segments] == [("kernel", (0,)), ("kernel", (1, 2))]
       and not any("n_hn" in dict(x.params) for g in by["split"].segments for x in g.plan.stages))
    ck("ladder:stages", [(g.kind, g.halves) for g in by["stages"].segments] == [("stages", (0, 1, 2))])
    ck("ladder:default", by["default"].single_kernel and not by["default"].fallbacks)
    ck("ladder:order", [next_rung(r) for r in RUNGS] == ["relaxed", "split", "stages", None])
    ck("ladder:fallback_records", all(by[r].fallbacks and by[r].fallbacks[0][0] == r for r in RUNGS[1:]))
    # 등록된 완화 인자가 없는 블록(크로스 절반 없음)의 relaxed는 split으로 건너뛴다
    sa_ff = dataclasses.replace(spec, halves=(spec.halves[0], spec.halves[2]))
    s = plan_block(sa_ff, PlanInput(tokens=4096, batch=1), 27.7, None, rung="relaxed")
    ck("ladder:relaxed_without_registration_is_split", s.rung == "split" and len(s.segments) == 2, str(s.notes))
    # rung_of(실행기가 내려간 칸)가 표보다 먼저다
    s = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 27.7, 16.6,
                   rung_of=lambda sp, ip, sc, cc: ("split", "test") if shape_key(sp, ip) else None)
    ck("ladder:rung_of_first", s.rung == "split" and s.fallbacks[0][2] == "test")
    ck("ladder:kernel_key_has_constants", by["default"].key == (spec.key(), 4096, 2, 2, 512, 0, 27.7, 16.6)
       and by["default"].key == kernel_key(spec, inp, 27.7, 16.6), str(by["default"].key))
    # 실행 중에 내려간 칸은 커널 키 단위: 상수가 다른 블록은 따라 내려가지 않는다(리뷰 권고 2)
    down = {kernel_key(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 27.7, 16.6): ("relaxed", "test")}
    r_of = lambda sp, ip, sc, cc: down.get(kernel_key(sp, ip, sc, cc))      # noqa: E731
    s_a = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 27.7, 16.6, rung_of=r_of)
    s_b = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 33.27, 16.6, rung_of=r_of)
    s_c = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), None, 16.6, rung_of=r_of)
    ck("ladder:descent_per_kernel_key", s_a.rung == "relaxed" and s_b.rung == "default" and s_c.rung == "default",
       f"{s_a.rung} {s_b.rung} {s_c.rung}")
    # ---- 긴 context: 크로스 세 커널(폴백 아님), KernelDiT의 규칙과 같다
    inp = PlanInput(tokens=4096, batch=4, n_ctx=640)
    # 크로스 선택만 본다(배치 4는 추정 38 GB로 컴파일 크기 한도를 넘어 stages가 된다: size_rules)
    s = plan_block(anima_block("fp32"), inp, 27.7, 16.6, size_limit_gb=float("inf"))
    ck("anima_ctx640_B4:cross_three_kernel", plan_choice(s)["cross_fused"] is False and not s.fallbacks
       and s.single_kernel, json.dumps(s.describe())[:300])
    # KernelDiT는 이때 dit_block_fm(셀프·크로스 모두 attention_fm)으로 간다. 생성기는 attention2_fm이라 이 경우는
    # 비트 대조가 아니라 기준 대조 대상이다(스펙 8.3). 나머지 선택(융합 여부, 셀프 상수, 일정 인자)은 같아야 한다.
    ck("anima_ctx640_B4:same_as_kerneldit", plan_choice(s) == kerneldit_choice(anima_block("fp32"), inp, 27.7),
       f"{plan_choice(s)} vs {kerneldit_choice(anima_block('fp32'), inp, 27.7)}")
    st = {x.kernel: dict(x.params) for x in s.segments[0].plan.stages if x.half == 1}
    ck("anima_ctx640_B4:cross_constant", st.get("attention2_fm", {}).get("score_max") == 16.6, str(st))
    # ---- 창을 넘는 상수 -> 일반 경로
    s = plan_block(anima_block("bf16"), PlanInput(tokens=4096, batch=1, n_ctx=512), 70.0, 16.6)
    ck("anima_c70:general_path", plan_choice(s)["self_score_max"] is None and s.notes, str(s.notes))
    # ---- 안 들어가는 shape: assert가 아니라 컴파일러 경로와 이유
    huge = BlockSpec(dim=12288, residual="bf16", halves=(
        AttnHalf(kind="self", heads=96, kv_heads=96, head_dim=128, norm="layer", norm_eps=1e-6, qk_norm="rms",
                 qk_norm_eps=1e-6, rope="split_half", qkv_bias=False, out_bias=False, key_mask=False,
                 softmax_scale=None, fused=False),
        FfnHalf(norm="layer", norm_eps=1e-6, hidden=65536, kind="plain", act="gelu", act_params=(), bias=False)))
    try:
        s = plan_block(huge, PlanInput(tokens=4096, batch=1), 27.7, None)
        kinds = [seg.kind for seg in s.segments]
        ck("unfit:compiler_path_with_reason", "compiler" in kinds and all("SBUF" in f[2] for f in s.fallbacks
                                                                           if f[0] == "compiler"),
           json.dumps(s.describe())[:400])
        out["unfit"] = s.describe()
    except Exception as e:  # noqa: BLE001
        ck("unfit:compiler_path_with_reason", False, f"raised {type(e).__name__}: {e}")
    # ---- MOSS: 결합·텍스트 블록 일정(지금은 키 마스크·gate형 FFN·bias 커널이 없어 컴파일러 폴백)
    joint, text = moss_specs()
    for name, spec in (("moss_joint", joint), ("moss_text", text)):
        for res_key, hw in MOSS_HW.items():
            for b in BUCKETS:
                if name == "moss_text" and res_key != "1024":
                    continue
                n = b if name == "moss_text" else hw + b
                s = plan_block(spec, PlanInput(tokens=n, batch=1, n_ctx=0, mask_tail=b), 41.6, None)
                out[f"{name}_{res_key}_b{b}"] = s.describe()
        s = plan_block(spec, PlanInput(tokens=4096 + 128, batch=1, mask_tail=128), 41.6, None)
        reasons = sorted({f[2] for f in s.fallbacks})
        if name == "moss_joint":
            # 키 마스크(K1-T6, K2)와 gate형 FFN이 커널로 간다: 블록 하나 = 생성기 호출 하나, 계획에 mask_tail 128
            ck(f"{name}:single_kernel_with_mask", s.single_kernel and not s.fallbacks
               and s.segments[0].plan.mask_tail == 128, json.dumps(s.describe())[:300])
        else:
            # 텍스트 블록: 어텐션 절반은 투영 bias 때문에 컴파일러 경로(이유 기록), FFN 절반은 ffn_glu_fm(bias)
            ck(f"{name}:fallback_reasons_recorded", s.fallbacks and all(r.startswith("no kernel yet") for r in reasons)
               and all(f[1] == (0,) for f in s.fallbacks), "; ".join(reasons))
    # MOSS 폭에서 커널이 있는 단계(앞단, 뒷단)의 SBUF 미리 보기: 키 마스크·gate형 FFN을 뺀 같은 폭의 명세로 본다
    probe = dataclasses.replace(joint, halves=(dataclasses.replace(joint.halves[0], key_mask=False),
                                               FfnHalf(norm="rms", norm_eps=1e-6, hidden=8192, kind="plain",
                                                       act="silu", act_params=(), bias=False)))
    for res_key, hw in MOSS_HW.items():
        for b in BUCKETS:
            # SBUF 미리 보기만 본다(컴파일 크기 규칙은 size_rules가 따로 본다: 2048²는 크기로 stages가 된다)
            s = plan_block(probe, PlanInput(tokens=hw + b, batch=1), 41.6, None, size_limit_gb=float("inf"))
            ck(f"moss_width_{res_key}_b{b}:kernels_fit", s.single_kernel and not s.fallbacks,
               json.dumps(s.describe())[:200])
    glu_rules(ck)
    mask_rules(ck)
    review_rules(ck)
    size_rules(ck)
    print(json.dumps({"checks": len(ck.items), "failed": ck.failed}))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump({"checks": ck.items, "plans": out}, f, indent=1)
    return 0 if not ck.failed else 1


def size_rules(ck):
    """컴파일 크기 규칙(planner 규칙 6, measured.COMPILE_SIZE): 추정식이 실측 점마다 실측 이상인지, 한도를 넘는 블록은
    컴파일 없이 stages + 경로별 head 묶음으로 가는지, 가장 잘게 나눠도 한도를 넘으면 계획 단계에서 오류인지(목표와 한도
    사이는 허용·기록), 지금 돌아가는 꼴(Anima 1024²·1536², MOSS 1024²·1456²)은 그대로인지, 틀린 변형(한도 무한대)이
    default를 고르는지."""
    import math

    from nkidnn.spec import measured
    from nkidnn.spec.planner import CompileSizeError, head_group_choices, point_gb
    lim = measured.COMPILE_LIMIT_GB
    for name, shape, gb, result, _src in measured.COMPILE_POINTS:
        est = point_gb(shape)
        if result == "점 없음":
            # 재지 않은 꼴: 추정을 보여 줄 뿐이다
            ck(f"size:no_point {name}", math.isfinite(est), f"estimate {est:.2f} GB (점 없음: {_src})")
        elif gb is not None:
            # 추정은 실측보다 낮으면 안 된다(높은 것은 괜찮다). 중단된 점의 값은 하한이고, 한도도 넘어야 한다
            ok = est >= gb and (est > lim if result.startswith("aborted") else True)
            ck(f"size:point {name}", ok, f"estimate {est:.2f} GB >= measured {gb} GB ({result}), "
                                         f"over by {100 * (est / gb - 1):+.1f}%")
        else:
            ck(f"size:point {name}", est <= lim, f"estimate {est:.1f} GB <= limit {lim} ({result})")
    ck("size:head_group_choices", head_group_choices(24, 2) == [1, 2, 3, 4, 6, 12]
       and head_group_choices(16, 2) == [1, 2, 4, 8] and head_group_choices(24, 1) == [1, 2, 3, 4, 6, 8, 12, 24],
       f"{head_group_choices(24, 2)} {head_group_choices(16, 2)} {head_group_choices(24, 1)}")
    # 지금 컴파일되는 꼴은 크기로 바뀌지 않는다
    for res, B, L in (("bf16", 1, 4096), ("fp32", 1, 4096), ("bf16", 2, 4096), ("fp32", 2, 4096), ("bf16", 1, 9216)):
        s = plan_block(anima_block(res), PlanInput(tokens=L, batch=B, n_ctx=512), 27.7, 16.6)
        ck(f"size:anima_{res}_B{B}_L{L}_not_by_size", not s.size_info.get("by_size") and s.rung != "stages",
           json.dumps(s.size_info))
    # 배치 4·context 640(논리 코어 하나에 넷)은 추정이 한도를 넘는다: 컴파일하지 않고 stages(head 묶음 1)
    s = plan_block(anima_block("fp32"), PlanInput(tokens=4096, batch=4, n_ctx=640), 27.7, 16.6)
    ck("size:anima_fp32_B4_ctx640_stages", s.rung == "stages" and s.size_info.get("by_size")
       and s.segments[0].head_groups == 1, json.dumps(s.size_info))
    joint, _ = moss_specs()
    for L in (4096 + 128, 4096 + 4096, 8281 + 512):
        s = plan_block(joint, PlanInput(tokens=L, batch=1, mask_tail=128), 41.6, None)
        ck(f"size:moss_L{L}_default", s.rung == "default" and s.single_kernel and not s.size_info.get("by_size"),
           json.dumps(s.size_info))
    # 2048²와 1456² + 텍스트 4096: 크기로 stages + head 묶음. 묶음은 그 경로의 어텐션 호출 하나 추정이 목표(20 GB) 이하인
    # 가장 작은 수(빠른 경로 16512: head 6씩 4묶음, 20480: head 4씩 6묶음, 12377: head 8씩 3묶음. 일반 경로 16512: head
    # 4씩 6묶음, 20480: head 2씩 12묶음, 12377: head 6씩 4묶음), 컴파일하지 않는다
    from nkidnn.spec.planner import stage_gb as _sgb
    tgt = measured.HEAD_GROUP_TARGET_GB
    ch = head_group_choices(24, 2)
    for path, c, cases in (("fast", 41.6, ((16384 + 128, 4), (16384 + 4096, 6), (8281 + 4096, 3))),
                           ("general", None, ((16384 + 128, 6), (16384 + 4096, 12), (8281 + 4096, 4)))):
        for L, want_g in cases:
            inp = PlanInput(tokens=L, batch=1, mask_tail=128)
            s = plan_block(joint, inp, c, None)
            info = s.size_info
            seg = s.segments[0]
            ck(f"size:moss_{path}_L{L}_stages_by_size_g{want_g}", s.rung == "stages" and info.get("by_size")
               and [g.kind for g in s.segments] == ["stages"] and seg.head_groups == want_g
               and info.get("attention_path") == path and info.get("attention_call_gb", 1e9) <= tgt
               and not info.get("attention_over_target")
               and any(f[0] == "stages" and f[2].startswith("size_estimate") for f in s.fallbacks),
               json.dumps(s.describe())[:400])
            # 묶음 수가 가장 작은지: 하나 덜 나누면(다음으로 작은 G) 목표를 넘는다(G 1이면 더 작은 것이 없다)
            if ch.index(want_g) > 0:
                prev = ch[ch.index(want_g) - 1]
                gb_prev = _sgb("attention2_fm", joint.halves[0], inp, heads=24 // prev, path=path)
                ck(f"size:moss_{path}_L{L}_smallest_groups", gb_prev > tgt, f"G {prev} would be {gb_prev:.1f} GB")
            # 틀린 변형: 한도 무한대면 default(컴파일을 시도한다)
            s_inf = plan_block(joint, inp, c, None, size_limit_gb=float("inf"))
            ck(f"size:moss_{path}_L{L}_infinite_limit_is_default", s_inf.rung == "default" and s_inf.single_kernel,
               json.dumps(s_inf.size_info))
            # 칸을 정해 부르면 크기로 바꾸지 않는다(시험용)
            s_req = plan_block(joint, inp, c, None, rung="default")
            ck(f"size:moss_{path}_L{L}_requested_rung_kept", s_req.rung == "default"
               and any("kept (rung requested)" in n for n in s_req.notes), str(s_req.notes)[:200])
    # 규칙 6의 끝: 가장 잘게 나눠도 단계 하나가 한도를 넘으면 계획 단계에서 CompileSizeError(무엇이 몇 GB, 한도). 리뷰
    # 재현 두 꼴: head 24 @ 49152(가장 잘게 12묶음), head 2 @ 65536(묶음 1뿐)
    two = dataclasses.replace(joint, halves=(dataclasses.replace(joint.halves[0], heads=2, kv_heads=2),
                                             joint.halves[1]))
    for name, spec_, L in (("heads24_L49152", joint, 49152), ("heads2_L65536", two, 65536)):
        try:
            s = plan_block(spec_, PlanInput(tokens=L, batch=1, mask_tail=128), 41.6, None)
            ck(f"size:error_{name}", False, f"planned {s.rung} with {s.size_info}")
        except CompileSizeError as e:
            ck(f"size:error_{name}", "estimated at" in str(e) and f"limit {lim:g} GB" in str(e)
               and "attention2_fm" in str(e), str(e)[:300])
    # 목표(20)와 한도(36) 사이는 허용하고 기록한다: head 2 @ 28672(묶음 1뿐, 약 32 GB)
    try:
        s = plan_block(two, PlanInput(tokens=28672, batch=1, mask_tail=128), 41.6, None)
        info = s.size_info
        ck("size:between_target_and_limit_allowed", s.rung == "stages" and s.segments[0].head_groups == 1
           and info.get("attention_over_target") and tgt < info.get("attention_call_gb", 0) <= lim
           and any("> target" in n for n in s.notes), json.dumps(info))
    except CompileSizeError as e:
        ck("size:between_target_and_limit_allowed", False, f"raised: {str(e)[:200]}")
    # head 묶음을 정해 주면(시험용) 한도를 넘어도 오류 없이 기록만
    s = plan_block(joint, PlanInput(tokens=49152, batch=1, mask_tail=128), 41.6, None, rung="stages", head_groups=12)
    ck("size:requested_groups_over_limit_kept", any("kept (head_groups requested)" in n for n in s.notes),
       str(s.notes)[-200:])
    # 한도 무한대면 오류도 없다
    s = plan_block(joint, PlanInput(tokens=49152, batch=1, mask_tail=128), 41.6, None, size_limit_gb=float("inf"))
    ck("size:infinite_limit_no_error", s.rung == "default", json.dumps(s.size_info))
    s = plan_block(joint, PlanInput(tokens=4224, batch=1, mask_tail=128), 41.6, None, rung="stages", head_groups=3)
    ck("size:forced_stages_groups", s.rung == "stages" and s.segments[0].head_groups == 3, json.dumps(s.describe())[:300])
    try:
        plan_block(joint, PlanInput(tokens=4224, batch=1, mask_tail=128), 41.6, None, rung="stages", head_groups=5)
        ck("size:bad_head_groups_rejected", False, "accepted 5 groups for 24 heads")
    except ValueError as e:
        ck("size:bad_head_groups_rejected", True, str(e)[:120])
    try:
        plan_block(joint, PlanInput(tokens=4224, batch=1, mask_tail=128), 41.6, None, head_groups=2)
        ck("size:head_groups_needs_stages", False, "accepted head_groups on the default rung")
    except ValueError as e:
        ck("size:head_groups_needs_stages", True, str(e)[:120])
    # FFN 절반만 있는 구간(셀프 어텐션 없음)은 묶음 1
    ffn_only = dataclasses.replace(joint, halves=(joint.halves[1],))
    s = plan_block(ffn_only, PlanInput(tokens=20480, batch=1), None, None, rung="stages")
    ck("size:no_self_attention_one_group", s.segments[0].head_groups == 1, json.dumps(s.describe())[:200])


def mask_rules(ck):
    """마스크를 만드는 쪽의 계약(block_gen.check_key_mask): 어기면 ValueError(조용히 틀리지 않게)."""
    from nkidnn.kernels.block_gen import check_key_mask
    L, tail = 4224, 128
    good = np.ones((2, L), np.float32)
    good[0, L - 50:] = 0.0
    try:
        check_key_mask(good, tail)
        ck("mask:valid_passes", True)
    except ValueError as e:
        ck("mask:valid_passes", False, str(e))
    bad = {}
    m = good.copy()
    m[0, L - 10] = 0.5
    bad["value_not_0_or_1"] = (m, tail)
    m = good.copy()
    m[1, 100] = 0.0
    bad["zero_outside_tail"] = (m, tail)
    bad["no_valid_key"] = (np.zeros((1, 256), np.float32), 256)
    bad["tail_over_128_tiles"] = (np.ones((1, 128 * 129 + 128), np.float32), 128 * 129)
    bad["float64"] = (good.astype(np.float64), tail)
    bad["tail_out_of_range"] = (good, L + 1)
    for name, case in bad.items():
        try:
            check_key_mask(*case)
            ck(f"mask:reject_{name}", False, "accepted")
        except ValueError as e:
            ck(f"mask:reject_{name}", True, str(e)[:100])


def glu_rules(ck):
    """gate형 FFN(ffn_glu_fm): MOSS 폭에서 커널로 들어가고, 장벽은 그 형상의 분할(토큰 512 이하면 은닉 나누기)로 정한다."""
    from nkidnn.kernels.ffn_glu import glu_split
    from nkidnn.spec import measured
    joint, text = moss_specs()
    probe = dataclasses.replace(joint, halves=(dataclasses.replace(joint.halves[0], key_mask=False), joint.halves[1]))
    for res_key, hw in MOSS_HW.items():
        for b in BUCKETS:
            # SBUF와 장벽만 본다(컴파일 크기는 size_rules)
            s = plan_block(probe, PlanInput(tokens=hw + b, batch=1), 41.6, None, size_limit_gb=float("inf"))
            st = [x.kernel for x in s.segments[0].plan.stages] if s.segments else []
            ck(f"glu_moss_{res_key}_b{b}:single_kernel", s.single_kernel and not s.fallbacks and st[-1] == "ffn_glu_fm"
               and s.segments[0].plan.barriers == (0, 1), json.dumps(s.describe())[:240])
    # 텍스트 블록 꼴(토큰 = 버킷): 512 이하면 은닉 나누기 -> ffn_glu_fm 앞에도 장벽, 4096이면 토큰 나누기 -> 없음
    t_probe = dataclasses.replace(text, halves=(dataclasses.replace(text.halves[0], key_mask=False, qkv_bias=False,
                                                                    out_bias=False), text.halves[1]))
    for b in BUCKETS:
        s = plan_block(t_probe, PlanInput(tokens=b, batch=1), 41.6, None)
        mode = glu_split(b, 3072, 8192, 2)
        want = (0, 1, 2) if mode == "hidden" else (0, 1)
        ck(f"glu_text_b{b}:{mode}_barriers", s.single_kernel and s.segments[0].plan.barriers == want,
           f"{s.segments[0].plan.barriers if s.segments else None} want {want}")
    # bias 있는 gate형 FFN은 커널로 간다(어텐션 bias는 아직 폴백)
    s = plan_block(text, PlanInput(tokens=512, batch=1, mask_tail=128), 41.6, None)
    ffn_seg = [g for g in s.segments if 1 in g.halves]
    ck("glu_text_bias:ffn_kernel", ffn_seg and ffn_seg[0].kind == "kernel"
       and all(f[1] == (0,) for f in s.fallbacks if f[0] == "compiler"), json.dumps(s.describe())[:300])
    # 사다리 relaxed: ffn_glu_fm에 등록한 인자가 붙는다
    s = plan_block(probe, PlanInput(tokens=4096 + 128, batch=1), 41.6, None, rung="relaxed")
    st = {x.kernel: dict(x.params) for x in s.segments[0].plan.stages}
    ck("glu_relaxed_params", s.rung == "relaxed" and st["ffn_glu_fm"] == measured.RELAX_PARAMS["ffn_glu_fm"], str(st))
    # 너무 큰 gate형 FFN은 assert가 아니라 컴파일러 경로와 이유
    huge = dataclasses.replace(probe, dim=12288, halves=(dataclasses.replace(probe.halves[0], heads=96, kv_heads=96),
                                                         dataclasses.replace(probe.halves[1], hidden=65536)))
    s = plan_block(huge, PlanInput(tokens=4096, batch=1), 41.6, None)
    ck("glu_unfit:compiler_with_reason", any(f[0] == "compiler" and 1 in f[1] and "ffn_glu_fm" in f[2]
                                             for f in s.fallbacks), json.dumps(s.describe()["fallbacks"])[:300])


def review_rules(ck):
    """리뷰 권고: 장벽은 실제 분할로 정하고, 계획 인자는 허용 목록의 일정 인자만, 값은 정규화한다."""
    import importlib
    import inspect

    from nkidnn.kernels.block_gen import TOKEN_KERNELS, TOKEN_SPLIT, check_plan, simple_plan, split_changes, stage_split
    from nkidnn.kernels.split import core_token_ranges
    from nkidnn.spec import BlockPlan, StagePlan
    # 분할: 토큰 커널끼리는 같은 함수(split.core_token_range, 장벽 없음), 어텐션과는 다르다, 모르는 커널(gate형 FFN)은
    # 앞뒤 모두 장벽
    ck("split:token_kernels_share_function", all(stage_split(k) == TOKEN_SPLIT for k in TOKEN_KERNELS))
    for T, n in ((4096, 2), (4160, 2), (8192, 2), (1100, 2), (65, 2), (4096, 1)):
        ck(f"split:ranges_T{T}_n{n}", all(stage_split(k, (), T, n) == ("token", tuple(core_token_ranges(T, n)))
                                          for k in TOKEN_KERNELS))
    # 전제: 토큰 커널 소스가 실제로 core_token_range로 코어 경계를 정한다(파일에 그 호출이 있고 옛 식이 없다)
    for mod in ("attn_proj", "cross_half", "ffn"):
        src = inspect.getsource(importlib.import_module(f"nkidnn.kernels.{mod}"))
        ck(f"split:{mod}_uses_core_token_range", "core_token_range(T, nl.num_programs(), nl.program_id(0))" in src)
    ck("split:anima_fused_with_T", split_changes(["attn_front_fm", "attention2_fm", "attn_back_fm", "cross_half_fm",
                                                  "ffn_half_fm"], 4160, 2) == (0, 1))
    ck("split:attention_differs", stage_split("attention2_fm") not in (None, TOKEN_SPLIT))
    ck("split:glu_unknown", stage_split("ffn_glu_fm") is None)
    ck("split:anima_fused", split_changes(["attn_front_fm", "attention2_fm", "attn_back_fm", "cross_half_fm",
                                           "ffn_half_fm"]) == (0, 1))
    ck("split:glu_both_sides", split_changes(["attn_back_fm", "ffn_glu_fm", "attn_front_fm"]) == (0, 1))
    ck("split:unfused_cross", split_changes(["attn_front_fm", "attention2_fm", "attn_back_fm", "attn_front_fm",
                                             "attention2_fm", "attn_back_fm", "ffn_half_fm"]) == (0, 1, 3, 4))
    # 계획기가 내는 모든 커널 구간의 장벽은 분할이 바뀌는 경계를 덮는다
    cases = [(anima_block(r), PlanInput(tokens=L, batch=B, n_ctx=n), c)
             for r in ("bf16", "fp32") for B, L, n in ((1, 4096, 512), (2, 4096, 512), (1, 4160, 512), (4, 4096, 640))
             for c in (27.7, None)]
    ok = True
    for spec, inp, c in cases:
        for seg in plan_block(spec, inp, c, 16.6).segments:
            if seg.kind == "kernel" and not set(split_changes(seg.plan.stages)) <= set(seg.plan.barriers):
                ok = False
    ck("planner:barriers_cover_split_changes", ok, f"{len(cases)} cases")
    # 계획 인자: 배치·dtype을 바꾸는 인자, 명세가 정하는 인자, 모르는 인자는 거부
    spec = anima_block("bf16")
    base = simple_plan(spec, score_max=27.7)
    for stage, name, value in ((0, "layout", "global"), (2, "o_layout", "global"), (2, "out_dtype", "float32"),
                               (0, "v_layout", "tm"), (1, "check", True), (4, "pin_plan", True), (4, "act", "silu"),
                               (3, "head_dim", 64), (4, "nonexistent", 1)):
        st = list(base.stages)
        st[stage] = StagePlan(half=st[stage].half, kernel=st[stage].kernel, params=((name, value),))
        bad = BlockPlan(stages=tuple(st), barriers=base.barriers, mask_tail=0)
        try:
            check_plan(spec, bad)
            ck(f"params:reject_{st[stage].kernel}_{name}", False, "accepted")
        except ValueError as e:
            ck(f"params:reject_{st[stage].kernel}_{name}", True, str(e)[:120])
    # 허용 목록의 이름은 모두 그 커널의 키워드 인자다(오타·없어진 인자를 잡는다)
    import inspect

    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.kernels.block_gen import ALLOWED_PARAMS, RESERVED_PARAMS
    from nkidnn.kernels.cross_half import cross_half_fm
    from nkidnn.kernels.ffn import ffn_half_fm
    kernels = {"attn_front_fm": attn_front_fm, "attention2_fm": attention2_fm, "attn_back_fm": attn_back_fm,
               "cross_half_fm": cross_half_fm, "ffn_half_fm": ffn_half_fm}
    for name, kern in kernels.items():
        sig = set(inspect.signature(getattr(kern, "func", kern)).parameters)
        unknown = [p for p in ALLOWED_PARAMS[name] if p not in sig]
        ck(f"params:allowed_are_kwargs_{name}", not unknown and not set(ALLOWED_PARAMS[name]) & set(RESERVED_PARAMS),
           f"unknown {unknown}")
    # 값 정규화: 28, 28.0, numpy float는 같은 계획(같은 repr = 같은 캐시 키)
    plans = {repr(simple_plan(spec, score_max=v)) for v in (28, 28.0, np.float64(28.0), np.float32(28.0))}
    ck("params:score_max_normalized", len(plans) == 1, f"{len(plans)} distinct reprs")
    p1 = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 28, 16)
    p2 = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), np.float64(28.0), 16.0)
    ck("planner:constant_normalized", repr(p1.segments) == repr(p2.segments))


def cmd_trace(a):
    """MOSS 폭 단계 커널을 추적만 한다(compile to BIR). SBUF assert가 없으면 통과."""
    import ml_dtypes
    from nki.framework.compiled import StandaloneKernel

    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm
    from nkidnn.kernels.ffn_glu import ffn_glu_fm
    bf = ml_dtypes.bfloat16
    D = F = 3072
    Hg = 8192
    dh = 128
    ck = Checks()
    sizes = [(r, MOSS_HW[r] + b) for r in a.res.split(",") for b in BUCKETS]
    xdt = np.float32 if a.residual == "fp32" else bf
    joint, _ = moss_specs()
    probe = dataclasses.replace(joint, residual=a.residual, halves=(
        dataclasses.replace(joint.halves[0], key_mask=False), joint.halves[1]))     # FFN은 gate형(ffn_glu_fm)
    for r, N in sizes:
        tag = f"{r}_N{N}"
        # 계획기가 이 길이에 고른 단계 인자(빠른 경로 상수 41.6 / 일반 경로)로 추적한다
        plan_kw = {}
        for path, c in (("fast", 41.6), ("general", None)):
            sch = plan_block(probe, PlanInput(tokens=N, batch=1), c, None)
            for st in sch.segments[0].plan.stages:
                kw_ = {k: v for k, v in st.params if k != "score_max"}
                plan_kw[st.kernel if st.kernel != "attention2_fm" else f"attn_{path}"] = kw_
        shapes = {
            "front": lambda: (attn_front_fm, dict(
                x_T=np.zeros((D, N), xdt), scale1p=np.zeros((1, D), np.float32), shift=np.zeros((1, D), np.float32),
                wq_t=np.zeros((F // 128, 128, D // 128, 128), bf), wk_t=np.zeros((F // 128, 128, D // 128, 128), bf),
                q_norm_w=np.zeros(dh, np.float32), k_norm_w=np.zeros(dh, np.float32),
                rope_T=np.zeros((2, dh // 2, N), np.float32)), dict(head_dim=dh, x_norm="rms")),
            "back": lambda: (attn_back_fm, dict(
                x_T=np.zeros((D, N), xdt), o_T=np.zeros((F, N), bf), gate=np.zeros((1, D), np.float32),
                wo_t=np.zeros((D // 128, 128, F // 128, 128), bf)), {}),
            "glu": lambda: (ffn_glu_fm, dict(
                x_T=np.zeros((D, N), xdt), scale1p=np.zeros((1, D), np.float32), shift=np.zeros((1, D), np.float32),
                gate=np.zeros((1, D), np.float32), w_ug_t=np.zeros((2 * Hg // 128, 128, D // 128, 128), bf),
                w_d_t=np.zeros((D // 128, 128, Hg // 128, 128), bf)),
                dict(act="situ", act_params=(4.0, 25.0), norm="rms")),
        }
        for heads, path in ((a.heads, "fast"), (a.heads, "general")):
            shapes[f"attn_{path}"] = (lambda heads=heads, path=path: (attention2_fm, dict(
                q_T=np.zeros((heads * dh, N), bf), k_T=np.zeros((heads * dh, N), bf), v=np.zeros((N, heads * dh), bf)),
                dict(heads=heads, score_max=(41.6 if path == "fast" else None))))
        for name, make in shapes.items():
            kern, args, kw = make()
            args = {k: v for k, v in args.items() if v is not None}
            pk = plan_kw.get({"front": "attn_front_fm", "back": "attn_back_fm", "glu": "ffn_glu_fm"}.get(name, name), {})
            kw = {**kw, **pk}
            if name == "front":
                from nkidnn.kernels.attn_proj import attn_tile_v_weight_tm
                args["wv_t"] = attn_tile_v_weight_tm(np.zeros((F, D), np.float32)).astype(bf)
            t0 = time.time()
            try:
                kern._to_subclass(StandaloneKernel).compile(**args, **kw)
                ck(f"{tag}:{name}", True, f"{time.time() - t0:.1f} s, plan params {pk}")
            except AssertionError as e:
                ck(f"{tag}:{name}", False, f"assert: {str(e)[:200]}")
            except Exception as e:  # noqa: BLE001
                ck(f"{tag}:{name}", False, f"{type(e).__name__}: {str(e)[:200]}")
    print(json.dumps({"checks": len(ck.items), "failed": ck.failed}))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump({"checks": ck.items}, f, indent=1)
    return 0 if not ck.failed else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rules")
    r.add_argument("--out", default=None)
    t = sub.add_parser("trace")
    t.add_argument("--res", default="1024,1456,2048")
    t.add_argument("--residual", default="fp32", choices=["bf16", "fp32"])
    t.add_argument("--heads", type=int, default=2, help="attention2_fm 추적의 head 수(SBUF는 head 수와 무관)")
    t.add_argument("--out", default=None)
    a = p.parse_args()
    return cmd_rules(a) if a.cmd == "rules" else cmd_trace(a)


if __name__ == "__main__":
    sys.exit(main())
