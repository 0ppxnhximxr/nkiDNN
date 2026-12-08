"""L-T3·L-T4 검증: 명세 기반 실행기(SpecRunner + AnimaWiring)를 지금 실행기(KernelDiT)와 대조한다. 인스턴스에서 돈다.

대조 구성(스펙 8.3, 판정 2): KernelDiT(chain="block", fused_cross=True, attention="a2", kernel_edges=True,
compile_edges=True, residual=r) 대 SpecRunner(AnimaWiring(ref, residual=r, compile_edges=True)). 입력은 1024², 배치 1,
t=0.7 기준 입력(~/nkidnn/out/ref_128_b1.pt). 이미 만든 기준 출력: ~/nkidnn/out/res32-runner/main/bf16.pt(bf16 잔차),
~/nkidnn/out/res32-runner/branch/res32.pt(fp32 잔차).

    plans    (장치 없음) 블록 28개마다 계획기의 일정과 KernelDiT의 선택(셀프 상수, 크로스 융합 여부)을 나란히 찍고
             같은지 본다. 배치 1·2, 잔차 bf16·fp32. 1024² 배치 1에서 폴백 0.
    warm     --runner kernel|spec --residual r --kind k: 셀프 상수 종류 k(0부터)의 블록 커널 하나만 컴파일해 캐시를
             채운다(호출 하나에 블록 커널 컴파일 하나). --kind -1이면 종류 수만 찍는다.
    pass     --residual r [--runners kernel,spec] [--rounds R --iters N --cool S]: 한 번 통과를 돌려 바이트 대조
             (서로, 저장된 기준과), FP32 대비 오차, 폴백, 통과 시간(번갈아 잰 호스트 시간).
    multi    --residual r: MultiCoreDiT에 SpecRunner 둘(같은 장치 neuron:0 둘)을 올려 (1) 배치 2를 장치마다 하나씩
             나눈 결과가 혼자 돈 결과와 같은지, (2) run_each로 서로 다른 호출 둘(타임스텝, context, skip_blocks가 다름)을
             동시에 낸 결과가 하나씩 낸 결과와 같은지 본다.
    bcheck   (코어 없음) [--residual bf16,fp32 --batches 1,2]: 실행기가 처음 부를 때 할 컴파일 시점 코어 장벽 검사를
             배선을 CPU에 둔 채 미리 한다(SpecRunner.check_barriers). 통과 기록이 남아 warm/pass는 검사를 건너뛴다.
    compiler --force 블록:절반: 그 절반을 컴파일러 경로(배선의 half_function)로 보낸 통과. FP32 대비 오차와 커널 경로 대조
    descend  장벽 검사를 끄고 이미 아는 칸 표를 비운 채 default가 SBUF 할당 실패로 멈추는 블록(배치 1, 토큰 4160)을
             불러 사다리가 내려가는지(첫 호출 동기화가 try 안에서 실패를 잡는지)
    diag     --level kernel|full --blocks [--chain]: 진단 모드의 블록별 어텐션 통계(log 분모, lse, 최대 점수). 기본은 실제
             통과(블록 28개)에서 고른 블록만 기록한다. --chain은 고른 블록만 이어 붙인 사슬(통과 값이 아니다)
    hostcost (코어 없음) 가짜 배선으로 SpecRunner의 블록당 호스트 장부 비용과 통과마다의 동기화 수
             (첫 통과에서 커널 종류마다 한 번, 둘째부터 0번이어야 한다)
    hostgate (코어 없음) 실행기 계약의 호스트 시험: run_blocks의 key_mask 검사(0.5 값 등), 진단 모드의 블록 고르기,
             kernelized 커널 호출의 키워드 인자 이름 검사

    NKIDNN_SRC=~/nkidnn/link/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \\
        ~/nkidnn/link/remote/spec_runner_check.py pass --residual bf16
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import torch

SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))
sys.path.insert(0, SRC)

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
SAVED = {"bf16": os.path.join(OUT, "res32-runner/main/bf16.pt"), "fp32": os.path.join(OUT, "res32-runner/branch/res32.pt")}
SYSFS = "/sys/devices/virtual/neuron_device/neuron0"
BF = torch.bfloat16


def chip_state():
    thr = {}
    for path in glob.glob(f"{SYSFS}/neuron_core*/stats/hardware/ham_throttle/throttle"):
        core = int(re.search(r"neuron_core(\d+)", path).group(1))
        try:
            with open(path) as f:
                thr[core] = f.read().strip()
        except OSError:
            pass
    try:
        with open(f"{SYSFS}/stats/hardware/temperature") as f:
            temps = [int(v) for v in f.read().split() if v.lstrip("-").isdigit()]
    except OSError:
        temps = []
    return {"throttle": {k: thr[k] for k in sorted(thr)}, "temps": temps}


def load_sd():
    from safetensors.torch import load_file

    from nkidnn.models import cosmos_predict2 as cp2
    return cp2.strip_state_dict_prefix(load_file(MODEL))


def build(kind, sd, residual, device=None, **runner_kw):
    """kind "kernel" -> KernelDiT, "spec" -> SpecRunner(AnimaWiring, **runner_kw)."""
    from nkidnn.models import cosmos_predict2 as cp2
    model = cp2.build_model(sd, dtype=BF)
    if kind == "kernel":
        from nkidnn.models.runner import KernelDiT
        kw = dict(chain="block", fused_cross=True, compile_edges=True, kernel_edges=True, attention="a2")
        if residual != "bf16":
            kw["residual"] = residual
        r = KernelDiT(model, **kw)
    else:
        from nkidnn.models.spec_runner import SpecRunner
        from nkidnn.models.specs.anima_wiring import AnimaWiring
        r = SpecRunner(AnimaWiring(model, residual=residual, compile_edges=True), **runner_kw)
    return r.to(device) if device else r


def same_bytes(a, b):
    """dtype·shape가 같고 메모리 바이트가 같은지(값 비교가 아니다: -0.0과 0.0, NaN 비트도 가린다)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)))


def compare(out, ref):
    d = out.float() - ref.float()
    return {"bytes_equal": same_bytes(out, ref), "rel_l2": (d.norm() / ref.float().norm()).item(),
            "max_abs": d.abs().max().item(), "finite": bool(torch.isfinite(out.float()).all())}


def kinds_of(c_self):
    """셀프 상수 종류(None 포함, 정렬)와 종류마다 첫 블록."""
    kinds = []
    for i, c in enumerate(c_self):
        key = None if c is None else round(float(c), 9)
        if key not in [k for k, _ in kinds]:
            kinds.append((key, i))
    return sorted(kinds, key=lambda kv: (kv[0] is None, kv[0] or 0.0))


# ---------------------------------------------------------------- plans

def cmd_plans(a):
    from nkidnn.kernels.cross_half import cross_half_fits
    from nkidnn.spec.measured import RELAX_PARAMS
    sd = load_sd()
    ok = True
    report = {}
    for residual in ("bf16", "fp32"):
        kd = build("kernel", sd, residual)
        sr = build("spec", sd, residual)
        w = sr.wiring
        same_consts = (kd.c_self == w.c_self) and (kd.c_cross == w.c_cross)
        ok &= same_consts
        # 커널에 넘기는 가중치·변조 가중치·앞뒤 단계 가중치가 KernelDiT의 버퍼와 바이트 단위로 같은가(같은 이름)
        kb = dict(kd.named_buffers())
        wb = dict(w.named_buffers())
        bnames = sorted(n for n in wb if not n.startswith("ref."))
        diff = [n for n in bnames if n not in kb or not same_bytes(wb[n], kb[n])]
        only_kd = sorted(n for n in kb if not n.startswith("ref.") and n not in wb)
        report[f"{residual}_buffers"] = {"compared": len(bnames), "different": diff, "kerneldit_only": only_kd}
        print(json.dumps({f"{residual}_buffers": report[f"{residual}_buffers"]}), flush=True)
        ok &= not diff and not only_kd
        for B in (1, 2):
            sch = sr.schedules(4096, B, 512)
            xb = 4 if residual == "fp32" else 2
            fused = kd.fused_cross and cross_half_fits(2048, kd.num_heads * kd.head_dim, kd.head_dim, 512, B,
                                                       cores=kd._lnc, x_bytes=xb)
            rows = []
            for i, s in enumerate(sch):
                stages = [st for seg in s.segments if seg.kind == "kernel" for st in seg.plan.stages]
                self_c = [dict(st.params).get("score_max") for st in stages if st.kernel == "attention2_fm"][:1]
                plan_fused = any(st.kernel == "cross_half_fm" for st in stages)
                relax = RELAX_PARAMS if s.rung == "relaxed" else {}
                params = [(st.kernel, dict(st.params)) for st in stages
                          if set(dict(st.params)) - {"score_max"} - set(relax.get(st.kernel, {}))]
                match = (plan_fused == fused and (self_c[0] if self_c else None) == kd.c_self[i] and not params)
                rows.append({"block": i, "kerneldit": {"self_score_max": kd.c_self[i], "cross_fused": fused,
                                                       "attention": kd.attention},
                             "plan": {"rung": s.rung, "self_score_max": self_c[0] if self_c else None,
                                      "cross_fused": plan_fused,
                                      "segments": len(s.segments), "params": params,
                                      "fallbacks": [list(map(str, f)) for f in s.fallbacks]},
                             "same_choice": match})
            n_fb = sum(len(r["plan"]["fallbacks"]) > 0 for r in rows)
            all_same = all(r["same_choice"] for r in rows)
            key = f"{residual}_B{B}"
            report[key] = {"same_constants": same_consts, "all_same_choice": all_same,
                           "blocks_with_fallback": n_fb, "rows": rows}
            print(json.dumps({key: {"same_constants": same_consts, "all_same_choice": all_same,
                                    "blocks_with_fallback": n_fb,
                                    "fallback_example": next((r["plan"]["fallbacks"] for r in rows
                                                              if r["plan"]["fallbacks"]), [])}}), flush=True)
            if B == 1:
                ok &= all_same and n_fb == 0
            else:
                # 배치 2: bf16은 칸 표(measured.known_rungs)의 칸으로 간다(default가 아니라 폴백, 이유 기록). fp32는 한 커널
                ok &= all_same and ((n_fb == len(rows)) if residual == "bf16" else (n_fb == 0))
        for i in range(len(kd.c_self)):
            print(f"  block {i:2d}: kerneldit c_self={kd.c_self[i]} c_cross={kd.c_cross[i]} | plan "
                  f"{report[f'{residual}_B1']['rows'][i]['plan']['self_score_max']}", flush=True)
        del kd, sr
    print(json.dumps({"plans_ok": bool(ok)}))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(report, f, indent=1)
    return 0 if ok else 1


# ---------------------------------------------------------------- 공통: 입력

def ref_input():
    ref = torch.load(os.path.join(OUT, "ref_128_b1.pt"))
    return ref["x"], ref["t"], ref["ctx"], ref["out_fp32"]


# ---------------------------------------------------------------- warm

def cmd_warm(a):
    """블록 커널을 컴파일해 캐시를 채운다. --kinds: 셀프 상수 종류 번호들(쉼표). 호출 하나가 코어를 잡는 시간이
    10분을 넘지 않게 묶음 크기를 정한다(배치 1 블록 커널 하나의 첫 컴파일은 약 60~75 s, 모델 적재는 약 1~2분)."""
    from nkidnn.kernels.block import dit_block_fused_fm, embed_fp32_fm
    from nkidnn.kernels.gemm import gemm_fm
    sd = load_sd()
    x, t, ctx, _ = ref_input()
    r = build(a.runner, sd, a.residual, "neuron")
    c_self = r.c_self if a.runner == "kernel" else r.wiring.c_self
    kinds = kinds_of(c_self)
    print(json.dumps({"kinds": [[k, i] for k, i in kinds]}), flush=True)
    todo = [int(k) for k in a.kinds.split(",") if k != ""] if a.kinds else ([] if a.kind < 0 else [a.kind])
    with torch.inference_mode():
        kv = r.prepare_context(ctx.to("neuron", BF).contiguous())
        with torch.neuron.device(0):
            for kind in todo:
                const, blk = kinds[kind]
                t0 = time.time()
                if a.runner == "kernel":
                    kd = r
                    scale1p, shift, gate, _, _ = kd.timestep_modulation(t)
                    patches_T, grid, _ = kd.patchify_cpu(x)
                    embed = embed_fp32_fm if a.residual == "fp32" else gemm_fm
                    x_T = embed(patches_T.to("neuron", BF).contiguous(), kd.edge_embed_w)
                    x_T = x_T[0] if isinstance(x_T, (tuple, list)) else x_T
                    rope_T = kd._rope_T(grid, x_T.device)
                    i, j = blk, 3 * blk

                    def g(n):
                        return getattr(kd, f"b{i}_{n}")
                    k_T, v_t = kv[i]
                    y = dit_block_fused_fm(x_T, scale1p[j], shift[j], gate[j], g("sa_wq"), g("sa_wk"), g("sa_wv"),
                                           g("sa_qn"), g("sa_kn"), rope_T, g("sa_wo"), scale1p[j + 1], shift[j + 1],
                                           gate[j + 1], g("ca_wq"), g("ca_qn"), g("ca_wo"), k_T, v_t, g("ca_cb"),
                                           scale1p[j + 2], shift[j + 2], gate[j + 2], g("ff_w1"), g("ff_w2"),
                                           x.shape[0] * kd.num_heads, head_dim=kd.head_dim,
                                           self_score_max=kd.c_self[i], eps=kd.eps, attn="a2")
                else:
                    w = r.wiring
                    mods = w.timestep_modulation(t)
                    patches_T, grid, _ = w.patchify_cpu(x)
                    x_T = w.embed(patches_T)
                    skey = (x_T.shape[1] // x.shape[0], x.shape[0], w.n_ctx(kv), 0)
                    sch = r.schedules(*skey)
                    y = r._block(blk, x_T, sch[blk], mods, kv, grid, skey)
                torch.neuron.synchronize()
                print(json.dumps({"runner": a.runner, "residual": a.residual, "kind": kind, "score_max": const,
                                  "block": blk, "seconds": round(time.time() - t0, 1),
                                  "out_finite": bool(torch.isfinite(y.float().cpu()).all())}), flush=True)
    return 0


# ---------------------------------------------------------------- pass

def _pass_one(a, sd, residual):
    """잔차 dtype 하나: 실행기들을 만들어 통과를 대조하고(선택) 번갈아 잰다. 끝나면 실행기를 내린다."""
    x, t, ctx, out_fp32 = ref_input()
    names = a.runners.split(",")
    saved = torch.load(SAVED[residual]) if os.path.exists(SAVED[residual]) else None
    result = {"residual": residual, "saved": SAVED[residual] if saved is not None else None}
    live = {}
    with torch.inference_mode():
        for name in names:
            r = build(name, sd, residual, "neuron")
            kv = r.prepare_context(ctx.to("neuron", BF).contiguous())
            t0 = time.time()
            s0 = _SYNCS[0]
            out = r.forward_cpu(x, t, kv)
            first = time.time() - t0
            s1 = _SYNCS[0]
            out = r.forward_cpu(x, t, kv)
            info = {"first_s": round(first, 1), "syncs_first_pass": s1 - s0, "syncs_second_pass": _SYNCS[0] - s1,
                    "vs_fp32": compare(out, out_fp32)}
            if saved is not None:
                info["vs_saved"] = compare(out, saved)
            if name == "spec":
                info["summary"] = r.summary()
                info["fallbacks"] = r.fallbacks()
            else:
                info["cross_path"] = getattr(r, "last_cross_path", None)
            info["residual_dtype_seen"] = str(r.last_residual_dtype)
            live[name] = (r, kv, out)
            result[name] = info
            print(json.dumps({residual: {name: {k: v for k, v in info.items() if k != "summary"}}}), flush=True)
        if "kernel" in live and "spec" in live:
            result["spec_vs_kernel"] = compare(live["spec"][2], live["kernel"][2])
            print(json.dumps({residual: {"spec_vs_kernel": result["spec_vs_kernel"]}}), flush=True)
        if a.rounds > 0:
            per = {n: [] for n in names}
            rounds = []
            for rd in range(a.rounds):
                order = names if rd % 2 == 0 else names[::-1]
                for name in order:
                    r, kv, _ = live[name]
                    if a.cool > 0:
                        time.sleep(a.cool)
                    before = chip_state()
                    ts = []
                    s0 = _SYNCS[0]
                    for _ in range(a.iters):
                        t0 = time.perf_counter()
                        r.forward_cpu(x, t, kv)
                        ts.append((time.perf_counter() - t0) * 1000)
                    after = chip_state()
                    per[name] += ts
                    rounds.append({"round": rd, "runner": name, "min_ms": round(min(ts), 2),
                                   "median_ms": round(sorted(ts)[len(ts) // 2], 2), "first_ms": round(ts[0], 2),
                                   "syncs": _SYNCS[0] - s0, "load_avg": round(os.getloadavg()[0], 2),
                                   "before": before, "after": after})
                    print(json.dumps({residual: {k: v for k, v in rounds[-1].items()
                                                 if k not in ("before", "after")}}), flush=True)
            result["rounds"] = rounds
            firsts = {n: sorted(x_["first_ms"] for x_ in rounds if x_["runner"] == n) for n in names}
            result["timing"] = {n: {"min_ms": round(min(v), 2), "median_ms": round(sorted(v)[len(v) // 2], 2),
                                    "first_of_round_median_ms": firsts[n][len(firsts[n]) // 2]}
                                for n, v in per.items()}
            if len(names) == 2:
                a0 = result["timing"][names[0]]["first_of_round_median_ms"]
                b0 = result["timing"][names[1]]["first_of_round_median_ms"]
                result["timing"]["diff_pct_first_of_round"] = round(100 * (b0 - a0) / a0, 3)
                m0 = result["timing"][names[0]]["median_ms"]
                m1 = result["timing"][names[1]]["median_ms"]
                result["timing"]["diff_pct_median"] = round(100 * (m1 - m0) / m0, 3)
            print(json.dumps({residual: {"timing": result["timing"]}}), flush=True)
    ok = all(result[n]["vs_fp32"]["finite"] for n in names)
    if "spec_vs_kernel" in result:
        ok &= result["spec_vs_kernel"]["bytes_equal"]
    if "spec" in result:
        ok &= not result["spec"]["fallbacks"]
        ok &= result["spec"]["syncs_second_pass"] == 0          # 첫 호출 동기화는 첫 통과에서만
        ok &= all(x_["syncs"] == 0 for x_ in result.get("rounds", []) if x_["runner"] == "spec")
        if saved is not None:
            ok &= result["spec"]["vs_saved"]["bytes_equal"]
    result["pass"] = bool(ok)
    live.clear()
    return result


def cmd_pass(a):
    """잔차 dtype마다(쉼표로 여럿) _pass_one. 확정 측정은 corerun.sh --perf 한 번에 모은다. 통과마다 장치 동기화
    (torch.neuron.synchronize) 수를 센다: SpecRunner는 둘째 통과부터 0이어야 한다."""
    import torch_neuronx
    count_syncs()
    sd = load_sd()
    result = {"src": SRC, "cores": os.environ.get("NEURON_RT_VISIBLE_CORES"), "chip_state_start": chip_state()}
    ok = True
    for residual in a.residual.split(","):
        result[residual] = _pass_one(a, sd, residual)
        ok &= result[residual]["pass"]
    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    result["chip_state_end"] = chip_state()
    result["pass"] = bool(ok)
    short = {k: ({kk: vv for kk, vv in v.items() if kk != "rounds"} if isinstance(v, dict) else v)
             for k, v in result.items()}
    print(json.dumps(short, indent=1, default=str))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(result, f, indent=1, default=str)
    return 0 if ok else 1


# ---------------------------------------------------------------- bcheck

def cmd_bcheck(a):
    """(코어 없음) 실행기가 처음 부를 때 할 코어 장벽 검사를 미리 한다: 배선을 CPU에 두고 SpecRunner.check_barriers를
    부른다(텐서는 모양·dtype만 쓰므로 장치에서 부를 때와 같은 기록 키). 검사기 컴파일은 코어를 쓰지 않는다.
    실행기는 같은 키의 통과 기록을 보고 건너뛴다(warm/pass의 summary()에서 compiled 0으로 확인).

    --ignore-known: 계획기의 이미 아는 칸 표(measured.known_rungs)를 비운다. 그러면 실행기가 default부터 시작해 SBUF
    할당 실패를 만나 스스로 내려가는지 본다(사다리 내려가기의 확인. --rung-dir로 따로 둔 칸 표에 기록된다).
    --blocks: 검사할 블록 번호들(없으면 전부)."""
    from nkidnn.models.spec_runner import RungTable, SpecRunner
    from nkidnn.models.specs.anima_wiring import AnimaWiring
    from nkidnn.models import cosmos_predict2 as cp2
    if a.ignore_known:
        from nkidnn.spec import measured
        measured.known_rungs = lambda: {}
    blocks = [int(b) for b in a.blocks.split(",")] if a.blocks else None
    sd = load_sd()
    x, t, ctx, _ = ref_input()
    res = {"batches": a.batches, "residual": a.residual}
    ok = True
    for residual in a.residual.split(","):
        r = SpecRunner(AnimaWiring(cp2.build_model(sd, dtype=BF), residual=residual, compile_edges=False),
                       rung_table=RungTable(a.rung_dir) if a.rung_dir else None)
        w = r.wiring
        for B in (int(b) for b in a.batches.split(",")):
            xb, tb = torch.cat([x] * B), torch.cat([t] * B)
            with torch.inference_mode():
                kv = r.prepare_context(torch.cat([ctx] * B).to(BF).contiguous())
                mods = w.timestep_modulation(tb)
                patches_T, grid, _ = w.patchify_cpu(xb)
                x_T = torch.zeros((w.spec.dim, patches_T.shape[1]), dtype=w.residual_dtype())
                t0 = time.time()
                try:
                    done = r.check_barriers(x_T, B, mods, kv, grid, blocks)
                    skey = (x_T.shape[1] // B, B, w.n_ctx(kv), 0)
                    info = {"segments": len(done), "compiled": sum(not c["cached"] for c in done),
                            "keys": len({c["key"] for c in done}), "seconds": round(time.time() - t0, 1),
                            "rungs": sorted({r.schedules(*skey)[i].rung for i in (blocks or range(w.num_blocks))}),
                            "rung_events": r.rung_events, "fallbacks": len(r.fallbacks(skey))}
                except RuntimeError as e:
                    info = {"failed": str(e)[:600]}
                    ok = False
            res[f"{residual}_B{B}"] = info
            print(json.dumps({f"{residual}_B{B}": info}), flush=True)
        del r
    res["pass"] = bool(ok)
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(res, f, indent=1)
    return 0 if ok else 1


# ---------------------------------------------------------------- 컴파일러 경로, 사다리(검사 끔), 진단

def _parse_force(text):
    """"0:2,1:0" -> {0: (2,), 1: (0,)}."""
    out = {}
    for item in filter(None, text.split(",")):
        b, h = item.split(":")
        out.setdefault(int(b), ())
        out[int(b)] += (int(h),)
    return out


def cmd_compiler(a):
    """계획기가 커널로 못 보낸 절반을 실행기가 컴파일러 경로(배선의 half_function, torch.compile(backend="neuron"))로
    돌리는 것을 일부러 시험한다(--force 블록:절반). 통과 출력을 FP32 기준과 저장된 커널 경로 출력에 대 본다(느려도
    맞아야 한다: FP32 대비 오차가 커널 경로와 같은 수준)."""
    import torch_neuronx  # noqa: F401
    sd = load_sd()
    x, t, ctx, out_fp32 = ref_input()
    force = _parse_force(a.force)
    r = build("spec", sd, a.residual, "neuron", force_compiler=force, barrier_check=not a.no_barrier_check)
    saved = torch.load(SAVED[a.residual]) if os.path.exists(SAVED[a.residual]) else None
    with torch.inference_mode():
        kv = r.prepare_context(ctx.to("neuron", BF).contiguous())
        t0 = time.time()
        out = r.forward_cpu(x, t, kv)
        first = time.time() - t0
        t0 = time.perf_counter()
        out2 = r.forward_cpu(x, t, kv)
        again_ms = (time.perf_counter() - t0) * 1000
    res = {"residual": a.residual, "force": {str(k): list(v) for k, v in force.items()}, "first_s": round(first, 1),
           "pass_ms": round(again_ms, 1), "vs_fp32": compare(out, out_fp32), "repeat_bytes_equal": same_bytes(out, out2),
           "fallbacks": [list(map(str, f)) for f in r.fallbacks()]}
    if saved is not None:
        res["vs_kernel_path"] = compare(out, saved)
    res["pass"] = bool(res["vs_fp32"]["finite"] and res["vs_fp32"]["rel_l2"] < 1.5 * 0.01057
                       and len(res["fallbacks"]) == sum(len(v) for v in force.values()))
    print(json.dumps(res, indent=1))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(res, f, indent=1)
    return 0 if res["pass"] else 1


def cmd_descend(a):
    """사다리 내려가기를 장벽 검사를 끈 채 칩에서 본다(리뷰 재현: 검사를 끄면 컴파일 실패가 _block의 try 밖에서 터져
    내려가지 않았다). 이미 아는 칸 표를 비우고 default 칸이 SBUF 할당 실패로 멈추는 형상(Anima bf16 배치 1, 샘플당
    토큰 4160 = latent 128 x 130)의 블록 하나를 run_blocks로 부른다. 기대: rung_events에 default -> relaxed, 출력 유한."""
    import tempfile

    import torch_neuronx  # noqa: F401

    from nkidnn.models.spec_runner import RungTable
    from nkidnn.spec import measured
    measured.known_rungs = lambda: {}
    sd = load_sd()
    _, t, ctx, _ = ref_input()
    x = torch.randn(1, 16, 1, a.height, a.width, generator=torch.Generator().manual_seed(0))
    r = build("spec", sd, "bf16", "neuron", barrier_check=False,
              rung_table=RungTable(tempfile.mkdtemp(prefix="nkidnn_rungs_")))
    if a.no_first_sync:
        # 틀린 변형: 첫 호출 동기화를 뺀 실행기(L-T5c 이전). 실패가 사다리 밖에서 터지거나 내려가지 않아야 한다
        r._first_sync = lambda *args, **kw: None
    from nkidnn.kernels.block_gen import compile_code
    escaped = None
    y = None
    with torch.inference_mode():
        kv = r.prepare_context(ctx.to("neuron", BF).contiguous())
        with torch.neuron.device(0):
            p = r.begin_pass(x, t, kv)
            t0 = time.time()
            try:
                y = r.run_blocks(p.x_T, p.batch, p.mods, kv, p.grid, blocks=[int(b) for b in a.blocks.split(",")],
                                 n_ctx=p.n_ctx)
                torch.neuron.synchronize()
            except Exception as e:                      # noqa: BLE001  사다리 밖으로 나온 실패를 기록한다
                escaped = {"type": type(e).__name__, "code": compile_code(str(e)), "message": str(e)[:300]}
            sec = time.time() - t0
    key = (int(p.x_T.shape[1]), 1, int(p.n_ctx), 0)
    res = {"tokens": int(p.x_T.shape[1]), "seconds": round(sec, 1), "no_first_sync": bool(a.no_first_sync),
           "escaped": escaped, "rung_events": r.rung_events, "rungs": sorted({s.rung for s in r.schedules(*key)}),
           "finite": None if y is None else bool(torch.isfinite(y.float().cpu()).all())}
    res["pass"] = bool(escaped is None and res["finite"]
                       and any(e["from"] == "default" and e["code"] in ("NCC_EGCA111", "NCC_IBIR229")
                               for e in r.rung_events))
    print(json.dumps(res, indent=1))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(res, f, indent=1)
    return 0 if res["pass"] else 1


def cmd_diag(a):
    """진단 모드: 블록 안 어텐션의 check=True 출력(log 분모 최소·최대, 빠른 경로의 lse 최소)과 --level full이면 q·k로
    계산한 정확한 최대 점수·lse 최소를 블록별로 모은다(속도 보장 없음, 고른 블록은 단계 커널을 따로 부른다).

    기본(mode "pass"): 실제 통과 하나(블록 28개 전부)를 돌리고 --blocks의 블록만 기록한다.
    --chain(mode "chain"): 임베딩 출력에 --blocks의 블록만 차례로 이어 붙여 돈다. 실제 통과의 값이 아니다(블록 i의
    입력이 블록 i-1의 출력이 아니다). 커널 동작을 빨리 볼 때만 쓴다."""
    import torch_neuronx  # noqa: F401
    sd = load_sd()
    x, t, ctx, _ = ref_input()
    picked = [int(b) for b in a.blocks.split(",")]
    mode = "chain" if a.chain else "pass"
    r = build("spec", sd, a.residual, "neuron", diagnostics=a.level, diag_blocks=None if a.chain else picked)
    with torch.inference_mode():
        kv = r.prepare_context(ctx.to("neuron", BF).contiguous())
        with torch.neuron.device(0):
            p = r.begin_pass(x, t, kv)
            r.run_blocks(p.x_T, p.batch, p.mods, kv, p.grid, blocks=picked if a.chain else None, n_ctx=p.n_ctx)
    rows = [{"mode": mode, **row} for row in r.diag_summary()]
    if sorted({row["block"] for row in rows}) != sorted(set(picked)):
        raise RuntimeError(f"diagnostics recorded blocks {sorted({row['block'] for row in rows})}, asked {picked}")
    for row in rows:
        print(json.dumps(row), flush=True)
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(rows, f, indent=1)
    return 0


# ---------------------------------------------------------------- 호스트 장부 비용, 동기화 수

_SYNCS = [0]


def count_syncs():
    """torch.neuron.synchronize를 세는 것으로 바꾼다(한 번만). _SYNCS[0]이 지금까지 부른 횟수."""
    import types
    neuron = getattr(torch, "neuron", None)
    if neuron is None:
        neuron = torch.neuron = types.SimpleNamespace(synchronize=lambda *a, **k: None)
    orig = neuron.synchronize
    if getattr(orig, "_counting", False):
        return

    def sync(*args, **kw):
        _SYNCS[0] += 1
        return orig(*args, **kw)
    sync._counting = True
    neuron.synchronize = sync


def cmd_hostcost(a):
    """(코어 없음) SpecRunner의 블록당 호스트 장부 비용을 가짜 배선으로 잰다: Anima 명세(블록 28개, 셀프 상수 6종),
    블록 커널은 x_T를 그대로 돌려주는 가짜, 배선의 텐서 자리는 작은 CPU 텐서, 장치 동기화는 세기만 한다(장치 종류만
    neuron으로 보인다). 통과마다 run_blocks 시간과 동기화 수. 기대: 첫 통과에서 커널 종류마다 한 번, 둘째부터 0번."""
    import types

    from torch import nn

    from nkidnn.models.spec_runner import SpecRunner
    from nkidnn.models.specs.anima import anima_block
    count_syncs()
    c_self = [5.545177444479562] * 8 + [11.09] * 10 + [22.18] * 5 + [44.36] * 2 + [None] + [33.27] * 2
    names = (("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo"),
             ("s1p", "shift", "gate", "wq", "qn", "wo", "kT", "v", "cb"), ("s1p", "shift", "gate", "w1", "w2"))

    class FakeWiring(nn.Module):
        num_blocks = 28
        lnc = 2
        device = types.SimpleNamespace(type="neuron", index=0)

        def __init__(self):
            super().__init__()
            self.t = {n: torch.zeros(4) for ns in names for n in ns}
            self.spec = anima_block(a.residual)

        def block_spec(self, i):
            return self.spec

        def self_score_max(self, i):
            return c_self[i]

        def cross_score_max(self, i):
            return 16.6

        def n_ctx(self, context_kv):
            return 512

        def rope(self, grid):
            return self.t["s1p"]

        def half_tensors(self, i, h, half_spec, mods, context_kv):
            return {n: self.t[n] for n in names[h]}

    r = SpecRunner(FakeWiring(), barrier_check=False)
    r.block_fn = lambda x_T, spec, plan, **kw: x_T
    x_T = torch.zeros(1, 4096)
    syncs = []
    for _ in range(3):
        s0 = _SYNCS[0]
        r.run_blocks(x_T, 1, None, None, None, n_ctx=512)
        syncs.append(_SYNCS[0] - s0)
    ts = []
    for _ in range(a.passes):
        t0 = time.perf_counter()
        r.run_blocks(x_T, 1, None, None, None, n_ctx=512)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    kinds = len({(s.segments[0].spec, s.segments[0].plan) for s in r.schedules(4096, 1, 512)})
    res = {"residual": a.residual, "kernel_kinds": kinds, "syncs_per_pass": syncs, "passes": a.passes,
           "block_us_min": round(ts[0] / 28, 2), "block_us_median": round(ts[len(ts) // 2] / 28, 2),
           "load_avg": [round(v, 2) for v in os.getloadavg()]}
    res["pass"] = bool(syncs[0] == kinds and syncs[1] == 0 and syncs[2] == 0)
    print(json.dumps(res))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(res, f, indent=1)
    return 0 if res["pass"] else 1


def _eager_dispatch_py(kernel, args, kwargs, registry):
    """TorchNeuron eager 호출(torch_neuronx/nki_hop.py NKIHOPCaller.__call__의 빠른 길)이 C++ 디스패치 앞에서 파이썬으로
    하는 일을 그대로 한다: 인자 이름 맞추기, 기본값 채우기, 텐서와 상수 나누기, 상수 키 str(tuple(sorted(...))), 등록."""
    import inspect
    f = getattr(kernel, "func", kernel)
    sig = inspect.signature(f)
    names = list(sig.parameters)
    defaults = {k: p.default for k, p in sig.parameters.items() if p.default is not inspect.Parameter.empty}
    t0 = time.perf_counter()
    combined = {**dict(zip(names, args)), **kwargs}
    for n in names:
        if n not in combined:
            combined[n] = defaults[n]
    ordered = tuple(combined[n] for n in names)
    const = {}
    for i, n in enumerate(names):
        if not isinstance(ordered[i], torch.Tensor):
            const[n] = ordered[i]
    key = str(tuple((k, v) for k, v in sorted(const.items())))
    registry[key] = const
    return (time.perf_counter() - t0) * 1e6, key


def cmd_dispatchcost(a):
    """(코어 없음) 블록 커널 호출 하나의 eager 디스패치 앞부분(파이썬) 비용: block_gen_fm(명세·계획 정적 인자) 대
    dit_block_fused_fm(스칼라 정적 인자). Anima 1024² 배치 1 블록 하나의 인자 꼴(텐서는 CPU 빈 텐서). 명세·계획의 문자열
    (repr) 비용을 따로 잰다. C++ 디스패치(_C._nki_dispatch_eager)는 장치가 있어야 해서 재지 않는다."""
    from nkidnn.kernels.block import dit_block_fused_fm
    from nkidnn.kernels.block_gen import block_gen_fm
    from nkidnn.models.specs.anima import anima_block
    from nkidnn.spec.planner import PlanInput, plan_block
    spec = anima_block(a.residual)
    sched = plan_block(spec, PlanInput(tokens=4096, batch=1, n_ctx=512), 27.725887222397812, 16.6)
    seg = sched.segments[0]
    z = torch.zeros(1)
    names = (("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo"),
             ("s1p", "shift", "gate", "wq", "qn", "wo", "kT", "v", "cb"), ("s1p", "shift", "gate", "w1", "w2"))
    gen_kw = {f"h{j}_{n}": z for j in range(3) for n in names[j]}
    gen_kw["rope_T"] = z
    ref_args = (z,) * 25 + (16,)
    ref_kw = {"head_dim": 128, "self_score_max": 27.725887222397812, "eps": 1e-6, "attn": "a2"}
    reg = {}
    out = {}
    for name, kern, args, kw in (("block_gen_fm", block_gen_fm, (z, seg.spec, seg.plan), gen_kw),
                                 ("dit_block_fused_fm", dit_block_fused_fm, ref_args, ref_kw)):
        ts = sorted(_eager_dispatch_py(kern, args, kw, reg)[0] for _ in range(a.iters))
        _, key = _eager_dispatch_py(kern, args, kw, reg)
        out[name] = {"us_min": round(ts[0], 2), "us_median": round(ts[len(ts) // 2], 2), "key_chars": len(key)}
    ts = []
    for _ in range(a.iters):
        t0 = time.perf_counter()
        str(seg.spec)
        str(seg.plan)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    out["repr_spec_plan"] = {"us_min": round(ts[0], 2), "us_median": round(ts[len(ts) // 2], 2),
                             "spec_chars": len(repr(seg.spec)), "plan_chars": len(repr(seg.plan))}
    out["extra_us_median"] = round(out["block_gen_fm"]["us_median"] - out["dit_block_fused_fm"]["us_median"], 2)
    out["load_avg"] = [round(v, 2) for v in os.getloadavg()]
    print(json.dumps(out))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(out, f, indent=1)
    return 0


def cmd_hostgate(a):
    """(코어 없음) 실행기 계약의 호스트 시험. 가짜 배선(CPU 장치, Anima 명세 블록 28개, 블록 커널은 x_T를 돌려주는 가짜).
      mask:*    run_blocks가 받은 key_mask를 검사한다: 0.5 값(리뷰 재현), 꼬리 밖 0, 유효 키 없는 샘플, 꼬리 128타일 초과는
                ValueError. 맞는 CPU 마스크는 통과. device_mask가 돌려준 마스크는 다시 검사하지 않고, 다른 mask_tail로
                오면 다시 검사한다.
      diag:*    diag_blocks를 준 진단 모드가 블록 28개를 다 돌리고 고른 블록만 진단 길(단계 커널)로 보낸다.
      kwargs:*  kernelized의 attention_fm·ffn_half_fm이 키워드 인자 이름을 검사한다(틀린 이름은 TypeError).
      size:*    MOSS 꼴 N 16512: 계획기가 크기 추정으로 stages + 경로별 head 묶음(빠른 4, 일반 6)을 고르고, 생성기 컴파일을
                부르지 않고, run_stages에 묶음 call을 넘기고, 디스크 표에 size_estimate 기록(get은 무시)을 남긴다. 크기
                기록과 내려가기 기록은 같은 키에서 서로 덮지 않는다. N 4224는 default.
      anima_size:*  Anima 1024²의 칸 선택이 그대로(배치 1 default, 배치 2는 아는 구성 표의 칸, size_events 없음).
      sig:*     실행기가 블록·단계 커널 함수에 서명을 달아 둔다(내용은 새로 만든 서명과 같다)."""
    from torch import nn

    from nkidnn.kernels.attention import attention_fm as raw_attention_fm
    from nkidnn.kernels.ffn import ffn_half_fm as raw_ffn_half_fm
    from nkidnn.models import kernelized
    from nkidnn.models import spec_runner as srm
    from nkidnn.models.specs.anima import anima_block
    names = (("s1p", "shift", "gate", "wq", "wk", "wv", "qn", "kn", "wo"),
             ("s1p", "shift", "gate", "wq", "qn", "wo", "kT", "v", "cb"), ("s1p", "shift", "gate", "w1", "w2"))
    L = 4096
    checks = []

    def ck(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:200]})
        print(f"{'PASS' if ok else 'FAIL'} {name}  {str(detail)[:160]}", flush=True)

    class FakeWiring(nn.Module):
        num_blocks = 28
        lnc = 2
        device = torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.t = {n: torch.zeros(4) for ns in names for n in ns}
            self.spec = anima_block("bf16")

        def block_spec(self, i):
            return self.spec

        def self_score_max(self, i):
            return 5.545177444479562

        def cross_score_max(self, i):
            return 16.6

        def n_ctx(self, context_kv):
            return 512

        def rope(self, grid):
            return self.t["s1p"]

        def half_tensors(self, i, h, half_spec, mods, context_kv):
            return {n: self.t[n] for n in names[h]}

    calls = []

    def fake_block(x_T, spec, plan, **kw):
        calls.append(1)
        return x_T

    def runner(**kw):
        r = srm.SpecRunner(FakeWiring(), barrier_check=False, **kw)
        r.block_fn = fake_block
        return r

    x_T = torch.zeros(1, L)
    tail = 128
    good = torch.ones(1, L)
    good[0, L - 50:] = 0.0

    def sec_mask():
        r = runner()
        for name, m, t_ in (("half_values", torch.full((1, L), 0.5), tail),      # 리뷰어 재현: 0.5가 조용히 통과했다
                            ("zero_outside_tail", torch.cat([torch.zeros(1, 1), good[:, 1:]], 1), tail),
                            ("no_valid_key", torch.zeros(1, L), 0),             # 꼬리 = 샘플 전체, 유효 키 0개
                            ("tail_out_of_range", good, L + 128),
                            ("float64", good.double(), tail)):
            try:
                r.run_blocks(x_T, 1, None, None, None, n_ctx=512, key_mask=m, mask_tail=t_)
                ck(f"mask:reject_{name}", False, "accepted")
            except ValueError as e:
                ck(f"mask:reject_{name}", True, e)
        n_check = [0]
        orig_check = srm.check_key_mask

        def counting_check(*args_, **kw_):
            n_check[0] += 1
            return orig_check(*args_, **kw_)
        srm.check_key_mask = counting_check
        try:
            r = runner()
            r.run_blocks(x_T, 1, None, None, None, n_ctx=512, key_mask=good, mask_tail=tail)
            ck("mask:accept_valid_cpu", n_check[0] == 1, f"checks {n_check[0]}")
            dm = r.device_mask(good.clone(), tail)
            n0 = n_check[0]
            r.run_blocks(x_T, 1, None, None, None, n_ctx=512, key_mask=dm, mask_tail=tail)
            ck("mask:device_mask_not_rechecked", n_check[0] == n0, f"checks {n_check[0] - n0}")
            r.run_blocks(x_T, 1, None, None, None, n_ctx=512, key_mask=dm, mask_tail=256)
            ck("mask:other_tail_rechecked", n_check[0] == n0 + 1, f"checks {n_check[0] - n0}")
        finally:
            srm.check_key_mask = orig_check

    def sec_mask_private():
        """device_mask의 캐시와 호출자가 같은 텐서를 나눠 갖지 않는다(리뷰 권고): 받은 텐서를 제자리에서 0.5로 바꿔
        run_blocks에 넘겨도 커널에는 검사를 마친 캐시의 사본(0/1)이 가고, 다시 부른 device_mask도 깨끗하다. 넘긴 CPU
        마스크를 나중에 바꿔도 캐시는 그대로다. 통과당 비용(사본 하나)도 잰다."""
        import dataclasses as _dc

        class MaskedFake(FakeWiring):
            def __init__(self):
                super().__init__()
                h0 = self.spec.halves[0]
                self.spec = _dc.replace(self.spec, halves=(_dc.replace(h0, key_mask=True),) + self.spec.halves[1:])
        masked = MaskedFake()
        got = []

        def capture_block(x_T_, spec, plan, **kw):
            got.append(kw.get("key_mask"))
            return x_T_
        r = srm.SpecRunner(masked, barrier_check=False)
        r.block_fn = capture_block
        src = good.clone()
        dm = r.device_mask(src, tail)
        ck("mask_private:issued_is_a_copy", all(dm is not v and dm.data_ptr() != v.data_ptr()
                                                for v in r._masks.values()) and dm.data_ptr() != src.data_ptr())
        dm.fill_(0.5)                                    # 호출자가 받은 텐서를 제자리에서 바꾼다
        got.clear()
        r.run_blocks(x_T, 1, None, None, None, n_ctx=512, key_mask=dm, mask_tail=tail)
        ok_vals = all(g is not None and g is not dm and bool(torch.equal(g, good)) for g in got)
        ck("mask_private:mutated_issue_not_used", got and ok_vals, f"{len(got)} calls")
        again = r.device_mask(good.clone(), tail)
        ck("mask_private:cache_not_polluted", bool(torch.equal(again, good)), "")
        src.fill_(0.25)                                  # 넘긴 CPU 마스크를 나중에 바꾼다
        ck("mask_private:cpu_source_not_shared", all(bool(torch.equal(v, good)) for v in r._masks.values()), "")
        # 사본이 사라지면 발급 기록도 사라진다(통과마다 하나씩 쌓이지 않는다)
        n_before = len(r._issued)
        for _ in range(50):
            r.device_mask(good, tail)
        import gc
        gc.collect()
        ck("mask_private:issued_records_freed", len(r._issued) <= n_before + 1, f"{n_before} -> {len(r._issued)}")
        ts = []
        for _ in range(500):
            t0 = time.perf_counter()
            r.device_mask(good, tail)
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        ck("mask_private:cost_us", True, f"device_mask cached call median {ts[len(ts) // 2]:.1f} us, "
                                         f"min {ts[0]:.1f} us (CPU device, mask [1, {L}])")

    def sec_diag():
        seen = []
        orig_stages = srm.run_stages

        def fake_stages(x, spec, plan, diag=None, **kw):
            return x
        srm.run_stages = fake_stages
        try:
            r = runner(diagnostics="kernel", diag_blocks=[0, 23, 25])
            r._diag_collect = lambda i, seg, recs, km: seen.append(i)
            calls.clear()
            r.run_blocks(x_T, 1, None, None, None, n_ctx=512)
            ck("diag:picked_blocks_only", seen == [0, 23, 25], seen)
            ck("diag:other_blocks_run", len(calls) == 25, f"block kernel calls {len(calls)}")
            seen.clear()
            r = runner(diagnostics="kernel")
            r._diag_collect = lambda i, seg, recs, km: seen.append(i)
            r.run_blocks(x_T, 1, None, None, None, n_ctx=512, blocks=[0, 23, 25])
            ck("diag:chain_runs_only_listed", seen == [0, 23, 25], seen)
        finally:
            srm.run_stages = orig_stages

    def sec_kwargs():
        for name, fn, raw, n_pos in (("attention_fm", kernelized.attention_fm, raw_attention_fm, 4),
                                     ("ffn_half_fm", kernelized.ffn_half_fm, raw_ffn_half_fm, 6)):
            wrapped = getattr(fn, "kernel", None) is raw
            ck(f"kwargs:{name}_wrapped", wrapped)
            if not wrapped:
                ck(f"kwargs:{name}_rejects_unknown", False, "not wrapped (the eager call would drop the argument)")
                continue
            try:
                fn(*[torch.zeros(1)] * n_pos, not_an_argument=1)
                ck(f"kwargs:{name}_rejects_unknown", False, "accepted")
            except TypeError as e:
                ck(f"kwargs:{name}_rejects_unknown", "not_an_argument" in str(e), e)

    def sec_size():
        """큰 길이: 계획기가 크기 추정으로 stages + head 묶음을 고르고, 실행기가 그것을 디스크 표에 기록(source
        size_estimate, get은 돌려주지 않는다)하고, stages 구간을 head 묶음 call로 run_stages에 넘기는지."""
        import tempfile

        from nkidnn.spec import AttnHalf as _AH
        from nkidnn.spec import BlockSpec as _BS
        from nkidnn.spec import FfnHalf as _FH
        joint = _BS(dim=3072, residual="fp32", halves=(
            _AH(kind="self", heads=24, kv_heads=24, head_dim=128, norm="rms", norm_eps=1e-6, qk_norm="rms",
                qk_norm_eps=1e-6, rope="split_half", qkv_bias=False, out_bias=False, key_mask=False,
                softmax_scale=None, fused=False),
            _FH(norm="rms", norm_eps=1e-6, hidden=8192, kind="glu", act="situ", act_params=(4.0, 25.0), bias=False)))
        glu_names = (names[0], ("s1p", "shift", "gate", "w1", "w2"))

        class MossFake(FakeWiring):
            num_blocks = 3

            def __init__(self):
                super().__init__()
                self.spec = joint

            def self_score_max(self, i):
                return 41.6

            def cross_score_max(self, i):
                return None

            def n_ctx(self, context_kv):
                return 0

            def half_tensors(self, i, h, half_spec, mods, context_kv):
                return {n: self.t[n] for n in glu_names[h]}

        class MossGeneralFake(MossFake):
            def self_score_max(self, i):
                return None

        seen_calls = []
        orig_stages = srm.run_stages

        def fake_stages(x, spec, plan, call=None, **kw):
            seen_calls.append(call)
            return x
        srm.run_stages = fake_stages
        try:
            table = srm.RungTable(tempfile.mkdtemp(prefix="nkidnn_rungs_hostgate_"))
            r = srm.SpecRunner(MossFake(), barrier_check=False, rung_table=table)
            r.block_fn = fake_block
            calls.clear()
            r.run_blocks(torch.zeros(1, 16512), 1, None, None, None, n_ctx=0)
            sch = r.schedules(16512, 1, 0)
            # 빠른 경로: head 6씩 4묶음(어텐션 호출 하나 19.8 GB <= 목표 20 GB)
            ck("size:L16512_fast_stages_g4", all(s.rung == "stages" and s.segments[0].head_groups == 4 for s in sch),
               [(s.rung, s.segments[0].head_groups) for s in sch])
            ck("size:no_generator_compile_call", not calls, f"block_gen_fm calls {len(calls)}")
            ck("size:stage_call_has_groups", len(seen_calls) == 3
               and all(getattr(c, "head_groups", None) == 4 for c in seen_calls),
               [getattr(c, "head_groups", None) for c in seen_calls])
            ck("size:events_recorded", len(r.size_events) == 3 and all(e["head_groups"] == 4 for e in r.size_events),
               r.size_events[:1])
            rec = table.read(sch[0].key, "size_estimate")
            ck("size:disk_record", rec is not None and rec.get("source") == "size_estimate"
               and rec.get("head_groups") == 4 and rec.get("rung") == "stages"
               and str(rec.get("reason", "")).startswith("size_estimate"), rec)
            ck("size:disk_record_not_a_descent", table.get(sch[0].key) is None and table.read(sch[0].key) is None,
               "get() must ignore size records")
            # 일반 경로(상수 None): 경로마다 묶음을 따로 고른다 -> head 4씩 6묶음
            rg = srm.SpecRunner(MossGeneralFake(), barrier_check=False, rung_table=srm.RungTable(
                tempfile.mkdtemp(prefix="nkidnn_rungs_hostgate_")))
            rg.block_fn = fake_block
            seen_calls.clear()
            rg.run_blocks(torch.zeros(1, 16512), 1, None, None, None, n_ctx=0)
            ck("size:L16512_general_stages_g6", all(s.rung == "stages" and s.segments[0].head_groups == 6
                                                    for s in rg.schedules(16512, 1, 0))
               and all(getattr(c, "head_groups", None) == 6 for c in seen_calls),
               [(s.rung, s.segments[0].head_groups) for s in rg.schedules(16512, 1, 0)])
            # 출처마다 따로 저장(리뷰 재현: 내려가기 기록 뒤에 크기 기록을 쓰면 get이 None이 됐다). 같은 키에 descent
            # "split"을 두고 실행기가 크기로 stages를 고르게 하면, 크기 기록이 남고 get은 그대로 "split"이다
            key16 = sch[0].key
            t2 = srm.RungTable(tempfile.mkdtemp(prefix="nkidnn_rungs_hostgate_"))
            t2.put(key16, "split", "test descent")
            r2s = srm.SpecRunner(MossFake(), barrier_check=False, rung_table=t2)
            s2 = r2s.schedules(16512, 1, 0)[0]
            rec2 = t2.read(key16, "size_estimate")
            ck("size:descent_kept_after_size_record", s2.rung == "stages"
               and s2.size_info.get("rung_before_size") == "split" and t2.get(key16) == ("split", "test descent")
               and rec2 is not None and rec2.get("rung") == "stages",
               f"get {t2.get(key16)} size {None if rec2 is None else rec2.get('rung')}")
            t2.put(key16, "relaxed", "test descent 2")          # 반대 순서: 크기 기록 뒤의 내려가기 기록
            rec3 = t2.read(key16, "size_estimate")
            ck("size:size_record_kept_after_descent", t2.get(key16) == ("relaxed", "test descent 2")
               and rec3 is not None and rec3.get("head_groups") == 4, f"get {t2.get(key16)}")
            # 크기 한도 안(N 4224)이면 default, generator 호출, run_stages 안 탄다
            seen_calls.clear()
            calls.clear()
            r2 = srm.SpecRunner(MossFake(), barrier_check=False, rung_table=table)
            r2.block_fn = fake_block
            r2.run_blocks(torch.zeros(1, 4224), 1, None, None, None, n_ctx=0)
            ck("size:L4224_default", all(s.rung == "default" for s in r2.schedules(4224, 1, 0)) and len(calls) == 3
               and not seen_calls and not r2.size_events, f"calls {len(calls)} stages {len(seen_calls)}")
            # 묶음 1인 stages(작은 한도가 아니라 칸을 직접: 디스크 표의 descent 기록)는 call None(지금과 같은 호출열)
            table.put(r2.schedules(4224, 1, 0)[0].key, "stages", "test descent")
            r3 = srm.SpecRunner(MossFake(), barrier_check=False, rung_table=table)
            r3.block_fn = fake_block
            seen_calls.clear()
            r3.run_blocks(torch.zeros(1, 4224), 1, None, None, None, n_ctx=0)
            ck("size:stages_one_group_call_none", seen_calls and all(c is None for c in seen_calls)
               and all(s.segments[0].head_groups == 1 for s in r3.schedules(4224, 1, 0)), seen_calls)
        finally:
            srm.run_stages = orig_stages

    def sec_anima_size():
        """Anima 1024²(배치 1·2, bf16·fp32 잔차)의 칸 선택은 크기 추정식이 바뀌어도 그대로다: 통과(배치 1)는 default이고
        블록 커널 28번(stages 안 탐), 배치 2는 이미 아는 구성 표의 칸(bf16 split, fp32 default), size_events 없음."""
        import dataclasses as _dc

        from nkidnn.spec import measured as _ms
        from nkidnn.spec.planner import shape_key as _sk

        class AnimaFp32(FakeWiring):
            def __init__(self):
                super().__init__()
                self.spec = _dc.replace(self.spec, residual="fp32")
        orig_stages = srm.run_stages
        stage_runs = []

        def fake_stages(x, spec, plan, **kw):
            stage_runs.append(1)
            return x
        srm.run_stages = fake_stages
        try:
            for name, wiring in (("bf16", FakeWiring()), ("fp32", AnimaFp32())):
                r = srm.SpecRunner(wiring, barrier_check=False)
                r.block_fn = fake_block
                calls.clear()
                stage_runs.clear()
                r.run_blocks(x_T, 1, None, None, None, n_ctx=512)
                s1, s2 = r.schedules(L, 1, 512), r.schedules(L, 2, 512)
                from nkidnn.spec.planner import PlanInput as _PI
                k2 = _ms.known_rungs().get(_sk(wiring.spec, _PI(tokens=L, batch=2, lnc=2, n_ctx=512)))
                want2 = k2[0] if k2 else "default"
                ck(f"anima_size:{name}_B1_default_B2_{want2}_no_size_events",
                   all(s.rung == "default" and s.single_kernel and not s.size_info.get("by_size") for s in s1)
                   and all(s.rung == want2 and not s.size_info.get("by_size") for s in s2)
                   and not r.size_events and len(calls) == 28 and not stage_runs,
                   f"B1 rungs {sorted({s.rung for s in s1})} B2 rungs {sorted({s.rung for s in s2})} size_events "
                   f"{len(r.size_events)} block calls {len(calls)} stage runs {len(stage_runs)} program_gb B1 "
                   f"{s1[0].size_info.get('program_gb')} B2 {s2[0].size_info.get('program_gb')}")
        finally:
            srm.run_stages = orig_stages

    def sec_sig():
        """실행기가 블록·단계 커널 함수에 서명(__signature__)을 달아 두고(pin_kernel_signatures), 그 서명이 새로 만든
        서명과 같은지(인자 이름·기본값 그대로)."""
        import inspect

        import nkidnn.kernels.block_gen as _bg
        srm.SpecRunner(FakeWiring(), barrier_check=False)
        bad = []
        for n in srm.RUNNER_KERNELS:
            f = getattr(_bg, n).func
            pinned = f.__dict__.get("__signature__")
            if pinned is None:
                bad.append(f"{n}: not pinned")
                continue
            del f.__signature__
            fresh = inspect.signature(f)
            f.__signature__ = pinned
            if pinned != fresh or list(pinned.parameters) != list(fresh.parameters):
                bad.append(f"{n}: differs")
        ck("sig:runner_kernels_pinned_same_content", not bad,
           bad or f"{len(srm.RUNNER_KERNELS)} kernels, block_gen_fm "
                  f"{len(inspect.signature(_bg.block_gen_fm.func).parameters)} parameters")
        ck("sig:fake_kernel_skipped", srm.pin_kernel_signatures([lambda: None, object()]) == [])

    for sec_name, sec in (("mask", sec_mask), ("mask_private", sec_mask_private), ("diag", sec_diag),
                          ("kwargs", sec_kwargs), ("size", sec_size), ("anima_size", sec_anima_size),
                          ("sig", sec_sig)):
        try:
            sec()
        except Exception as e:  # noqa: BLE001 (시험이 예외로 멈추면 그 절을 실패로 적고 다음 절로)
            ck(f"{sec_name}:error", False, f"{type(e).__name__}: {e}")
    failed = [c["check"] for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(checks, f, indent=1)
    return 0 if not failed else 1


# ---------------------------------------------------------------- multi

def cmd_multi(a):
    from nkidnn.models.multicore import MultiCoreDiT
    sd = load_sd()
    x, t, ctx, _ = ref_input()
    devices = a.devices.split(",")
    multi = MultiCoreDiT(lambda: build("spec", sd, a.residual), devices)
    res = {"devices": devices, "residual": a.residual}
    ok = True
    with torch.inference_mode():
        # (1) 배치 2를 장치마다 하나씩: 행마다 혼자 돈 결과와 같아야 한다
        ctx2 = torch.cat([ctx, torch.zeros_like(ctx)], dim=0)            # 조건, 0 context(빈 프롬프트 같은 것)
        x2 = torch.cat([x, x], dim=0)
        t2 = torch.cat([t, t], dim=0)
        kv2 = multi.prepare_context(ctx2)
        out2 = multi(x2, t2, kv2)
        r0 = multi.runners[0]
        singles = []
        for b in range(2):
            kv = r0.prepare_context(ctx2[b:b + 1].to(devices[0], BF).contiguous())
            singles.append(r0.forward_cpu(x2[b:b + 1], t2[b:b + 1], kv))
        for b in range(2):
            c = compare(out2[b:b + 1], singles[b])
            res[f"split_row{b}"] = c
            ok &= c["bytes_equal"]
        # (2) 서로 다른 호출 둘을 동시에: (조건, t) / (0 context, t2, 블록 22 건너뜀)
        t_b = torch.full_like(t, 0.35)
        calls_ctx = [ctx, torch.zeros_like(ctx)]
        kvs = multi.prepare_context_each(calls_ctx)
        outs = multi.run_each([(x, t, kvs[0], None), (x, t_b, kvs[1], {"skip_blocks": (22,)})])
        devs = multi.each_devices(2)
        ref_a = multi.runners[devs[0]].forward_cpu(x, t, kvs[0])
        ref_b = multi.runners[devs[1]].forward_cpu(x, t_b, kvs[1], skip_blocks=(22,))
        res["each_call0"] = compare(outs[0], ref_a)
        res["each_call1"] = compare(outs[1], ref_b)
        res["each_call1_vs_noskip"] = compare(outs[1], multi.runners[devs[1]].forward_cpu(x, t_b, kvs[1]))
        ok &= res["each_call0"]["bytes_equal"] and res["each_call1"]["bytes_equal"]
        ok &= not res["each_call1_vs_noskip"]["bytes_equal"]          # 블록을 건너뛰면 출력이 달라야 한다
    multi.close()
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(os.path.expanduser(a.out), "w") as f:
            json.dump(res, f, indent=1)
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plans")
    s.add_argument("--out", default=None)
    w = sub.add_parser("warm")
    w.add_argument("--runner", choices=["kernel", "spec"], required=True)
    w.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    w.add_argument("--kind", type=int, default=-1)
    w.add_argument("--kinds", default="", help="종류 번호들(쉼표). 주면 --kind 대신")
    q = sub.add_parser("pass")
    q.add_argument("--residual", default="bf16", help="bf16, fp32 또는 bf16,fp32(차례로)")
    q.add_argument("--runners", default="kernel,spec")
    q.add_argument("--rounds", type=int, default=0)
    q.add_argument("--iters", type=int, default=5)
    q.add_argument("--cool", type=float, default=0.0)
    q.add_argument("--out", default=None)
    m = sub.add_parser("multi")
    m.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    m.add_argument("--devices", default="neuron:0,neuron:0")
    m.add_argument("--out", default=None)
    c = sub.add_parser("bcheck")
    c.add_argument("--residual", default="bf16,fp32")
    c.add_argument("--batches", default="1,2")
    c.add_argument("--blocks", default="", help="검사할 블록 번호들(쉼표). 비우면 전부")
    c.add_argument("--ignore-known", action="store_true", help="이미 아는 칸 표를 비우고 실행기가 스스로 내려가게")
    c.add_argument("--rung-dir", default="", help="실행기 칸 표 폴더(기본 $NKIDNN_RUNG_DIR 또는 ~/.cache/nkidnn/rungs)")
    c.add_argument("--out", default=None)
    cp = sub.add_parser("compiler")
    cp.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    cp.add_argument("--force", default="0:2", help="블록:절반(쉼표). 그 절반을 컴파일러 경로로")
    cp.add_argument("--no-barrier-check", action="store_true")
    cp.add_argument("--out", default=None)
    d = sub.add_parser("descend")
    d.add_argument("--height", type=int, default=128)
    d.add_argument("--width", type=int, default=130)
    d.add_argument("--blocks", default="0")
    d.add_argument("--no-first-sync", action="store_true", help="틀린 변형: 첫 호출 동기화를 뺀다(실패해야 한다)")
    d.add_argument("--out", default=None)
    g = sub.add_parser("diag")
    g.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    g.add_argument("--level", choices=["kernel", "full"], default="full")
    g.add_argument("--blocks", default="0,23,25")
    g.add_argument("--chain", action="store_true", help="실제 통과 대신 고른 블록만 이어 붙여 돈다(값이 통과와 다르다)")
    g.add_argument("--out", default=None)
    hc = sub.add_parser("hostcost")
    hc.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    hc.add_argument("--passes", type=int, default=400)
    hc.add_argument("--out", default=None)
    hg = sub.add_parser("hostgate")
    hg.add_argument("--out", default=None)
    dc = sub.add_parser("dispatchcost")
    dc.add_argument("--residual", choices=["bf16", "fp32"], default="bf16")
    dc.add_argument("--iters", type=int, default=2000)
    dc.add_argument("--out", default=None)
    a = p.parse_args()
    return {"plans": cmd_plans, "warm": cmd_warm, "pass": cmd_pass, "multi": cmd_multi, "bcheck": cmd_bcheck,
            "compiler": cmd_compiler, "descend": cmd_descend, "diag": cmd_diag, "hostcost": cmd_hostcost,
            "hostgate": cmd_hostgate, "dispatchcost": cmd_dispatchcost}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
