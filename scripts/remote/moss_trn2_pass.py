"""M-T1: MOSS 결합 블록과 한 번 통과를 Trn2에서 돌린다(완료 기준 2~5).

명령(Trn2 인스턴스. 코어를 쓰는 것은 corerun.sh로, 컴파일만 하는 것은 코어 없이):

  bcheck  [--tokens 4158 4106] [--text 62 10]     코어 없이: 결합 블록 커널 종류마다(셀프 상수 4가지 + 일반 경로)와 텍스트
          블록의 커널 구간을 코어 장벽 검사기로 컴파일한다(SpecRunner.check_barriers, 0 텐서. 기록이 디스크에 남는다).
          커널 종류별 컴파일 시간과 계획기가 고른 칸·이유를 남긴다.
  warm    --tokens N --blocks i ...                 코어 안: 0 텐서로 블록 i의 커널을 한 번 불러 컴파일해 둔다(추적·NEFF 캐시).
          블록 하나의 첫 호출 시간이 곧 그 커널의 첫 컴파일 시간이다. corerun 호출 하나를 10분 안쪽으로 나눈다.
  warm-edges --text 62 10                           코어 안: 앞뒤 단계(패치 임베딩, 텍스트 임베딩, 마지막 층), 텍스트 블록의
          FFN 커널과 어텐션 컴파일러 경로를 0 텐서로 컴파일해 둔다.
  block   --blocks 13 40                            코어 안: 완료 기준 2. 실제 가중치의 결합 블록 하나를 생성기로 돌려
          FP32 기준 대비 오차를 BF16(기준 구현을 BF16으로)과 비교한다. 입력은 block-prep이 만든 파일.
  block-prep --blocks 13 40                         코어 없이(CPU): GPU 캡처 스텝 25(p062, C32)에서 FP32 기준 구현으로 블록
          입력을 만들고 FP32·BF16 블록 출력을 저장한다.
  pass    [--steps 0 25 49]                          코어 안: 완료 기준 3. 1024²·텍스트 62토큰(정확한 길이) 통과. 조건(C32
          p062, 42블록)·비조건(C32 빈 프롬프트, 블록 22 건너뜀)을 GPU 캡처의 FP32 출력과 비교하고 GPU BF16 값을 나란히 적는다.
  wrong   [--variants ug_swap rope_unrotated mod_swap]   코어 안: 완료 기준 5. 일부러 틀린 배선이 pass 판정에서 걸리는지.
  diag    --blocks ...                               코어 안: 블록 입력에서 앞단과 attention2_fm(check=True)을 따로 불러
          log 분모(최소, 최대)를 적는다(실행 중 상수 감시. 생성기 안에서는 check를 쓸 수 없다).

결과는 ~/nkidnn/out/moss/m_t1/<명령>*.json.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_trn2_common as mc  # noqa: E402

import torch  # noqa: E402

R = mc.OUT / "m_t1"
D, H_, HD, HIDDEN, LAT = 3072, 24, 128, 8192, 128
TOKENS_COND, TOKENS_UNCOND = 64 * 64 + 62, 64 * 64 + 10
# 커널 종류마다 대표 블록(1024² 규칙의 상수: 0 -> 22.18, 1 -> 33.27, 9 -> 44.36, 31 -> 55.45, 36 -> 일반 경로)
KIND_BLOCKS = (0, 1, 9, 31, 36)


# ---------------------------------------------------------------- 0 텐서 배선(컴파일만 할 때)

class ZeroWiring:
    """실제 가중치 없이 모양과 dtype만 맞춘 배선(커널 캐시 키는 텐서 모양·dtype과 명세·계획이다)."""

    def __init__(self, device, constants=None, text=False):
        from nkidnn.models.specs.moss_image import moss_joint_block, moss_self_constants, moss_text_block
        self.device = torch.device(device)
        self.lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
        self.text = text
        self.spec = moss_text_block() if text else moss_joint_block()
        self.num_blocks = 2 if text else 42
        self.c = constants or (([None, None]) if text else moss_self_constants()[0])
        self._z = {}

    def z(self, shape, dtype):
        k = (tuple(shape), dtype)
        if k not in self._z:
            self._z[k] = torch.zeros(shape, dtype=dtype).to(self.device)
        return self._z[k]

    def block_spec(self, i):
        return self.spec

    def self_score_max(self, i):
        return self.c[i]

    def cross_score_max(self, i):
        return None

    @staticmethod
    def n_ctx(kv):
        return 0

    def rope(self, grid):
        H, W, L = grid
        return self.z((2, HD // 2, H * W + L), torch.float32)

    def mods(self):
        f32 = torch.float32
        return {"s1p_a": self.z((42, 1, D), f32), "s1p_f": self.z((42, 1, D), f32), "shift_a": self.z((1, D), f32),
                "gate_a": self.z((1, D), f32), "shift_f": self.z((1, D), f32), "gate_f": self.z((1, D), f32)}

    def half_tensors(self, i, h, half_spec, mods, kv):
        bf, f32 = torch.bfloat16, torch.float32
        F_ = H_ * HD
        if h == 0:
            return {"s1p": self.z((1, D), f32), "shift": self.z((1, D), f32), "gate": self.z((1, D), f32),
                    "wq": self.z((F_ // 128, 128, D // 128, 128), bf), "wk": self.z((F_ // 128, 128, D // 128, 128), bf),
                    "wv": self.z((F_ // 512, 128, D // 128, 512), bf), "qn": self.z((HD,), f32),
                    "kn": self.z((HD,), f32), "wo": self.z((D // 128, 128, F_ // 128, 128), bf)}
        out = {"s1p": self.z((1, D), f32), "w1": self.z((2 * HIDDEN // 128, 128, D // 128, 128), bf),
               "w2": self.z((D // 128, 128, HIDDEN // 128, 128), bf)}
        if self.text:
            out.update(bu=self.z((HIDDEN,), f32), bg=self.z((HIDDEN,), f32), bd=self.z((D,), f32))
        else:
            out.update(shift=self.z((1, D), f32), gate=self.z((1, D), f32))
        return out

    def compiler_half(self, i, h, x_T, mods, kv, grid):
        raise NotImplementedError("compiler halves are not warmed with zero tensors here")


def _runner(wiring):
    from nkidnn.models.spec_runner import SpecRunner
    return SpecRunner(wiring)


def describe(sched):
    d = sched.describe()
    d["single_kernel"] = sched.single_kernel
    return d


# ---------------------------------------------------------------- bcheck(코어 없이)

def cmd_bcheck(a):
    res = {"joint": {}, "text": {}, "kernel_files": mc.kernel_files_hash()}
    for N in a.tokens:
        w = ZeroWiring("cpu")
        r = _runner(w)
        L = N - 4096
        x = torch.zeros(D, N, dtype=torch.float32)
        rows = {}
        for i in a.blocks or KIND_BLOCKS:
            t0 = time.time()
            checks = r.check_barriers(x, 1, w.mods(), None, (64, 64, L), blocks=[i])
            sched = r.schedules(N, 1, 0)[i]
            rows[i] = {"seconds": round(time.time() - t0, 1), "checks": checks, "schedule": describe(sched),
                       "constant": w.c[i]}
            mc.log(f"joint N={N} block {i}: {rows[i]['seconds']}s rung {sched.rung} fallbacks {sched.fallbacks}")
        res["joint"][N] = {"blocks": rows, "rung_events": r.rung_events}
    for L in a.text:
        w = ZeroWiring("cpu", text=True)
        r = _runner(w)
        x = torch.zeros(D, L, dtype=torch.float32)
        t0 = time.time()
        checks = r.check_barriers(x, 1, None, None, (0, 0, L), blocks=[0])
        sched = r.schedules(L, 1, 0)[0]
        res["text"][L] = {"seconds": round(time.time() - t0, 1), "checks": checks, "schedule": describe(sched)}
        mc.log(f"text L={L}: {res['text'][L]['seconds']}s {describe(sched)}")
    mc.write_json(R / f"bcheck{a.tag}.json", res)


# ---------------------------------------------------------------- warm(코어 안, 0 텐서)

def _neuron():
    import torch_neuronx  # noqa: F401
    return torch.device("neuron:0")


def cmd_warm(a):
    dev = _neuron()
    res = {"tokens": a.tokens[0], "blocks": {}}
    N = a.tokens[0]
    w = ZeroWiring(dev)
    r = _runner(w)
    key = (N, 1, 0)
    x = torch.zeros(D, N, dtype=torch.float32).to(dev)
    mods = w.mods()
    for i in a.blocks:
        sched = r.schedules(*key)[i]
        t0 = time.time()
        y = r._block(i, x, sched, mods, None, (64, 64, N - 4096), key)
        torch.neuron.synchronize()
        first = time.time() - t0
        t0 = time.time()
        y = r._block(i, x, r.schedules(*key)[i], mods, None, (64, 64, N - 4096), key)
        torch.neuron.synchronize()
        res["blocks"][i] = {"first_call_s": round(first, 1), "second_call_s": round(time.time() - t0, 3),
                            "constant": w.c[i], "schedule": describe(r.schedules(*key)[i]),
                            "barrier_checks": [c for c in r.barrier_checks if c["block"] == i]}
        del y
        mc.log(f"warm N={N} block {i}: first {first:.1f}s")
    res["rung_events"] = r.rung_events
    mc.write_json(R / f"warm_{N}_{'_'.join(map(str, a.blocks))}.json", res)


def cmd_warm_edges(a):
    """앞뒤 단계와 텍스트 경로의 커널·그래프를 0 텐서로 컴파일해 둔다."""
    from nkidnn.kernels.attn_proj import attn_front_fm
    from nkidnn.models.specs import moss_wiring as mw
    dev = _neuron()
    bf, f32 = torch.bfloat16, torch.float32
    res = {}

    def z(*shape, dtype=bf):
        return torch.zeros(shape, dtype=dtype).to(dev)

    t0 = time.time()
    mw.checked(mw._embed_kernel(), z(LAT, 4096), z(LAT, D), z(D, dtype=f32))
    torch.neuron.synchronize()
    res["patch_embed_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    mw.checked(attn_front_fm, z(D, 4096, dtype=f32), z(1, D, dtype=f32), z(1, D, dtype=f32),
               wv_t=z(2, 128, D // 128, 128), layout="global", v_layout="feature", eps=1e-6, x_norm="rms")
    torch.neuron.synchronize()
    res["final_layer_s"] = round(time.time() - t0, 1)
    for L in a.text:
        t0 = time.time()
        mw.checked(mw._embed_kernel(), z(4096, L), z(4096, D), z(D, dtype=f32))
        torch.neuron.synchronize()
        res[f"text_embed_L{L}_s"] = round(time.time() - t0, 1)
        w = ZeroWiring(dev, text=True)
        r = _runner(w)
        key = (L, 1, 0)
        sched = r.schedules(*key)[0]
        ffn_seg = [s for s in sched.segments if s.kind != "compiler"]
        t0 = time.time()
        x = z(D, L, dtype=f32)
        for seg in ffn_seg:
            kw = r._segment_kw(0, seg, None, None, (0, 0, L))
            r._check_segment(key, 0, sched.segments.index(seg), seg, x, kw)
            from nkidnn.kernels.block_gen import block_gen_fm
            block_gen_fm(x, seg.spec, seg.plan, **kw)
        torch.neuron.synchronize()
        res[f"text_ffn_L{L}_s"] = round(time.time() - t0, 1)
        res[f"text_schedule_L{L}"] = describe(sched)
        t0 = time.time()
        fn = torch.compile(mw.attn_half_math, backend="neuron", fullgraph=True, dynamic=False)
        F_ = H_ * HD
        fn(x, z(D, dtype=f32), None, None, z(F_, D), z(F_, D), z(F_, D), z(HD, dtype=f32), z(HD, dtype=f32), z(D, F_),
           z(2, HD // 2, L, dtype=f32), H_, 1e-6, 1e-6, bq=z(F_, dtype=f32), bk=z(F_, dtype=f32), bv=z(F_, dtype=f32),
           bo=z(D, dtype=f32), cdt=bf)
        torch.neuron.synchronize()
        res[f"text_attn_compiler_L{L}_s"] = round(time.time() - t0, 1)
        mc.log(res)
    mc.write_json(R / f"warm_edges{a.tag}.json", res)


# ---------------------------------------------------------------- 실제 가중치로 칩

def chip_runner():
    from nkidnn.models.specs.moss_wiring import MossRunner
    dev = _neuron()
    w = mc.make_wiring("fp32")
    t0 = time.time()
    w = w.to(dev)
    torch.neuron.synchronize()
    mc.log(f"wiring on {dev} in {time.time() - t0:.1f}s")
    return MossRunner(w), dev


def _timed_blocks(runner, log_rows):
    """runner._block을 감싸 블록마다 걸린 시간을 적는다(첫 호출이면 컴파일 포함)."""
    orig = runner._block

    def wrapped(i, x_T, sched, mods, kv, grid, key=None):
        t0 = time.time()
        y = orig(i, x_T, sched, mods, kv, grid, key)
        torch.neuron.synchronize()
        log_rows.append((i, round(time.time() - t0, 3)))
        return y
    runner._block = wrapped
    return orig


def _judge(got, cap, si, kind, cond):
    f32 = cap["out"]["fp32_c32"][kind][si]
    b16 = cap["out"]["bf16_c32"][kind][si]
    e_trn = mc.rel_l2(got, f32)
    e_bf = mc.rel_l2(b16, f32)
    return {"cond": cond, "kind": kind, "step": cap["steps"][si], "trn2_vs_fp32": e_trn, "gpu_bf16_vs_fp32": e_bf,
            "ratio": e_trn / e_bf, "pass": e_trn <= 1.5 * e_bf and bool(torch.isfinite(got).all()),
            "trn2_vs_gpu_bf16": mc.rel_l2(got, b16)}


def run_pass(runner, cap, ctxs, steps, timing=None):
    rows = []
    for s in steps:
        si = cap["steps"].index(s)
        x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
        for kind, skip in (("cond", ()), ("uncond", (22,))):
            t0 = time.time()
            y = runner.forward_cpu(x, t, ctxs[kind], skip_blocks=skip)
            sec = round(time.time() - t0, 3)
            row = _judge(y, cap, si, kind, "C32")
            row["seconds"] = sec
            rows.append(row)
            mc.log(row)
    return rows


def _contexts(w):
    c = {}
    for kind, pid in (("cond", "p062"), ("uncond", "neg_empty")):
        emb, _ = mc.load_cond("c32", pid)
        t0 = time.time()
        c[kind] = w.prepare_context(emb[None])
        torch.neuron.synchronize()
        mc.log(f"text path {pid} L={emb.shape[0]}: {time.time() - t0:.1f}s")
    return c


def cmd_pass(a):
    runner, dev = chip_runner()
    w = runner.wiring
    cap = mc.load_capture()
    timing = []
    _timed_blocks(runner, timing)
    t0 = time.time()
    ctxs = _contexts(w)
    text_s = round(time.time() - t0, 1)
    rows = run_pass(runner, cap, ctxs, a.steps)
    res = {"rows": rows, "all_pass": all(r["pass"] for r in rows), "text_path_s": text_s,
           "block_seconds": timing, "summary": runner.summary(), "kernel_files": mc.kernel_files_hash(),
           "schedules_cond": {i: describe(s) for i, s in enumerate(runner._schedules.get((TOKENS_COND, 1, 0), []))},
           "schedules_uncond": {i: describe(s) for i, s in enumerate(runner._schedules.get((TOKENS_UNCOND, 1, 0), []))}}
    mc.write_json(R / f"pass{a.tag}.json", res)
    mc.log({"all_pass": res["all_pass"], "ratios": [round(r["ratio"], 3) for r in rows]})


def cmd_wrong(a):
    from nkidnn.models import moss_image as mi
    runner, dev = chip_runner()
    w = runner.wiring
    cap = mc.load_capture()
    ctxs = _contexts(w)
    si = cap["steps"].index(25)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    res = {"variants": {}}
    base = runner.forward_cpu(x, t, ctxs["cond"])
    res["baseline"] = _judge(base, cap, si, "cond", "C32")
    for name in a.variants:
        undo = []
        if name == "ug_swap":
            for i in range(w.num_blocks):
                b = getattr(w, f"b{i}_w1")
                old = b.cpu()
                sw = old.clone()
                sw[0::2], sw[1::2] = old[1::2], old[0::2]
                b.copy_(sw.to(dev))
                undo.append(lambda b=b, old=old: b.copy_(old.to(dev)))
        elif name == "rope_unrotated":
            orig = mi.rope_coordinates

            def coords(h, wd, L, device=None):
                c = orig(h, wd, L, device)
                c[:, 0] = c[:, 2]
                return c
            mi.rope_coordinates = coords
            w._rope_cache.clear()
            undo.append(lambda: (setattr(mi, "rope_coordinates", orig), w._rope_cache.clear()))
        elif name == "mod_swap":
            orig_m = w.host_modulation

            def swapped(tt):
                blk, fin = orig_m(tt)
                return blk[:, [0, 4, 2, 3, 1, 5]], fin
            w.host_modulation = swapped
            w._tmod_cache.clear()
            undo.append(lambda: (delattr(w, "host_modulation"), w._tmod_cache.clear()))
        else:
            raise ValueError(name)
        try:
            y = runner.forward_cpu(x, t, ctxs["cond"])
            row = _judge(y, cap, si, "cond", "C32")
            row["vs_baseline"] = mc.rel_l2(y, base)
        except Exception as e:  # noqa: BLE001 (NaN 검사 등으로 실패하면 그것도 걸린 것이다)
            row = {"error": f"{type(e).__name__}: {str(e)[:300]}", "pass": False}
        finally:
            for f in reversed(undo):
                f()
        row["caught"] = not row["pass"]
        res["variants"][name] = row
        mc.log(name, row)
    after = runner.forward_cpu(x, t, ctxs["cond"])
    res["after_restore_identical"] = bool(torch.equal(after, base))
    res["all_caught"] = all(v["caught"] for v in res["variants"].values())
    mc.write_json(R / f"wrong{a.tag}.json", res)
    mc.log({"all_caught": res["all_caught"], "after_restore_identical": res["after_restore_identical"]})


def cmd_diag(a):
    """블록마다 셀프 어텐션의 log 분모(check=True)를 따로 부른 앞단·attention2_fm으로 잰다(조건 통과, 스텝 a.step)."""
    import math

    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_front_fm
    from nkidnn.models.specs.moss_wiring import checked_all
    runner, dev = chip_runner()
    w = runner.wiring
    cap = mc.load_capture()
    ctxs = _contexts(w)
    si = cap["steps"].index(a.step)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    inputs = {}
    orig = runner._block
    want = set(a.blocks) if a.blocks else set(range(w.num_blocks))

    def grab(i, x_T, sched, mods, kv, grid, key=None):
        if i in want:
            inputs[i] = (x_T.clone(), mods, grid)
        return orig(i, x_T, sched, mods, kv, grid, key)
    runner._block = grab
    runner.forward_cpu(x, t, ctxs["cond"])
    runner._block = orig
    res = {"step": a.step, "blocks": {}}
    for i in sorted(inputs):
        x_T, mods, grid = inputs[i]
        ht = w.half_tensors(i, 0, None, mods, None)
        q, k, v = checked_all(attn_front_fm, x_T, ht["s1p"], ht["shift"], ht["wq"], ht["wk"], ht["wv"], ht["qn"],
                              ht["kn"], w.rope(grid), head_dim=HD, eps=1e-6, norm_eps=1e-6, x_norm="rms")
        c = w.c_self[i]
        o, den = checked_all(attention2_fm, q, k, v, H_, score_max=c, check=True)
        ld = torch.log(den.float().cpu())
        res["blocks"][i] = {"constant": c, "c_prime": None if c is None else math.ceil(c / math.log(2)) * math.log(2),
                            "log_den_min": float(ld.min()), "log_den_max": float(ld.max()), "finite": bool(torch.isfinite(ld).all())}
        mc.log(i, res["blocks"][i])
    mc.write_json(R / f"diag_step{a.step}{a.tag}.json", res)


# ---------------------------------------------------------------- 블록 하나(완료 기준 2)

def cmd_block_prep(a):
    """CPU: 블록 입력과 FP32·BF16 블록 출력."""
    from nkidnn.models import moss_image as mi
    torch.set_num_threads(a.threads)
    cap = mc.load_capture()
    si = cap["steps"].index(25)
    x, t = cap["x"][si], float(cap["timesteps"][si])
    ctx, _ = mc.load_cond("c32", "p062")
    sd = mi.load_official_checkpoint(mc.MODELS / "transformer", dtype=torch.bfloat16)
    cfg = mi.config_from_state_dict(sd)
    r16 = mi.build_model(cfg, device="meta")
    r16.load_official_state_dict(sd, assign=True)
    r32 = mi.build_model(cfg, device="meta")
    r32.load_official_state_dict({k: v.float() for k, v in sd.items()}, assign=True)
    grab = {}
    hooks = [r32.blocks[i].register_forward_pre_hook(lambda m, args, i=i: grab.__setitem__(i, args))
             for i in a.blocks]
    with torch.no_grad():
        r32(x, torch.tensor([t]), ctx[None].float(), None, skip_layers=())
    for h in hooks:
        h.remove()
    out = {"timestep": t, "L": int(ctx.shape[0]), "blocks": {}}
    with torch.no_grad():
        cos, sin = r32.rope(64, 64, ctx.shape[0])
        mod16, _ = r16.modulation(torch.tensor([t]), 1, torch.device("cpu"))
        for i in a.blocks:
            xin, c32, s32, m32 = grab[i]
            y32 = r32.blocks[i](xin, c32, s32, m32)
            # 기준 구현 BF16(공식 BF16 파이프라인과 같은 dtype 정책): 잔차 bf16, 변조 bf16, RoPE 표 bf16
            y16 = r16.blocks[i](xin.to(torch.bfloat16), cos.to(torch.bfloat16), sin.to(torch.bfloat16), mod16)
            out["blocks"][i] = {"x_in": xin[0].t().contiguous(), "y32": y32[0].t().contiguous(),
                                "y16": y16[0].float().t().contiguous()}
            mc.log(f"block {i}: |x| {float(xin.pow(2).mean().sqrt()):.1f}, update rel "
                   f"{mc.rel_l2(y16 - xin.to(torch.bfloat16).float(), y32 - xin):.4e}")
    torch.save(out, R / "block_inputs.pt")


def cmd_block(a):
    rec = torch.load(R / "block_inputs.pt", map_location="cpu", weights_only=True)
    runner, dev = chip_runner()
    w = runner.wiring
    t, L = rec["timestep"], rec["L"]
    mods = w.timestep_modulation(torch.tensor([t]))
    N = 4096 + L
    key = (N, 1, 0)
    res = {"timestep": t, "L": L, "blocks": {}}
    for i in a.blocks:
        b = rec["blocks"][i]
        sched = runner.schedules(*key)[i]
        t0 = time.time()
        y = runner._block(i, b["x_in"].to(dev), sched, mods, None, (64, 64, L), key)
        torch.neuron.synchronize()
        first = time.time() - t0
        y = y.cpu()
        x_in, y32, y16 = b["x_in"], b["y32"], b["y16"]
        e_trn, e_bf = mc.rel_l2(y, y32), mc.rel_l2(y16, y32)
        upd = y32 - x_in
        row = {"constant": w.c_self[i], "schedule": describe(runner.schedules(*key)[i]),
               "first_call_s": round(first, 1), "trn2_vs_fp32": e_trn, "bf16_vs_fp32": e_bf, "ratio": e_trn / e_bf,
               "update_rel_trn2": float((y - y32).norm() / upd.norm()),
               "update_rel_bf16": float((y16 - y32).norm() / upd.norm()),
               "finite": bool(torch.isfinite(y).all())}
        row["pass"] = row["ratio"] <= 1.5 and row["finite"]
        res["blocks"][i] = row
        mc.log(i, row)
    res["barrier_checks"] = runner.barrier_checks
    res["rung_events"] = runner.rung_events
    mc.write_json(R / f"block{a.tag}.json", res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["bcheck", "warm", "warm-edges", "block-prep", "block", "pass", "wrong", "diag"])
    p.add_argument("--tokens", nargs="*", type=int, default=[TOKENS_COND, TOKENS_UNCOND])
    p.add_argument("--text", nargs="*", type=int, default=[62, 10])
    p.add_argument("--blocks", nargs="*", type=int, default=None)
    p.add_argument("--steps", nargs="*", type=int, default=[0, 25, 49])
    p.add_argument("--step", type=int, default=25)
    p.add_argument("--variants", nargs="*", default=["ug_swap", "rope_unrotated", "mod_swap"])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    if a.cmd in ("block", "block-prep") and not a.blocks:
        a.blocks = [13, 40]
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
