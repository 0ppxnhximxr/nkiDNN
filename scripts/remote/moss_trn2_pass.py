"""M-T1·M-T2: MOSS 결합 블록과 한 번 통과를 Trn2에서 돌린다.

명령(Trn2 인스턴스. 코어를 쓰는 것은 corerun.sh로, 컴파일만 하는 것은 코어 없이):

  bcheck  [--tokens 4158 4106] [--text 62 10] [--mask-tail 0]   코어 없이: 결합 블록 커널 종류마다(대표 블록 KIND_BLOCKS)와
          텍스트 블록의 커널 구간을 코어 장벽 검사기로 컴파일한다(SpecRunner.check_barriers, 0 텐서. 기록이 디스크에
          남는다). 커널 종류별 컴파일 시간과 계획기가 고른 칸·이유를 남긴다. --mask-tail T(> 0)면 키 마스크 명세(버킷)와
          꼬리 T로 한다(--tokens는 4096 + 버킷 길이).
  warm    --tokens N --blocks i ... [--mask-tail T] 코어 안: 0 텐서로 블록 i의 커널을 한 번 불러 컴파일해 둔다(추적·NEFF
          캐시). 블록 하나의 첫 호출 시간이 곧 그 커널의 첫 컴파일 시간이다. corerun 호출 하나를 10분 안쪽으로 나눈다.
  warm-edges --text 62 10 [--mask-tail T]           코어 안: 앞뒤 단계(패치 임베딩, 텍스트 임베딩, 마지막 층), 텍스트 블록의
          FFN 커널과 어텐션 컴파일러 경로를 0 텐서로 컴파일해 둔다(--mask-tail > 0이면 어텐션에 키 마스크).
  block   --blocks 13 40                            코어 안: 완료 기준 2. 실제 가중치의 결합 블록 하나를 생성기로 돌려
          FP32 기준 대비 오차를 BF16(기준 구현을 BF16으로)과 비교한다. 입력은 block-prep이 만든 파일.
  block-prep --blocks 13 40                         코어 없이(CPU): GPU 캡처 스텝 25(p062, C32)에서 FP32 기준 구현으로 블록
          입력을 만들고 FP32·BF16 블록 출력을 저장한다.
  pass    [--steps 0 25 49] [--buckets 0] [--check-pad]   코어 안: 완료 기준 3. 1024² 통과(이미지마다 조건 텍스트는 이미지
          id 앞부분). 조건(C32, 42블록)·비조건(C32 빈 프롬프트, 블록 22 건너뜀)을 GPU 캡처의 FP32 출력과 비교하고 GPU BF16
          값을 나란히 적는다. --buckets g(> 0)면 텍스트를 g의 배수로 채우고 키 마스크를 켠다. --check-pad: 블록마다 채운
          토큰 열의 최대 절댓값과 유한성(키 마스크는 곱으로 0을 만들어 채운 토큰이 유한해야 한다).
          판정: 절대(<= 1.5 x GPU BF16), 기준 기록 대비 상대(비율 <= 1.15 x 기준, 같은 코드면 출력 sha256 동일), 칩
          텍스트 경로 대 FP32 계약 계산(<= 0.5%). --save-baseline이면 기준 기록(moss_pass_baseline.json)에 쓴다.
  compare --files a1 b1 [a2 b2 ...]                  버킷 경로(a)와 정확한 길이 경로(b) 출력 쌍의 판정: 경우마다 버킷 경로
          비율 / 정확한 길이 경로 비율 <= 1.15. 여러 쌍을 한 표로.
  wrong-chip [--variants ...] [--buckets 128]        코어 안: 칩 전용 배선(호스트 계약 계산이 거치지 않는 곳)에 일부러 심은
          변이가 pass 판정(상대·바이트·텍스트 대조)에서 걸리는지.
  wrong   [--variants ug_swap rope_unrotated mod_swap]   코어 안: 완료 기준 5. 일부러 틀린 배선이 pass 판정에서 걸리는지.
  diag    --blocks ...                               코어 안: 블록 입력에서 앞단과 attention2_fm(check=True)을 따로 불러
          log 분모(최소, 최대)를 적는다(실행 중 상수 감시. 생성기 안에서는 check를 쓸 수 없다).

결과는 ~/nkidnn/out/moss/<--outdir, 기본 m_t1>/<명령>*.json.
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
# 커널 종류마다 대표 블록. per_block(M-T1): 0 -> C' 22.18, 1 -> 33.27, 9 -> 44.36, 31 -> 55.45, 36 -> 일반 경로.
# shared(M-T2a): 0 -> C' 29.11(40블록), 40 -> 일반 경로.
KIND_BLOCKS = {"per_block": (0, 1, 9, 31, 36), "shared": (0, 40)}


# ---------------------------------------------------------------- 0 텐서 배선(컴파일만 할 때)

class ZeroWiring:
    """실제 가중치 없이 모양과 dtype만 맞춘 배선(커널 캐시 키는 텐서 모양·dtype과 명세·계획이다). key_mask: 버킷 명세."""

    def __init__(self, device, constants="shared", text=False, key_mask=False):
        from nkidnn.models.specs.moss_image import (moss_joint_block, moss_self_constants, moss_shared_constants,
                                                    moss_text_block)
        self.device = torch.device(device)
        self.lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
        self.text = text
        self.spec = moss_text_block(key_mask=key_mask) if text else moss_joint_block(key_mask=key_mask)
        self.num_blocks = 2 if text else 42
        if text:
            self.c = [None, None]
        elif constants == "shared":
            self.c = moss_shared_constants()
        elif constants == "per_block":
            self.c = moss_self_constants()[0]
        else:
            self.c = list(constants)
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

    def residual_dtype(self):
        return torch.float32

    def rope(self, grid):
        H, W, L, Lb = grid
        return self.z((2, HD // 2, H * W + Lb), torch.float32)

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

    def half_function(self, i, h, half_spec, mods, kv, grid):
        raise NotImplementedError("compiler halves are not warmed with zero tensors here (warm-edges does the text one)")


def _runner(wiring, size_limit_gb=None):
    from nkidnn.models.spec_runner import SpecRunner
    return SpecRunner(wiring, size_limit_gb=size_limit_gb)


def describe(sched):
    d = sched.describe()
    d["single_kernel"] = sched.single_kernel
    return d


# ---------------------------------------------------------------- bcheck(코어 없이)

def _mask_args(N, tail, device=None, runner=None):
    """키 마스크 자리: tail > 0이면 모두 1인 [1, N] fp32(모양만 커널 키에 들어간다. 장치면 실행기의 device_mask로 올린다)."""
    if not tail:
        return None
    m = torch.ones(1, N, dtype=torch.float32)
    return runner.device_mask(m, tail) if runner is not None and device is not None else m


def cmd_bcheck(a):
    res = {"joint": {}, "text": {}, "kernel_files": mc.kernel_files_hash(), "mask_tail": a.mask_tail}
    res["constants"] = a.constants
    km = bool(a.mask_tail)
    for N in a.tokens:
        w = ZeroWiring("cpu", a.constants, key_mask=km)
        r = _runner(w)
        L = N - 4096
        x = torch.zeros(D, N, dtype=torch.float32)
        rows = {}
        for i in a.blocks or KIND_BLOCKS[a.constants]:
            t0 = time.time()
            checks = r.check_barriers(x, 1, w.mods(), None, (64, 64, L, L), blocks=[i],
                                      key_mask=_mask_args(N, a.mask_tail), mask_tail=a.mask_tail)
            sched = r.schedules(N, 1, 0, a.mask_tail)[i]
            rows[i] = {"seconds": round(time.time() - t0, 1), "checks": checks, "schedule": describe(sched),
                       "constant": w.c[i]}
            mc.log(f"joint N={N} tail {a.mask_tail} block {i}: {rows[i]['seconds']}s rung {sched.rung} "
                   f"fallbacks {sched.fallbacks}")
        res["joint"][N] = {"blocks": rows, "rung_events": r.rung_events}
    for L in a.text:
        w = ZeroWiring("cpu", text=True, key_mask=km)
        r = _runner(w)
        x = torch.zeros(D, L, dtype=torch.float32)
        t0 = time.time()
        checks = r.check_barriers(x, 1, None, None, (0, 0, L, L), blocks=[0])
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
    res = {"tokens": a.tokens[0], "blocks": {}, "constants": a.constants, "mask_tail": a.mask_tail}
    N = a.tokens[0]
    w = ZeroWiring(dev, a.constants, key_mask=bool(a.mask_tail))
    r = _runner(w, a.size_limit)
    key = (N, 1, 0, a.mask_tail)
    x = torch.zeros(D, N, dtype=torch.float32).to(dev)
    mods = w.mods()
    km = _mask_args(N, a.mask_tail, dev, r)
    grid = (64, 64, N - 4096, N - 4096)
    for i in a.blocks:
        sched = r.schedules(*key)[i]
        t0 = time.time()
        y = r._block(i, x, sched, mods, None, grid, key, km)
        torch.neuron.synchronize()
        first = time.time() - t0
        t0 = time.time()
        y = r._block(i, x, r.schedules(*key)[i], mods, None, grid, key, km)
        torch.neuron.synchronize()
        res["blocks"][i] = {"first_call_s": round(first, 1), "second_call_s": round(time.time() - t0, 3),
                            "constant": w.c[i], "schedule": describe(r.schedules(*key)[i]),
                            "barrier_checks": [c for c in r.barrier_checks if c["block"] == i]}
        del y
        mc.log(f"warm N={N} block {i}: first {first:.1f}s")
    res["rung_events"] = r.rung_events
    mt = f"_m{a.mask_tail}" if a.mask_tail else ""
    mc.write_json(R / f"warm_{a.constants}_{N}{mt}_{'_'.join(map(str, a.blocks))}.json", res)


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
        w = ZeroWiring(dev, text=True, key_mask=bool(a.mask_tail))
        r = _runner(w)
        key = (L, 1, 0)
        sched = r.schedules(*key)[0]
        ffn_seg = [s for s in sched.segments if s.kind != "compiler"]
        t0 = time.time()
        x = z(D, L, dtype=f32)
        for seg in ffn_seg:
            kw = r._segment_kw(0, seg, None, None, (0, 0, L, L))
            r._check_segment(key, 0, sched.segments.index(seg), seg, x, kw)
            from nkidnn.spec.callcheck import kcall
            kcall(r.block_fn, x, seg.spec, seg.plan, **kw)
        torch.neuron.synchronize()
        res[f"text_ffn_L{L}_s"] = round(time.time() - t0, 1)
        res[f"text_schedule_L{L}"] = describe(sched)
        t0 = time.time()
        fn = torch.compile(mw.attn_half_math, backend="neuron", fullgraph=True, dynamic=False)
        F_ = H_ * HD
        kv = mw.key_valid(L, max(1, L - 1), dev) if a.mask_tail else None
        fn(x, z(D, dtype=f32), None, None, z(F_, D), z(F_, D), z(F_, D), z(HD, dtype=f32), z(HD, dtype=f32), z(D, F_),
           z(2, HD // 2, L, dtype=f32), H_, 1e-6, 1e-6, bq=z(F_, dtype=f32), bk=z(F_, dtype=f32), bv=z(F_, dtype=f32),
           bo=z(D, dtype=f32), cdt=bf, key_valid=kv)
        torch.neuron.synchronize()
        res[f"text_attn_compiler_L{L}_s"] = round(time.time() - t0, 1)
        mc.log(res)
    mc.write_json(R / f"warm_edges{a.tag}.json", res)


# ---------------------------------------------------------------- 실제 가중치로 칩

TEXT_NAMES = ("n1", "wq", "wk", "wv", "qn", "kn", "wo", "bq", "bk", "bv", "bo", "w1", "w2", "n2s1p", "bu", "bg", "bd")


def text_contract_copy(w):
    """텍스트 경로의 FP32 계약 계산(moss_wiring.contract_text_fp32)에 필요한 배선 텐서의 CPU 사본(장치로 옮기기 전에
    만든다). 칩 텍스트 경로를 직접 대조하는 기준이고, 장치 버퍼를 바꾸는 변이의 영향을 받지 않는다."""
    import types
    ns = types.SimpleNamespace(num_text_blocks=w.num_text_blocks, head_dim=w.head_dim, rope_base=w.rope_base,
                               heads=w.heads, eps=w.eps, betas=w.betas,
                               t_proj_w=w.t_proj_w.clone(), t_proj_b=w.t_proj_b.clone())
    for j in range(w.num_text_blocks):
        for n in TEXT_NAMES:
            setattr(ns, f"t{j}_{n}", getattr(w, f"t{j}_{n}").clone())
    return ns


def chip_runner(constants="shared", buckets=None, text_copy=False):
    """-> (실행기, 장치) 또는 text_copy=True면 (실행기, 장치, 텍스트 계약용 CPU 사본)."""
    from nkidnn.models.specs.moss_wiring import moss_runner
    dev = _neuron()
    w = mc.make_wiring("fp32", constants=constants, buckets=buckets or None)
    tc = text_contract_copy(w) if text_copy else None
    t0 = time.time()
    w = w.to(dev)
    torch.neuron.synchronize()
    mc.log(f"wiring on {dev} in {time.time() - t0:.1f}s")
    return (moss_runner(w), dev, tc) if text_copy else (moss_runner(w), dev)


def _timed_blocks(runner, log_rows):
    """runner._block을 감싸 블록마다 걸린 시간을 적는다(첫 호출이면 컴파일 포함)."""
    orig = runner._block

    def wrapped(i, x_T, *args, **kw):
        t0 = time.time()
        y = orig(i, x_T, *args, **kw)
        torch.neuron.synchronize()
        log_rows.append((i, round(time.time() - t0, 3)))
        return y
    runner._block = wrapped
    return orig


def _pad_watch(runner, rows):
    """runner._block을 감싸 블록마다 채운 텍스트 토큰 열(시퀀스 끝, 격자 (H, W, L, Lb)의 Lb − L개)의 최대 절댓값과
    유한성을 적는다. 키 마스크는 곱으로 0을 만들어서 채운 토큰이 inf·NaN이면 다음 블록에서 유효 토큰까지 번진다."""
    orig = runner._block

    def wrapped(i, x_T, sched, mods, context_kv, grid, *args, **kw):
        y = orig(i, x_T, sched, mods, context_kv, grid, *args, **kw)
        H, W, L, Lb = grid
        if Lb > L:
            pad = y[:, H * W + L:].float().cpu()
            valid = y[:, :H * W + L].float().cpu()
            rows.append({"block": i, "pad_max_abs": float(pad.abs().max()), "pad_finite": bool(torch.isfinite(pad).all()),
                         "valid_max_abs": float(valid.abs().max())})
        return y
    runner._block = wrapped
    return orig


_CUR = {}            # run_pass가 부르는 중인 통과(image, step, kind): 블록 덤프가 쓴다


def _block_dump(runner, blocks, store):
    """runner._block을 감싸 지정한 블록의 출력에서 유효 토큰 열([이미지 | 텍스트 유효 L], fp32 CPU)을 담는다.
    키: "<image>|<step>|<kind>|<block>". 버킷과 정확한 길이의 차이가 블록을 지나며 어떻게 자라는지 보는 용도."""
    orig = runner._block
    want = set(blocks)

    def wrapped(i, x_T, sched, mods, context_kv, grid, *args, **kw):
        y = orig(i, x_T, sched, mods, context_kv, grid, *args, **kw)
        if i in want:
            H, W, L, Lb = grid
            store[f"{_CUR['image']}|{_CUR['step']}|{_CUR['kind']}|{i}"] = y[:, : H * W + L].float().cpu().clone()
        return y
    runner._block = wrapped
    return orig


def _judge(got, cap, si, kind, cond):
    """절대 판정: FP32 대비 오차가 GPU BF16의 1.5배 이하(커널 합격 기준). MOSS 통과는 실제 비율이 0.23~0.31이라 이것만으로는
    오차가 몇 배 커져도 통과한다(M-T1·M-T2 리뷰). 그래서 pass 명령은 기록한 기준과의 상대 판정을 같이 한다(apply_baseline)."""
    f32 = cap["out"]["fp32_c32"][kind][si]
    b16 = cap["out"]["bf16_c32"][kind][si]
    e_trn = mc.rel_l2(got, f32)
    e_bf = mc.rel_l2(b16, f32)
    ok = e_trn <= 1.5 * e_bf and bool(torch.isfinite(got).all())
    return {"cond": cond, "kind": kind, "step": cap["steps"][si], "trn2_vs_fp32": e_trn, "gpu_bf16_vs_fp32": e_bf,
            "ratio": e_trn / e_bf, "pass_abs": ok, "pass": ok, "trn2_vs_gpu_bf16": mc.rel_l2(got, b16)}


# ---------------------------------------------------------------- 기준 기록과 상대 판정(M-T2c)

BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moss_pass_baseline.json")
REL_TOL = 1.15                 # 기준 비율에 대한 허용 배수(버킷 규칙과 같은 꼴)
TEXT_TOL = 5e-3                # 칩 텍스트 경로 대 FP32 계약 계산(정상 0.08~0.16%, 텍스트 bias 변이 1.4% 이상)


def out_sha256(t):
    return mc.tensor_sha256(t)


def case_key(mode, image, step, kind, constants="shared", residual="fp32"):
    """기준 기록의 키: 경로(exact | b<g>), 셀프 어텐션 상수 규칙, 잔차 dtype, 이미지, 스텝, 종류."""
    return f"{mode}|{constants}|{residual}|{image}|{step}|{kind}"


def load_baseline(path=None):
    import json
    p = path or BASELINE
    if not os.path.exists(p):
        return {"cases": {}}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def apply_baseline(rows, outs, mode, base, code_hash, constants="shared", residual="fp32", allow_no_baseline=False):
    """행마다 기준 기록과 비교한다: 비율이 기준의 REL_TOL배 이하(pass_rel), 같은 코드(kernels, spec, models)면 출력
    sha256이 기준과 같다(bytes_equal). 기준이 없는 행은 실패다(no_baseline). allow_no_baseline이면(처음 기록할 때만)
    상대 판정 없이 둔다."""
    for r in rows:
        k = case_key(mode, r["image"], r["step"], r["kind"], constants, residual)
        b = base["cases"].get(k)
        sha = out_sha256(outs[f"{r['image']}|{r['step']}|{r['kind']}"])
        r.update(sha256=sha, baseline_key=k)
        if b is None:
            r.update(base_ratio=None, ratio_vs_base=None, pass_rel=None, bytes_equal=None, no_baseline=True)
            if not allow_no_baseline:
                r["pass"] = False
            continue
        r["no_baseline"] = False
        r["base_ratio"] = b["ratio"]
        r["ratio_vs_base"] = r["ratio"] / b["ratio"]
        r["pass_rel"] = r["ratio"] <= REL_TOL * b["ratio"]
        r["bytes_equal"] = (sha == b["sha256"]) if b.get("code_hash") == code_hash else None
        r["pass"] = bool(r["pass"] and r["pass_rel"] and r["bytes_equal"] is not False)


def baseline_guard(rows, base, code_hash, allow_no_baseline=False, force=False):
    """기준 기록에 써도 되는지: 모든 행이 절대·텍스트 판정을 통과하고, 기준이 있는 행은 상대 판정(같은 코드면 바이트
    포함)을 통과한다. 기준이 없던 행은 allow_no_baseline(처음 기록)일 때만. 코드 해시가 바뀐 행은 예전 기준 대비 비율
    <= REL_TOL이어야 하고, 넘으면 force일 때만 쓴다(기록에 forced를 남긴다). -> (써도 되는가, 이유 목록, 강제 여부)."""
    why, forced = [], False
    for r in rows:
        name = r.get("baseline_key", "?")
        if not r["pass_abs"]:
            why.append(f"{name}: absolute judgement failed")
        if r.get("pass_text") is False:
            why.append(f"{name}: text-path check failed")
        if r.get("no_baseline"):
            if not allow_no_baseline:
                why.append(f"{name}: no baseline (first record needs --allow-no-baseline)")
            continue
        old = base["cases"].get(name)
        if old is not None and old.get("code_hash") != code_hash:
            if r["ratio"] / old["ratio"] > REL_TOL:
                if force:
                    forced = True
                else:
                    why.append(f"{name}: ratio {r['ratio']:.4f} > {REL_TOL} x previous {old['ratio']:.4f} "
                               "(code changed; --force to record anyway)")
        elif r.get("pass_rel") is False or r.get("bytes_equal") is False:
            why.append(f"{name}: relative or byte judgement failed")
    return not why, why, forced


def save_baseline(rows, code_hash, path=None, forced=False):
    """baseline_guard를 통과한 행만 부른다. 코드가 바뀐 재기록이면 바로 앞 기록(비율, 코드 해시, sha256)과 비율의
    변화를 같이 남긴다."""
    import json
    p = path or BASELINE
    base = load_baseline(p)
    base["about"] = ("MOSS-Image 1024² 통과의 기준 기록(moss_trn2_pass.py pass --save-baseline). 키: 경로|상수 규칙|잔차 dtype|"
                     "이미지|스텝|종류. 경우마다 GPU BF16 대비 비율(ratio = Trn2의 FP32 대비 오차 / GPU BF16의 FP32 대비 오차), "
                     "출력 sha256, 그 출력을 낸 코드의 해시(nkidnn/kernels, spec, models/specs, models). 판정: 비율 <= 1.15 x 기준, "
                     "같은 코드면 sha256 동일, 기준이 없으면 실패. 코드가 바뀐 재기록은 prev(앞 기록)와 ratio_vs_prev를 남긴다.")
    for r in rows:
        k = r["baseline_key"]
        old = base["cases"].get(k)
        rec = {"ratio": r["ratio"], "sha256": r["sha256"], "code_hash": code_hash, "L": r["L"], "Lb": r["Lb"]}
        if old is not None and old.get("code_hash") != code_hash:
            rec["prev"] = {"ratio": old["ratio"], "code_hash": old.get("code_hash"), "sha256": old.get("sha256")}
            rec["ratio_vs_prev"] = r["ratio"] / old["ratio"]
        elif old is not None and "prev" in old:
            rec["prev"], rec["ratio_vs_prev"] = old["prev"], r["ratio"] / old["prev"]["ratio"]
        if forced:
            rec["forced"] = True
        base["cases"][k] = rec
    base["cases"] = dict(sorted(base["cases"].items()))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(base, f, indent=1, ensure_ascii=False)
        f.write("\n")
    mc.log(f"baseline: {len(rows)} cases written to {p}" + (" (forced)" if forced else ""))


def text_check(ctx, emb, tc):
    """칩 텍스트 경로(텍스트 임베딩 + 텍스트 블록 2개)의 유효 토큰 출력을 FP32 계약 계산과 직접 대조한다.
    emb: [L, 4096] 텍스트 인코더 출력(유효 토큰). -> 상대 L2."""
    from nkidnn.models.specs.moss_wiring import contract_text_fp32
    L = ctx.bucket.valid
    with torch.no_grad():
        ref = contract_text_fp32(tc, emb.float(), length=ctx.bucket.length)[:, :L]
    return mc.rel_l2(ctx.text_T[:, :L].float().cpu(), ref)


def run_pass(runner, cap, ctxs, steps, outs=None, image=None):
    rows = []
    for s in steps:
        si = cap["steps"].index(s)
        x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
        for kind, skip in (("cond", ()), ("uncond", (22,))):
            _CUR.update(image=image, step=s, kind=kind)
            t0 = time.time()
            y = runner.forward_cpu(x, t, ctxs[kind], skip_blocks=skip)
            sec = round(time.time() - t0, 3)
            row = _judge(y, cap, si, kind, "C32")
            row.update(seconds=sec, image=image, L=ctxs[kind].bucket.valid, Lb=ctxs[kind].bucket.length)
            rows.append(row)
            if outs is not None:
                outs[f"{image}|{s}|{kind}"] = y.clone()
            mc.log(row)
    return rows


def _contexts(w, cond_pid="p062", embs=None):
    """조건(cond_pid)·비조건(빈 프롬프트) 텍스트 경로. embs: dict를 주면 텍스트 인코더 출력 [L, 4096]을 담는다."""
    c = {}
    for kind, pid in (("cond", cond_pid), ("uncond", "neg_empty")):
        emb, _ = mc.load_cond("c32", pid)
        if embs is not None:
            embs[kind] = emb
        t0 = time.time()
        c[kind] = w.prepare_context(emb[None])
        torch.neuron.synchronize()
        mc.log(f"text path {pid} L={emb.shape[0]}: {time.time() - t0:.1f}s")
    return c


def judged_passes(runner, tc, images, steps, mode, base, code_hash, check_text=True, text_dumps=None,
                  constants="shared", allow_no_baseline=False):
    """이미지마다 텍스트 경로(칩 대 FP32 계약 계산 대조)와 통과(절대 판정 + 기준 대비 상대 판정 + 바이트 대조).
    text_dumps: dict를 주면 텍스트 경로 출력(유효 토큰)을 "<image>|text|<kind>"로 담는다. 기준 키에는 상수 규칙과
    배선의 잔차 dtype이 들어간다. -> (행 목록, 출력 dict, 텍스트 대조 dict, 텍스트 경로 시간 dict)."""
    w = runner.wiring
    rows, outs, texts, text_s = [], {}, {}, {}
    for image in images:
        cap = mc.load_capture(image)
        pid = image.split("_")[0]
        t0 = time.time()
        embs = {}
        ctxs = _contexts(w, pid, embs)
        text_s[image] = round(time.time() - t0, 1)
        if text_dumps is not None:
            for kind, c in ctxs.items():
                text_dumps[f"{image}|text|{kind}"] = c.text_T[:, : c.bucket.valid].float().cpu().clone()
        if check_text and tc is not None:
            for kind, c in ctxs.items():
                e = text_check(c, embs[kind], tc)
                texts[f"{image}|{kind}"] = {"rel_l2": e, "pass": e <= TEXT_TOL, "L": c.bucket.valid, "Lb": c.bucket.length}
                mc.log(f"text check {image} {kind}: {e:.3e}")
        rr = run_pass(runner, cap, ctxs, steps, outs, image)
        for r in rr:
            t = texts.get(f"{image}|{r['kind']}")
            r["text_rel_l2"] = None if t is None else t["rel_l2"]
            r["pass_text"] = None if t is None else t["pass"]
            if t is not None and not t["pass"]:
                r["pass"] = False
        rows += rr
    apply_baseline(rows, outs, mode, base, code_hash, constants, w.residual, allow_no_baseline)
    return rows, outs, texts, text_s


def pass_mode(buckets):
    return "exact" if not buckets else f"b{int(buckets)}"


def cmd_pass(a):
    """통과 품질 표: 이미지(캡처)마다 스텝 x 조건·비조건. 조건 텍스트는 이미지 id의 앞(p062 등), C32. --buckets g면 버킷.

    판정(행의 pass): 절대(FP32 대비 오차 <= 1.5 x GPU BF16, 유한), 기준 기록(--baseline, 기본 moss_pass_baseline.json)
    대비 상대(비율 <= 1.15 x 기준)와 같은 코드면 출력 sha256 동일, 칩 텍스트 경로 대 FP32 계약 계산 <= 0.5%. 기준이
    없는 행은 실패이고(--allow-no-baseline이면 상대 판정 없이 둔다), 상대 판정이 한 행에도 걸리지 않으면 전체가 실패다.
    --save-baseline: baseline_guard를 통과할 때만 쓴다(코드가 바뀐 재기록은 예전 기준 대비 1.15배 이하, 넘으면 --force)."""
    runner, dev, tc = chip_runner(a.constants, a.buckets, text_copy=not a.no_text_check)
    timing, pads = [], []
    if a.block_timing:
        _timed_blocks(runner, timing)
    if a.check_pad:
        _pad_watch(runner, pads)
    dumps = {}
    if a.dump_blocks:
        _block_dump(runner, a.dump_blocks, dumps)
    mode = pass_mode(a.buckets)
    code_hash = mc.kernel_files_hash()
    base = load_baseline(a.baseline)
    rows, outs, texts, text_s = judged_passes(runner, tc, a.images, a.steps, mode, base, code_hash,
                                              check_text=not a.no_text_check,
                                              text_dumps=dumps if a.dump_blocks else None,
                                              constants=a.constants, allow_no_baseline=a.allow_no_baseline)
    if a.dump_blocks:
        from pathlib import Path
        Path(a.dump_dir).mkdir(parents=True, exist_ok=True)
        torch.save(dumps, Path(a.dump_dir) / f"dump{a.tag}.pt")
    rel_checked = sum(r["pass_rel"] is not None for r in rows)
    all_pass = all(r["pass"] for r in rows) and (rel_checked > 0 or a.allow_no_baseline)
    written, why = False, []
    if a.save_baseline:
        ok, why, forced = baseline_guard(rows, base, code_hash, a.allow_no_baseline, a.force)
        if ok:
            save_baseline(rows, code_hash, a.baseline, forced)
            written = True
        else:
            mc.log("baseline NOT written:", why[:8])
    keys = sorted(runner._schedules)
    res = {"constants": a.constants, "buckets": a.buckets, "mode": mode, "rows": rows,
           "all_pass": all_pass, "text_checks": texts,
           "rel_checked": rel_checked, "bytes_checked": sum(r["bytes_equal"] is not None for r in rows),
           "no_baseline_rows": sum(bool(r.get("no_baseline")) for r in rows),
           "allow_no_baseline": a.allow_no_baseline, "baseline_written": written, "baseline_refused": why,
           "text_path_s": text_s, "block_seconds": timing, "summary": runner.summary(),
           "kernel_files": code_hash,
           "schedules": {str(k): {i: describe(s) for i, s in enumerate(runner._schedules[k])} for k in keys}}
    if a.check_pad:
        res["pad_watch"] = {"rows": pads, "all_finite": all(p["pad_finite"] for p in pads),
                            "max_pad_abs": max((p["pad_max_abs"] for p in pads), default=None),
                            "max_valid_abs": max((p["valid_max_abs"] for p in pads), default=None)}
        mc.log({k: v for k, v in res["pad_watch"].items() if k != "rows"})
    mc.write_json(R / f"pass{a.tag}.json", res)
    torch.save(outs, R / f"pass_out{a.tag}.pt")
    mc.log({"all_pass": res["all_pass"], "ratios": [round(r["ratio"], 3) for r in rows],
            "max_ratio": max(r["ratio"] for r in rows), "rel_checked": res["rel_checked"],
            "bytes_checked": res["bytes_checked"], "bytes_equal": sum(bool(r["bytes_equal"]) for r in rows),
            "no_baseline_rows": res["no_baseline_rows"], "baseline_written": written,
            "text": {k: round(v["rel_l2"], 6) for k, v in texts.items()}})
    if not res["all_pass"]:
        raise SystemExit(1)


def _out_path(p):
    """compare의 파일 인자: 절대 경로가 아니면 결과 루트(~/nkidnn/out/moss) 기준."""
    from pathlib import Path
    p = Path(os.path.expanduser(p))
    return p if p.is_absolute() else mc.OUT / p


def cmd_compare(a):
    """pass 출력 파일 쌍(--files a1 b1 [a2 b2 ...], a는 버킷 경로, b는 정확한 길이 경로)을 버킷 규칙으로 판정한다.

    경우(이미지|스텝|종류)마다 두 출력 각각의 비율(FP32 대비 오차 / GPU BF16의 FP32 대비 오차, 같은 캡처)을 구하고
    버킷 경로 비율 / 정확한 길이 경로 비율 <= 1.15면 통과(주 세션이 채택한 규칙, 2026-12-08). 두 출력 사이의 상대 L2와
    바이트 동일도 적는다(폐기한 "GPU BF16 대 FP32 차이의 0.1배" 기준은 쓰지 않는다: 수학적으로 같은 두 경로도 끝자리
    차이가 42블록을 지나며 각 경로의 반올림 잡음 크기까지 자란다). 여러 쌍을 주면 한 표로 낸다(18경우 표:
    m_t2/pass_out_b128.pt m_t2/pass_out_exact.pt m_t2/pass_out_b128_table.pt m_t1/pass_out_table.pt)."""
    files = list(a.files) if a.files else [str(R / f"pass_out{t}.pt") for t in a.tags]
    if len(files) % 2:
        raise SystemExit("compare: --files takes pairs (bucket path, exact path)")
    caps, res = {}, {"pairs": [], "rows": {}, "rule": f"ratio(bucket) / ratio(exact) <= {REL_TOL}",
                     "only_a": [], "only_b": []}
    for fa, fb in zip(files[0::2], files[1::2]):
        fa, fb = _out_path(fa), _out_path(fb)
        res["pairs"].append([str(fa), str(fb)])
        x = torch.load(fa, weights_only=True)
        y = torch.load(fb, weights_only=True)
        res["only_a"] += [f"{fa.name}:{k}" for k in sorted(set(x) - set(y))]
        res["only_b"] += [f"{fb.name}:{k}" for k in sorted(set(y) - set(x))]
        for k in sorted(x):
            if k not in y:
                continue
            image, s, kind = k.split("|")
            if image not in caps:
                caps[image] = mc.load_capture(image)
            cap = caps[image]
            si = cap["steps"].index(int(s))
            f32 = cap["out"]["fp32_c32"][kind][si]
            gpu = mc.rel_l2(cap["out"]["bf16_c32"][kind][si], f32)
            ra, rb = mc.rel_l2(x[k], f32) / gpu, mc.rel_l2(y[k], f32) / gpu
            res["rows"][k] = {"ratio_bucket": ra, "ratio_exact": rb, "bucket_over_exact": ra / rb,
                              "pass": ra / rb <= REL_TOL and bool(torch.isfinite(x[k]).all()),
                              "rel_l2_between": mc.rel_l2(x[k], y[k]), "identical": bool(torch.equal(x[k], y[k])),
                              "gpu_bf16_vs_fp32": gpu, "file_bucket": fa.name, "file_exact": fb.name}
            mc.log(k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in res["rows"][k].items()})
    rs = list(res["rows"].values())
    q = [r["bucket_over_exact"] for r in rs]
    one_sided = bool(res["only_a"] or res["only_b"])
    # 겹치는 경우가 없거나 한쪽에만 있는 경우가 있으면 실패(--allow-partial이면 한쪽에만 있는 경우를 허용한다:
    # 일부 경우만 다시 낸 출력과 바이트 대조할 때)
    res.update(n=len(rs), one_sided=one_sided, allow_partial=a.allow_partial,
               all_pass=bool(rs) and all(r["pass"] for r in rs) and (not one_sided or a.allow_partial),
               all_identical=bool(rs) and all(r["identical"] for r in rs),
               bucket_over_exact_min=min(q, default=None), bucket_over_exact_max=max(q, default=None))
    name = a.name or ("compare_" + "_".join(_out_path(f).stem for f in files[:2]))
    mc.write_json(R / f"{name}.json", res)
    mc.log({k: v for k, v in res.items() if k not in ("rows", "pairs", "only_a", "only_b")},
           {"only_a": len(res["only_a"]), "only_b": len(res["only_b"])})
    if not res["all_pass"]:
        raise SystemExit(1)


def block_gflop(N, D=D, hidden=HIDDEN):
    """결합 블록 하나의 행렬곱 GFLOP(토큰 N, 배치 1): 토큰당 2(4D² + 3DH) + 어텐션 4D·N²."""
    return (N * 2 * (4 * D * D + 3 * D * hidden) + 4 * D * N * N) / 1e9


def cmd_neff(a):
    """(코어 없음) 결합 블록 커널(대표 블록 a.blocks의 구간 하나, 토큰 a.tokens)을 검사기 없이 컴파일해
    <dump-dir>/neff/<N>_m<꼬리>_b<블록>/kernel.neff로 남긴다. 장치 시간은 kbench.py(nrtpy device)로 잰다."""
    import json as _json
    from pathlib import Path

    try:
        from nkidnn.spec.barrier import barrier_check
    except ImportError:            # K1-T9 이전 트리(옛 커널 사본과 시간을 비교할 때)
        from nkidnn.kernels.block_gen import barrier_check
    out = {}
    for N in a.tokens:
        w = ZeroWiring("cpu", a.constants, key_mask=bool(a.mask_tail))
        r = _runner(w)
        x = torch.zeros(D, N, dtype=torch.float32)
        grid = (64, 64, N - 4096, N - 4096)
        for i in a.blocks or KIND_BLOCKS[a.constants]:
            sched = r.schedules(N, 1, 0, a.mask_tail)[i]
            if len(sched.segments) != 1 or sched.segments[0].kind != "kernel":
                raise RuntimeError(f"block {i}: not a single kernel ({describe(sched)})")
            seg = sched.segments[0]
            kw = r._segment_kw(i, seg, w.mods(), None, grid, _mask_args(N, a.mask_tail))
            d = Path(a.dump_dir) / "neff" / f"{N}_m{a.mask_tail}_b{i}"
            t0 = time.time()
            barrier_check(r.block_fn, dict(x_T=x, spec=seg.spec, plan=seg.plan, **kw), artifacts_dir=str(d),
                          checker=False)
            out[f"{N}_b{i}"] = {"neff": str(d / "kernel.neff"), "seconds": round(time.time() - t0, 1),
                                "constant": w.c[i], "gflop": block_gflop(N)}
            mc.log(out[f"{N}_b{i}"])
    mc.write_json(R / f"neff{a.tag}.json", out)
    print(_json.dumps(out))


def _exact_ratio(image, step, kind, path=None):
    """정확한 길이 통과(pass_exact.json 등)에서 같은 경우의 (FP32 대비 오차 ÷ GPU BF16 오차)."""
    import json
    rows = json.load(open(path or (R / "pass_exact.json")))["rows"]
    for r in rows:
        if r["image"] == image and r["step"] == step and r["kind"] == kind:
            return r["ratio"]
    raise KeyError((image, step, kind))


def cmd_wrong_bucket(a):
    """버킷 경로 판정 기준(b: 버킷 통과의 비율 ÷ 정확한 길이 통과의 비율 ≤ 1.15)이 틀린 배선을 거르는지 칩에서 본다.
    버킷 128, p062, 스텝 25 조건 하나. 변형: mask_off(채운 key를 빼지 않음: 결합 블록 키 마스크와 텍스트 블록 SDPA 마스크를
    모두 1로), image_f_bucket(RoPE의 이미지 f 좌표를 실제 길이 대신 버킷 길이로). 둘 다 실행 중 입력만 바뀌어 새 컴파일이 없다."""
    from nkidnn.models.specs import moss_wiring as mw
    runner, dev = chip_runner(a.constants, a.buckets or 128)
    w = runner.wiring
    image = mc.CAPTURE_ID
    cap = mc.load_capture(image)
    si = cap["steps"].index(25)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    emb = mc.load_cond("c32", "p062")[0][None]
    ex = _exact_ratio(image, 25, "cond")
    ctx = w.prepare_context(emb)
    base = runner.forward_cpu(x, t, ctx)
    res = {"exact_ratio": ex, "baseline": _judge(base, cap, si, "cond", "C32"), "variants": {}}
    res["baseline"]["ratio_vs_exact"] = res["baseline"]["ratio"] / ex
    orig_rope = mw.rope_kernel_table
    for name in a.variants:
        if name == "mask_off":
            def km(hw, b):
                return torch.ones(1, hw + b.length, dtype=torch.float32)

            def kv(grid):
                H, W, L, Lb = (int(g) for g in grid)
                return torch.ones(H * W + Lb, dtype=torch.bool).to(w.device)
            w.key_mask_cpu, w.key_valid = km, kv
        elif name == "image_f_bucket":
            def rk(h, wd, L, hd, base_, length=None):
                return orig_rope(h, wd, L if length is None else length, hd, base_, length=length)
            mw.rope_kernel_table = rk
        else:
            raise ValueError(name)
        w._rope_cache.clear()
        try:
            c = w.prepare_context(emb)
            y = runner.forward_cpu(x, t, c)
            row = _judge(y, cap, si, "cond", "C32")
            row["ratio_vs_exact"] = row["ratio"] / ex
            row["vs_baseline"] = mc.rel_l2(y, base)
        except Exception as e:  # noqa: BLE001 (예외는 판정 실패와 따로 적는다)
            row = {"error": f"{type(e).__name__}: {str(e)[:300]}", "ratio_vs_exact": None}
        finally:
            for attr in ("key_mask_cpu", "key_valid"):
                if attr in w.__dict__:
                    delattr(w, attr)
            mw.rope_kernel_table = orig_rope
            w._rope_cache.clear()
        # result: "caught"(판정 기준을 넘음) / "missed"(판정을 통과) / "error"(돌다가 예외: 판정으로 걸린 것이 아니다)
        row["result"] = "error" if "error" in row else ("caught" if row["ratio_vs_exact"] > REL_TOL else "missed")
        row["caught"] = row["result"] == "caught"
        res["variants"][name] = row
        mc.log(name, row)
    after = runner.forward_cpu(x, t, w.prepare_context(emb))
    res["after_restore_identical"] = bool(torch.equal(after, base))
    res["all_caught"] = all(v["result"] == "caught" for v in res["variants"].values())
    res["errors"] = [k for k, v in res["variants"].items() if v["result"] == "error"]
    mc.write_json(R / f"wrong_bucket{a.tag}.json", res)
    mc.log({"all_caught": res["all_caught"], "after_restore_identical": res["after_restore_identical"],
            "baseline_ratio_vs_exact": res["baseline"]["ratio_vs_exact"]})


CHIP_WRONGS = ("rope_text_plus1", "text_bu_bg", "text_bq_bk", "mask_last_valid")


def _chip_mutation(name, w, buckets):
    """칩 전용 배선(호스트 계약 계산이 거치지 않는 곳)을 일부러 틀리게 한다. -> 되돌리는 함수 목록.
    rope_text_plus1: 결합 RoPE 표의 텍스트 좌표 f를 +1(rope()가 쓰는 moss_image.rope_coordinates). text_bu_bg,
    text_bq_bk: 텍스트 블록 bias 버퍼를 서로 바꾼다(장치 텐서). mask_last_valid: 마지막 유효 텍스트 키를 마스크로 가린다
    (결합 블록 키 마스크와 텍스트 블록 SDPA 마스크 둘 다. 버킷일 때만)."""
    from nkidnn.models import moss_image as mi
    undo = []
    if name == "rope_text_plus1":
        orig = mi.rope_coordinates

        def coords(h, wd, L, device=None):
            c = orig(h, wd, L, device)
            if h * wd > 0:
                c[h * wd:, 1] += 1
            return c
        mi.rope_coordinates = coords
        undo.append(lambda: setattr(mi, "rope_coordinates", orig))
    elif name in ("text_bu_bg", "text_bq_bk"):
        n1, n2 = ("bu", "bg") if name == "text_bu_bg" else ("bq", "bk")
        for j in range(w.num_text_blocks):
            ta, tb = getattr(w, f"t{j}_{n1}"), getattr(w, f"t{j}_{n2}")
            va, vb = ta.cpu().clone(), tb.cpu().clone()
            ta.copy_(vb.to(ta.device))
            tb.copy_(va.to(tb.device))
            undo.append(lambda ta=ta, tb=tb, va=va, vb=vb: (ta.copy_(va.to(ta.device)), tb.copy_(vb.to(tb.device))))
    elif name == "mask_last_valid":
        if not buckets:
            raise ValueError("mask_last_valid needs buckets (the exact-length path has no key mask)")
        okm, okv = w.key_mask_cpu, w.key_valid

        def km(hw, b):
            m = okm(hw, b).clone()
            m[0, hw + b.valid - 1] = 0.0
            return m

        def kv(grid):
            m = okv(grid).clone()
            H, W, L, Lb = (int(g) for g in grid)
            m[H * W + L - 1] = False
            return m
        w.key_mask_cpu, w.key_valid = km, kv
        undo.append(lambda: [delattr(w, n) for n in ("key_mask_cpu", "key_valid") if n in w.__dict__])
    else:
        raise ValueError(name)
    w._rope_cache.clear()
    undo.append(w._rope_cache.clear)
    return undo


def cmd_wrong_chip(a):
    """칩 전용 배선 변이가 pass 판정(절대, 기준 대비 상대, 같은 코드면 바이트, 칩 텍스트 경로 대 FP32 계약 계산)에서
    걸리는지(M-T2 리뷰 권고 1). 이미지 a.images[0], 스텝 a.steps, 조건·비조건. 변이마다 어느 판정이 걸었는지 적는다.
    마지막에 변이를 모두 되돌린 실행이 처음 실행과 바이트 동일한지 본다."""
    runner, dev, tc = chip_runner(a.constants, a.buckets, text_copy=True)
    w = runner.wiring
    mode = pass_mode(a.buckets)
    code_hash = mc.kernel_files_hash()
    base = load_baseline(a.baseline)
    images = a.images[:1]
    rows0, outs0, texts0, _ = judged_passes(runner, tc, images, a.steps, mode, base, code_hash, constants=a.constants)
    res = {"mode": mode, "image": images[0], "steps": a.steps, "baseline_run": _wrong_summary(rows0, texts0),
           "variants": {}}
    mc.log("baseline run", res["baseline_run"])
    variants = [v for v in a.variants if v != "mask_last_valid" or a.buckets]
    for name in variants:
        undo = _chip_mutation(name, w, a.buckets)
        try:
            rows, outs, texts, _ = judged_passes(runner, tc, images, a.steps, mode, base, code_hash, constants=a.constants)
            row = _wrong_summary(rows, texts)
            row["result"] = "caught" if row["caught_by"] else "missed"
        except Exception as e:  # noqa: BLE001 (예외는 판정으로 걸린 것과 따로 적는다)
            row = {"result": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            for f in reversed(undo):
                f()
        res["variants"][name] = row
        mc.log(name, row)
    rows1, outs1, _, _ = judged_passes(runner, tc, images, a.steps, mode, base, code_hash, constants=a.constants)
    res["after_restore_identical"] = all(torch.equal(outs1[k], outs0[k]) for k in outs0)
    res["all_caught"] = all(v["result"] == "caught" for v in res["variants"].values())
    res["caught_without_bytes"] = {k: [c for c in v.get("caught_by", []) if c != "bytes"]
                                   for k, v in res["variants"].items()}
    mc.write_json(R / f"wrong_chip{a.tag}.json", res)
    mc.log({"all_caught": res["all_caught"], "after_restore_identical": res["after_restore_identical"],
            "caught_without_bytes": res["caught_without_bytes"]})


def _wrong_summary(rows, texts):
    """변이 판정 요약: 경우마다의 비율과 기준 대비 배수, 걸린 판정의 종류."""
    by = set()
    for r in rows:
        if not r["pass_abs"]:
            by.add("abs")
        if r["pass_rel"] is False:
            by.add("rel")
        if r["bytes_equal"] is False:
            by.add("bytes")
        if r["pass_text"] is False:
            by.add("text")
        if r.get("no_baseline"):
            by.add("no_baseline")
    rel = [r["ratio_vs_base"] for r in rows if r["ratio_vs_base"] is not None]
    return {"caught_by": sorted(by), "ratios": [round(r["ratio"], 4) for r in rows],
            "ratio_vs_base": [round(v, 3) for v in rel], "ratio_vs_base_max": max(rel, default=None),
            "text_rel_l2": {k: v["rel_l2"] for k, v in texts.items()},
            "cases": [f"{r['step']}|{r['kind']}" for r in rows]}


def cmd_amplify(a):
    """끝자리 차이가 블록 하나를 지나며 얼마나 커지는지(대조 실험): 정확한 길이 통과(p062, 스텝 25 조건)에서 블록 1의
    입력 x0(블록 0의 출력)을 잡아, 상대 크기 eps의 fp32 잡음을 얹은 x0'로 블록 1을 다시 부르고 출력 차이를 잰다. 같은
    x0으로 다시 부른 것은 바이트 동일해야 한다(결정성)."""
    runner, dev = chip_runner(a.constants, a.buckets or None)
    w = runner.wiring
    cap = mc.load_capture()
    si = cap["steps"].index(25)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    ctxs = _contexts(w)
    orig = runner._block
    got = {}

    def grab(i, x_T, *args, **kw):
        y = orig(i, x_T, *args, **kw)
        if i == 1:
            got["x0"], got["args"], got["kw"], got["y1"] = x_T.clone(), args, kw, y.clone()
        return y
    runner._block = grab
    runner.forward_cpu(x, t, ctxs["cond"])
    runner._block = orig
    x0, y1 = got["x0"], got["y1"].cpu()
    res = {"rows": []}
    again = orig(1, x0, *got["args"], **got["kw"]).cpu()
    res["repeat_identical"] = bool(torch.equal(again, y1))
    for eps in a.eps:
        g = torch.Generator().manual_seed(0)
        noise = torch.randn(tuple(x0.shape), generator=g, dtype=torch.float32)
        xp = (x0.cpu() * (1 + eps * noise)).to(dev)
        yp = orig(1, xp, *got["args"], **got["kw"]).cpu()
        row = {"eps": eps, "input_rel_l2": mc.rel_l2(xp, x0), "block1_out_rel_l2": mc.rel_l2(yp, y1)}
        row["gain"] = row["block1_out_rel_l2"] / row["input_rel_l2"]
        res["rows"].append(row)
        mc.log(row)
    mc.write_json(R / f"amplify{a.tag}.json", res)
    mc.log({"repeat_identical": res["repeat_identical"]})


def cmd_growth(a):
    """두 블록 덤프(pass --dump-blocks) 사이의 차이를 블록마다: 텍스트 경로 출력과 블록 출력(유효 토큰)의 상대 L2,
    이미지 토큰만, 텍스트 토큰만, 최대 절대 차이. 버킷 대 정확한 길이의 차이가 어디서 생겨 어떻게 자라는지."""
    x = torch.load(a.files[0], weights_only=True)
    y = torch.load(a.files[1], weights_only=True)
    rows = []

    def sortkey(k):
        p = k.split("|")
        return (p[0], p[1], p[2], -1 if p[1] == "text" else int(p[3]))
    for k in sorted((k for k in x if k in y), key=sortkey):
        u, v = x[k], y[k]
        p = k.split("|")
        row = {"key": k, "rel_l2": mc.rel_l2(u, v), "max_abs": float((u - v).abs().max()),
               "identical": bool(torch.equal(u, v))}
        if p[1] != "text":
            wd, ht = (int(n) for n in p[0].split("_")[1].split("x"))
            hw = (wd // 16) * (ht // 16)                    # 이미지 토큰 수(latent는 픽셀의 1/16)
            row.update(image_rel_l2=mc.rel_l2(u[:, :hw], v[:, :hw]), text_rel_l2=mc.rel_l2(u[:, hw:], v[:, hw:]))
        rows.append(row)
        mc.log(row)
    mc.write_json(R / f"{a.name or 'growth'}.json", {"a": a.files[0], "b": a.files[1], "rows": rows})


def cmd_wrong(a):
    from nkidnn.models import moss_image as mi
    runner, dev = chip_runner(a.constants)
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
    runner, dev = chip_runner(a.constants)
    w = runner.wiring
    cap = mc.load_capture()
    ctxs = _contexts(w)
    si = cap["steps"].index(a.step)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    inputs = {}
    orig = runner._block
    want = set(a.blocks) if a.blocks else set(range(w.num_blocks))

    def grab(i, x_T, sched, mods, kv, grid, *args, **kw):
        if i in want:
            inputs[i] = (x_T.clone(), mods, grid)
        return orig(i, x_T, sched, mods, kv, grid, *args, **kw)
    runner._block = grab
    runner.forward_cpu(x, t, ctxs["cond"])
    runner._block = orig
    res = {"step": a.step, "constants": a.constants, "blocks": {}}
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
    torch.save(out, R / f"block_inputs_{'_'.join(map(str, a.blocks))}.pt")


def cmd_block(a):
    rec = torch.load(R / f"block_inputs_{'_'.join(map(str, a.blocks))}.pt", map_location="cpu", weights_only=True)
    runner, dev = chip_runner(a.constants)
    w = runner.wiring
    t, L = rec["timestep"], rec["L"]
    mods = w.timestep_modulation(torch.tensor([t]))
    N = 4096 + L
    key = (N, 1, 0)
    res = {"timestep": t, "L": L, "constants": a.constants, "blocks": {}}
    for i in a.blocks:
        b = rec["blocks"][i]
        sched = runner.schedules(*key)[i]
        t0 = time.time()
        y = runner._block(i, b["x_in"].to(dev), sched, mods, None, (64, 64, L, L), key)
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


# ---------------------------------------------------------------- CFG 두 코어(완료 기준: run_each)

def cmd_cfg(a):
    """CFG 한 스텝: 조건(42블록)과 비조건(41블록)을 die가 다른 두 장치에서 run_each로 동시에 내고, 장치 0에서 차례로 낸
    결과와 바이트 대조. corerun.sh 1-2(NEURON_RT_VISIBLE_CORES=1-2 -> neuron:0 = 논리 코어 1, neuron:1 = 논리 코어 2)."""
    import torch_neuronx  # noqa: F401

    from nkidnn.models.multicore import MultiCoreDiT
    from nkidnn.models.specs.moss_wiring import cfg_velocity, moss_runner

    def make_runner():
        return moss_runner(mc.make_wiring("fp32", constants=a.constants, buckets=a.buckets or None))
    devs = [torch.device("neuron:0"), torch.device("neuron:1")]
    t0 = time.time()
    multi = MultiCoreDiT(make_runner, devs, dtype=torch.float32)
    mc.log(f"two runners in {time.time() - t0:.1f}s")
    image = a.images[0]
    cap = mc.load_capture(image)
    si = cap["steps"].index(a.step)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    c_emb = mc.load_cond("c32", image.split("_")[0])[0][None]
    u_emb = mc.load_cond("c32", "neg_empty")[0][None]
    kv_c, kv_u = multi.prepare_context_each([c_emb, u_emb])
    res = {"image": image, "step": a.step, "devices": [str(d) for d in devs], "runs": []}
    for rep in range(a.repeat):
        t0 = time.time()
        v_par = cfg_velocity(multi, x, t, kv_c, kv_u)
        res["runs"].append(round(time.time() - t0, 3))
    c_par, u_par = multi.run_each([(x, t, kv_c, {}), (x, t, kv_u, {"skip_blocks": (22,)})])
    # 장치 0 하나에서 차례로
    r0 = multi.runners[0]
    with torch.inference_mode():          # MultiCoreDiT의 작업 스레드와 같은 모드
        with torch.neuron.device(0):
            kv_u0 = r0.prepare_context(u_emb.to(devs[0]))
        c_seq = r0.forward_cpu(x, t, kv_c)
        u_seq = r0.forward_cpu(x, t, kv_u0, skip_blocks=(22,))
    v_seq = u_seq.float() + 3.0 * (c_seq.float() - u_seq.float())
    res.update(cond_identical=bool(torch.equal(c_par, c_seq)), uncond_identical=bool(torch.equal(u_par, u_seq)),
               velocity_identical=bool(torch.equal(v_par, v_seq)),
               cond_vs_gpu=_judge(c_par, cap, si, "cond", "C32"), uncond_vs_gpu=_judge(u_par, cap, si, "uncond", "C32"))
    # GPU 쪽 같은 스텝의 CFG 속도(FP32)와 비교
    f = cap["out"]["fp32_c32"]
    b = cap["out"]["bf16_c32"]
    v32 = f["uncond"][si].float() + 3.0 * (f["cond"][si].float() - f["uncond"][si].float())
    v16 = b["uncond"][si].float() + 3.0 * (b["cond"][si].float() - b["uncond"][si].float())
    res.update(velocity_trn2_vs_fp32=mc.rel_l2(v_par, v32), velocity_gpu_bf16_vs_fp32=mc.rel_l2(v16, v32))
    mc.write_json(R / f"cfg{a.tag}.json", res)
    mc.log(res)
    if not (res["cond_identical"] and res["uncond_identical"] and res["velocity_identical"]):
        raise SystemExit(1)


# ---------------------------------------------------------------- 통과 시간(첫 측정, corerun --perf 안에서)

def pass_flops(hw, L, blocks=42, D=D, hidden=HIDDEN, lat=LAT):
    """통과 하나의 행렬곱 FLOP(구조에서 계산, 실제 텍스트 길이 L): 블록마다 토큰당 2(4D² + 3DH) + 어텐션 4D·N², 앞뒤 단계
    2·128·D·HW 둘. 텍스트 경로(프롬프트당 한 번)는 넣지 않는다."""
    N = hw + L
    per_tok = 2 * (4 * D * D + 3 * D * hidden)
    return blocks * (N * per_tok + 4 * D * N * N) + 2 * 2 * lat * D * hw


def cmd_time(a):
    """통과 시간(corerun --perf 안에서): 조건·비조건 통과를 a.repeat번씩. --buckets g면 버킷 경로. 부하 평균을 같이 적는다."""
    from nkidnn.models.multicore import _chip_temps
    runner, dev = chip_runner(a.constants, a.buckets)
    w = runner.wiring
    image = a.images[0]
    cap = mc.load_capture(image)
    si = cap["steps"].index(a.step)
    x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
    ctxs = _contexts(w, image.split("_")[0])
    with open("/proc/loadavg") as f:
        load0 = f.read().split()[:3]
    res = {"image": image, "constants": a.constants, "buckets": a.buckets, "kernel_files": mc.kernel_files_hash(),
           "loadavg_before": load0}
    for kind, skip, n in (("cond", (), 42), ("uncond", (22,), 41)):
        runner.forward_cpu(x, t, ctxs[kind], skip_blocks=skip)          # 데우기(커널 적재)
        temps0 = _chip_temps()
        ts = []
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            runner.forward_cpu(x, t, ctxs[kind], skip_blocks=skip)
            ts.append((time.perf_counter() - t0) * 1000)
        L = ctxs[kind].bucket.valid
        fl = pass_flops(4096, L, blocks=n)
        med = sorted(ts)[len(ts) // 2]
        res[kind] = {"ms": [round(v, 2) for v in ts], "median_ms": round(med, 2), "min_ms": round(min(ts), 2), "L": L,
                     "Lb": ctxs[kind].bucket.length,
                     "tflop_computed": pass_flops(4096, ctxs[kind].bucket.length, blocks=n) / 1e12,   # 채운 토큰 포함
                     "blocks": n, "tflop": fl / 1e12, "util_median": fl / (med / 1e3) / 157.2e12,
                     "util_min": fl / (min(ts) / 1e3) / 157.2e12, "ideal_ms": fl / 157.2e12 * 1e3,
                     "temps_before": temps0, "temps_after": _chip_temps()}
        mc.log(kind, res[kind])
    with open("/proc/loadavg") as f:
        res["loadavg_after"] = f.read().split()[:3]
    mc.write_json(R / f"time{a.tag}.json", res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["bcheck", "warm", "warm-edges", "block-prep", "block", "pass", "wrong", "diag",
                                    "compare", "cfg", "time", "growth", "wrong-bucket", "amplify", "neff",
                                    "wrong-chip"])
    p.add_argument("--constants", default="shared", choices=["shared", "per_block"])
    p.add_argument("--images", nargs="*", default=[mc.CAPTURE_ID])
    p.add_argument("--tags", nargs=2, default=None)
    p.add_argument("--files", nargs="+", default=None, help="compare: pass 출력 파일 쌍(버킷 경로, 정확한 길이 경로)들")
    p.add_argument("--baseline", default=None, help="pass: 기준 기록 json(기본 이 스크립트 옆 moss_pass_baseline.json)")
    p.add_argument("--save-baseline", action="store_true", help="pass: 판정을 통과하면 이번 행을 기준 기록에 쓴다")
    p.add_argument("--allow-no-baseline", action="store_true",
                   help="pass: 기준이 없는 행을 실패로 하지 않는다(처음 기록할 때만)")
    p.add_argument("--force", action="store_true",
                   help="pass --save-baseline: 코드가 바뀐 재기록에서 예전 기준 대비 1.15배를 넘어도 쓴다(기록에 forced)")
    p.add_argument("--allow-partial", action="store_true", help="compare: 한쪽 파일에만 있는 경우를 허용한다")
    p.add_argument("--no-text-check", action="store_true", help="pass: 칩 텍스트 경로 대 FP32 계약 계산 대조를 끈다")
    p.add_argument("--name", default=None, help="compare: 결과 파일 이름(확장자 없이)")
    p.add_argument("--outdir", default="m_t1", help="결과 폴더(~/nkidnn/out/moss/<outdir>)")
    p.add_argument("--buckets", type=int, default=0, help="텍스트 버킷 단위(0이면 정확한 길이)")
    p.add_argument("--size-limit", type=float, default=None,
                   help="warm: 계획기의 컴파일 크기 한도 GB(낮추면 결합 블록 대신 stages + head 묶음)")
    p.add_argument("--mask-tail", type=int, default=0, help="bcheck/warm/warm-edges: 키 마스크 꼬리(0이면 마스크 없음)")
    p.add_argument("--check-pad", action="store_true", help="pass: 채운 토큰 열의 유한성 감시")
    p.add_argument("--dump-blocks", nargs="*", type=int, default=None, help="pass: 이 블록들의 출력(유효 토큰)을 저장")
    p.add_argument("--dump-dir", default=os.path.expanduser("/mnt/scratch/moss"), help="pass: 블록 덤프 폴더(큰 파일)")
    p.add_argument("--repeat", type=int, default=6)
    p.add_argument("--block-timing", action="store_true", help="pass: 블록마다 동기화해 시간을 적는다(컴파일 시간 기록용)")
    p.add_argument("--tokens", nargs="*", type=int, default=[TOKENS_COND, TOKENS_UNCOND])
    p.add_argument("--text", nargs="*", type=int, default=[62, 10])
    p.add_argument("--blocks", nargs="*", type=int, default=None)
    p.add_argument("--steps", nargs="*", type=int, default=[0, 25, 49])
    p.add_argument("--step", type=int, default=25)
    p.add_argument("--variants", nargs="*", default=None,
                   help="wrong: ug_swap rope_unrotated mod_swap / wrong-bucket: mask_off image_f_bucket / wrong-chip: "
                        + " ".join(CHIP_WRONGS))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--eps", nargs="*", type=float, default=[5e-7, 5e-6], help="amplify: x0에 얹는 상대 잡음 크기")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    global R
    R = mc.OUT / a.outdir
    if a.cmd in ("block", "block-prep") and not a.blocks:
        a.blocks = [13, 40]
    if a.variants is None:
        a.variants = {"wrong": ["ug_swap", "rope_unrotated", "mod_swap"], "wrong-bucket": ["mask_off", "image_f_bucket"],
                      "wrong-chip": list(CHIP_WRONGS)}.get(a.cmd, [])
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
