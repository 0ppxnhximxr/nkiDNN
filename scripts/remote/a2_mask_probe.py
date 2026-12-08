"""attention2_fm 키 마스크 탐침(K2-T1 실험, K2-T2 정리): 정확성 판정.

    # WSL 시뮬레이터(head 2)
    wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/k2-attn && OMP_NUM_THREADS=1 \
        NEURON_LOGICAL_NC_CONFIG=2 NKIDNN_SRC=. bash scripts/sim.sh scripts/remote/a2_mask_probe.py \
        --mode sim --case c1 --path fast --mask none,mask --wrong kv,ones,tail"
    # 칩(head 24, 논리 코어 하나). 칩 판정 전부는 a2_mask_device.sh가 이 탐침을 (경우, 경로, 마스크)마다 부른다:
    # 기준값은 칩 잠금 밖에서 --refs-only --cache로 먼저 만들고, none 호출이 정확한 길이·마스크 없는 출력을 캐시에 남긴다.
    NKIDNN_SRC=~/nkidnn/k2-attn/src bash ~/nkidnn/remote/corerun.sh 1 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/k2-attn/remote/a2_mask_probe.py --mode device --case c1 --path fast --mask none,mask \
        --wrong kv,ones,tail --art ~/nkidnn/out/k2-attn/neff/c1
    # 마스크 없는 경로가 main의 attention2.py와 출력 바이트까지 같은지
    ... a2_mask_probe.py --mode sim --case base --base-file <main의 attention2.py 사본>

셀프 어텐션 하나(Tq = Tk = N = 이미지 + 버킷). 앞 이미지 + 유효 텍스트 n' 토큰이 유효하고 나머지(채운 토큰)는 key_mask 0이다.
입력은 08_attention_check.py의 make_inputs와 같은 방식(head별 RMS 정규화 q, k x gain, 2 %의 key를 query 방향으로 돌린 봉우리,
v 정규 분포)이다. adv 경우는 일반 경로를 깨려는 입력이다(아래 make_adv). 커널의 계약대로 채운 토큰의 k·v는 이 탐침이
0으로 둔다(k·v를 만드는 쪽의 몫을 흉내 낸다). 채운 토큰의 q는 그대로 유한한 값이다.

판정(케이스 x 경로 x 마스크마다):
  J1 정확한 길이 기준: 같은 q·k·v에서 채운 토큰을 잘라낸 입력(길이 n')을 NumPy fp64로 계산하고 유효 query 행만 비교.
     커널 상대 L2 <= 1.5 x BF16 모사 오차.
  J2 버킷 대조: 같은 커널을 마스크 없이 길이 n'로 돌린 출력과 유효 행의 상대 L2 <= 0.1 x BF16 모사 오차.
  J3 채운 query 행을 포함한 출력 전체가 유한.
  J4 (ones 경우) 마스크를 켰지만 채운 키가 없으면 마스크 없는 커널과 출력 바이트가 같다.
  J5 틀린 변형(--wrong)은 J1에서 FAIL이어야 한다:
     kv   = 계약 위반: 채운 토큰의 k·v를 0으로 두지 않는다(원래의 유한한 값). 모든 경우에서 걸려야 한다.
     ones = 마스크 무시: 마스크 입력을 전부 1로. tail = mask_tail을 채운 키 수의 절반으로(일부가 꼬리 밖에 남는다).
     채운 k·v가 0이면 마스크를 무시해도 분모에 채운 키마다 exp(-C')(빠른 경로) 또는 exp(-m_q)(일반 경로)만 더해진다.
     유효 키의 점수가 높은(봉우리가 있는) 입력에서는 그 차이가 BF16 오차보다 작아 걸리지 않는다. 그래서 ones·tail은
     주의가 퍼진 입력(gain 0.5: c1u·c4u·t2u)과 적대 입력(adv·adv100)에서 걸려야 하고(detect), 나머지 경우에서는 기록만 한다.
     reuse_noreset = 코드 변이: 다른 샘플의 head가 K/V 버퍼를 다시 쓸 때 분모 열을 다시 쓰는 분기를 지운 attention2.py 사본
     (elif False:). 코어마다 샘플이 둘 이상인 경우(b4u·LNC 2, b2u·LNC 1)에서 걸려야 한다. 그 밖에서는 분기를 지나지 않아
     기록만 한다.
게이트에서 빼면 안 되는 것: adv·adv100(일반 경로의 최대값 제외와 꼬리 오프셋 -m을 잡는 유일한 경우. 보통 입력에서는 둘을
지워도 J1을 통과한다), b4u·b2u_lnc1(분모 열 재설정 분기를 지나는 유일한 경우).
두 단계 칩 실행: --mode compile이 칩 없이 NEFF만 만들고(--art), 칩 잠금 안의 --mode device --prebuilt가 그 NEFF를 nrtpy로
돌린다(그래서 잠금을 쥔 동안 컴파일하지 않는다). compile 단계는 기준값·판정을 하지 않고 캐시도 쓰지 않는다.
BF16 모사(분모): torch CPU BF16 SDPA(flash 커널)의 반올림 자리를 따른다. q·k·v bf16, 점수 S = fp32(q k^T) x scale,
E = exp(S - max) fp32, 합 fp32, O = bf16(fp32(bf16(E) v) / 합). (점수를 bf16으로 반올림하는 math 경로 모사는 실제 torch보다
오차가 약 5배 커서 판정이 느슨해진다.) torch가 있으면(인스턴스) 실제 torch BF16 SDPA의 오차와 두 분모의 비를 같이 적는다.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))

import nki  # noqa: E402

from nkidnn.kernels import attention2 as a2mod  # noqa: E402

BF16 = ml_dtypes.bfloat16

# 경우: img(이미지 토큰), bucket(텍스트 버킷 = mask_tail), valid(샘플별 유효 텍스트), paths. 플랜 K2-T1의 표 + 추가 셋.
CASES = {
    "c1": dict(img=4096, bucket=128, valid=[62], paths=("fast", "general")),
    "c2": dict(img=4096, bucket=128, valid=[10], paths=("fast",)),
    "c3": dict(img=4096, bucket=512, valid=[62], paths=("fast",)),
    "c4": dict(img=4096, bucket=4096, valid=[2049], paths=("fast", "general")),
    "c5": dict(img=8281, bucket=128, valid=[34], paths=("fast",)),
    "t1": dict(img=0, bucket=128, valid=[62], paths=("fast",)),
    "t2": dict(img=0, bucket=512, valid=[300], paths=("fast",)),
    "adv": dict(img=4096, bucket=128, valid=[62], paths=("general",), adv=-70.0),
    "ones": dict(img=4096, bucket=128, valid=[128], paths=("fast", "general")),
    # 플랜 밖 추가: 실제 최대 점수가 -100인 적대 입력(일반 경로의 넘침 한계), 샘플 둘(마스크가 다르고 K/V 버퍼를 샘플끼리 다시 씀)
    "adv100": dict(img=4096, bucket=128, valid=[62], paths=("general",), adv=-100.0),
    "b2": dict(img=1024, bucket=128, valid=[62, 10], paths=("fast", "general")),
    # 작은 디버그 경우(짧은 key 배치: key 타일 5개)
    "d1": dict(img=512, bucket=128, valid=[30], paths=("fast", "general")),
    # K2-T2: 주의가 퍼진 입력(gain 0.5, 점수 표준편차 약 0.25). 채운 k·v가 0일 때 마스크 무시가 드러나는 경우
    "c1u": dict(img=4096, bucket=128, valid=[62], paths=("fast", "general"), gain=0.5, detect=True),
    "c4u": dict(img=4096, bucket=4096, valid=[2049], paths=("fast",), gain=0.5, detect=True),
    "t2u": dict(img=0, bucket=512, valid=[300], paths=("fast",), gain=0.5, detect=True),
    # K2 픽서: 같은 코어 안에서 다른 샘플의 head가 K/V 버퍼를 다시 쓰는 경우. 분모 열을 그 샘플의 마스크로 다시 쓰는 분기
    # (attention2_fm의 "elif h // m_hs != head_order[j - nkv] // m_hs")는 코어마다 샘플이 둘 이상일 때만 지난다:
    # 샘플 넷·LNC 2(b4u), 샘플 둘·LNC 1(b2u). 샘플 둘·LNC 2는 코어 경계가 샘플 경계와 겹쳐 지나지 않는다(b2, b2u의 LNC 2).
    # 샘플마다 유효 길이가 달라 이웃 샘플의 꼬리 마스크가 다르고, 주의가 퍼진 입력(gain 0.5)이라 낡은 분모 열이 드러난다.
    "b4u": dict(img=1024, bucket=128, valid=[62, 10, 100, 34], paths=("fast", "general"), gain=0.5, detect=True,
                reuse=True),
    "b2u": dict(img=1024, bucket=128, valid=[62, 10], paths=("fast", "general"), gain=0.5, detect=True, reuse=True),
    # K2-T6: 긴 시퀀스(MOSS 2048^2 = 16384 이미지 토큰 + 텍스트). 코어마다 구간당 head 하나(K/V 한 벌).
    # l20n은 채운 키가 없어(유효 = 버킷) 마스크 없는 커널을 N 20480에서 fp64와 바로 대조한다.
    "l20": dict(img=16384, bucket=4096, valid=[2049], paths=("fast", "general")),
    "l20n": dict(img=20352, bucket=128, valid=[128], paths=("fast", "general")),
    "l16": dict(img=16384, bucket=128, valid=[62], paths=("fast", "general")),
}
for _c in ("adv", "adv100"):
    CASES[_c]["detect"] = True


def rms_norm(x):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)


def make_inputs(G, dh, N, gain, peak_frac, seed):
    """08_attention_check.make_inputs와 같은 방식(Tq = Tk = N). 반환 bf16 [G, N, dh] 셋."""
    rng = np.random.default_rng(seed)
    q = rms_norm(rng.standard_normal((G, N, dh))) * gain
    k = rms_norm(rng.standard_normal((G, N, dh))) * gain
    n_peak = int(peak_frac * N)
    if n_peak > 0:
        for g in range(G):
            idx_k = rng.choice(N, n_peak, replace=False)
            idx_q = rng.choice(N, n_peak, replace=True)
            mix = rng.uniform(0.3, 1.0, size=(n_peak, 1))
            k[g, idx_k] = rms_norm(mix * q[g, idx_q] / gain + (1 - mix) * rng.standard_normal((n_peak, dh))) * gain
    v = rng.standard_normal((G, N, dh))
    return tuple(x.astype(np.float32).astype(BF16) for x in (q, k, v))


def make_adv(G, dh, N, n_valid, real, pad, seed):
    """일반 경로 적대 입력. query 절반은 -e 방향(모든 유효 키와 반대, 실제 최대 점수 약 real), 절반은 보통.
    유효 키는 e 방향 성분이 크고, 채운 키는 -e 방향이라 '반대' query에게 점수 약 pad(> 0)다. 점수는 scale을 곱한 값.
    n_valid는 head별 유효 토큰 수 목록."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(dh)
    alpha = 40.0
    beta = -real / (alpha * scale)
    gamma = pad / (alpha * scale)
    q = np.empty((G, N, dh))
    k = np.empty((G, N, dh))
    for g in range(G):
        e = rng.standard_normal(dh)
        e /= np.linalg.norm(e)
        nk = rng.standard_normal((N, dh))
        nk -= (nk @ e)[:, None] * e[None, :]
        k[g] = beta * e + nk
        nv = n_valid[g]
        k[g, nv:] = -gamma * e + 0.3 * nk[nv:]
        kind = rng.integers(0, 2, size=N)
        anti = -alpha * e + 0.3 * rng.standard_normal((N, dh))
        norm = 1.5 * rng.standard_normal((N, dh))
        q[g] = np.where((kind == 0)[:, None], anti, norm)
    v = rng.standard_normal((G, N, dh))
    return tuple(x.astype(np.float32).astype(BF16) for x in (q, k, v))


def bf(x):
    return np.asarray(x, dtype=np.float32).astype(BF16).astype(np.float32)


def ref_head(qh, kh, vh, scale, rows=4096):
    """fp64 정확값과 BF16 모사. 입력 bf16 [n, dh]. query가 8192개를 넘으면 query rows개씩 나눠 계산한다(행마다 독립이라
    값은 같다. N 20480의 점수 행렬 fp64는 3.4 GB다)."""
    if qh.shape[0] > 8192:
        parts = [ref_head(qh[a:a + rows], kh, vh, scale) for a in range(0, qh.shape[0], rows)]
        return np.concatenate([r for r, _ in parts]), np.concatenate([e for _, e in parts])
    q64, k64, v64 = (x.astype(np.float64) for x in (qh, kh, vh))
    s = (q64 @ k64.T) * scale
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    ref = p @ v64
    q32, k32, v32 = (x.astype(np.float32) for x in (qh, kh, vh))
    # torch CPU BF16 SDPA(flash 커널)의 반올림 자리: 점수·exp·합은 fp32, P V 행렬곱의 입력 P만 bf16, 출력 bf16
    s = (q32 @ k32.T) * np.float32(scale)
    e = np.exp(s - s.max(-1, keepdims=True))
    den = e.sum(-1, keepdims=True, dtype=np.float32)
    emu = bf((bf(e) @ v32) / den)
    return ref, emu


def torch_bf16_head(qh, kh, vh):
    try:
        import torch
    except ImportError:
        return None
    with torch.inference_mode():
        t = [torch.from_numpy(x.astype(np.float32)).bfloat16()[None] for x in (qh, kh, vh)]
        return torch.nn.functional.scaled_dot_product_attention(*t)[0].float().numpy()


def to_kernel(q, k, v):
    G, N, dh = q.shape
    q_T = np.ascontiguousarray(q.transpose(0, 2, 1).reshape(G * dh, N))
    k_T = np.ascontiguousarray(k.transpose(0, 2, 1).reshape(G * dh, N))
    v_in = np.ascontiguousarray(v.transpose(1, 0, 2).reshape(N, G * dh))
    return q_T, k_T, v_in


def from_kernel(o, G, dh, N):
    return np.asarray(o).astype(np.float32).reshape(G, dh, N).transpose(0, 2, 1)


class Runner:
    """mode sim: nki.simulate. device: nki.execute(prebuilt면 <art>/<이름>/kernel.neff를 nrtpy로). compile: NEFF만 만든다."""

    def __init__(self, mode, art, prebuilt=False):
        self.mode = mode
        self.art = art
        self.prebuilt = prebuilt
        self.last_via = None

    def __call__(self, kernel, name, q, k, v, **kw):
        q_T, k_T, v_in = to_kernel(q, k, v)
        t0 = time.time()
        d = os.path.join(os.path.expanduser(self.art), name) if self.art else None
        self.last_via = {"sim": "sim", "compile": "compile"}.get(self.mode, "nki")
        if self.mode == "sim":
            res = nki.simulate(kernel)(q_T, k_T, v_in, **kw)
        elif self.mode == "compile":
            from a2_ir_same import compile_only
            assert d, "--mode compile needs --art"
            os.makedirs(d, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = d
            compile_only(kernel, q_T=q_T, k_T=k_T, v=v_in, **kw)
            return np.zeros((q_T.shape[0], q_T.shape[1]), dtype=BF16), round(time.time() - t0, 1)
        elif self.prebuilt and d and os.path.exists(os.path.join(d, "kernel.neff")):
            arrs = {"q_T": q_T, "k_T": k_T, "v": v_in}
            if kw.get("key_mask") is not None:
                arrs["key_mask"] = kw["key_mask"]
            res = run_neff(os.path.join(d, "kernel.neff"), arrs).reshape(q_T.shape)
            self.last_via = "prebuilt_neff"
        else:
            if d:
                os.makedirs(d, exist_ok=True)
                os.environ["NKI_ARTIFACTS_DIR"] = d
            res = nki.execute(kernel, q_T, k_T, v_in, **kw)
        dt = round(time.time() - t0, 1)
        if isinstance(res, tuple):
            res = res[0]
        raw = np.asarray(res)
        return raw, dt


def run_neff(neff, arrays):
    """컴파일된 NEFF를 nrtpy로 다시 실행한다(같은 NEFF, 다른 실행 중 입력). arrays: 커널 인자 이름 -> NumPy 배열.
    출력이 하나라고 보고 원시 배열(bf16)을 돌려준다."""
    from nrtpy import NrtpyModel, NrtpyTensor
    model = NrtpyModel.load_from_neff(neff)
    info = model.input_tensors_info
    inputs = {}
    for n in info:
        a = np.ascontiguousarray(arrays[n])
        assert a.size == int(np.prod(info[n].shape)), (n, a.shape, info[n].shape)
        inputs[n] = NrtpyTensor.from_numpy(a.reshape(tuple(info[n].shape)), name=n)
    outs = model(inputs=inputs)
    assert len(outs) == 1, list(outs)
    o = np.asarray(next(iter(outs.values())).numpy())
    if o.dtype != BF16:
        o = o.view(np.uint8).view(BF16)
    return o


# 코드 변이: (원래 줄, 바꾼 줄). attention2.py 사본에 한 번만 나와야 한다.
MUTANTS = {
    "reuse_noreset": ("                elif h // m_hs != head_order[j - nkv] // m_hs:\n",
                      "                elif False:  # 변이 reuse_noreset\n"),
}


def mutant_kernel(name, work_dir):
    """attention2.py 사본에 변이를 넣어 따로 불러온다(NKI는 커널 소스 파일을 읽으므로 파일로 쓴다)."""
    import tempfile
    src = open(a2mod.__file__, encoding="utf-8").read()
    old, new = MUTANTS[name]
    assert src.count(old) == 1, f"mutant {name}: target line not found exactly once"
    d = os.path.expanduser(work_dir) if work_dir else tempfile.gettempdir()
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"a2_mutant_{name}.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src.replace(old, new))
    spec = importlib.util.spec_from_file_location(f"a2_mutant_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.attention2_fm


def rel_l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30))


def run_case(args, case):
    cfg = CASES[case]
    H, dh = args.heads, 128
    B = len(cfg["valid"])
    G = B * H
    img, bucket = cfg["img"], cfg["bucket"]
    N = img + bucket
    n_valid = [img + v for v in cfg["valid"]]          # 샘플별 유효 토큰 수
    nv_head = [n_valid[g // H] for g in range(G)]
    scale = 1.0 / math.sqrt(dh)
    if "adv" in cfg:
        q, k_raw, v_raw = make_adv(G, dh, N, nv_head, cfg["adv"], 20.0, args.seed)
    else:
        q, k_raw, v_raw = make_inputs(G, dh, N, cfg.get("gain", 1.5), 0.02, args.seed)
    # 계약: 채운 토큰의 k·v는 만드는 쪽이 0으로 둔다(여기서 흉내 낸다). k_raw·v_raw는 계약 위반 변형(kv)에 쓴다.
    k, v = k_raw.copy(), v_raw.copy()
    for g in range(G):
        k[g, nv_head[g]:] = 0
        v[g, nv_head[g]:] = 0
    mask = np.zeros((B, N), dtype=np.float32)
    for b in range(B):
        mask[b, :n_valid[b]] = 1.0
    qn = np.linalg.norm(q.astype(np.float32), axis=-1)
    kn = np.linalg.norm(k_raw.astype(np.float32), axis=-1)
    cs = float(qn.max() * kn.max() * scale)

    # 기준(fp64, BF16 모사, 참고용 torch BF16): 샘플별 정확한 길이. --cache가 있으면 저장·재사용한다(칩 잠금 밖에서
    # --refs-only로 먼저 만들어 두면 칩을 쥔 호출이 짧아진다).
    tag = f"{case}_s{args.seed}_h{H}"
    cpath = os.path.join(os.path.expanduser(args.cache), f"{tag}_refs.npz") if args.cache else None
    t0 = time.time()
    if args.mode == "compile":
        cpath = None
        ref_cat = np.zeros(1, dtype=np.float32)
        emu_err, tb_err, row_max = 1.0, None, [(0.0, 0.0)]
    elif cpath and os.path.exists(cpath):
        z = np.load(cpath)
        ref_cat = z["ref_cat"]
        emu_err = float(z["emu_err"])
        tb_err = None if np.isnan(z["tb_err"]) else float(z["tb_err"])
        row_max = [tuple(x) for x in z["row_max"]]
    if args.mode != "compile" and not (cpath and os.path.exists(cpath)):
        refs, emus, tbs = [], [], []
        row_max = []
        for g in range(G):
            n = nv_head[g]
            r, e = ref_head(q[g, :n], k[g, :n], v[g, :n], scale)
            refs.append(r)
            emus.append(e)
            if not args.no_torch:
                tbs.append(torch_bf16_head(q[g, :n], k[g, :n], v[g, :n]))
            s = q[g, :n].astype(np.float64) @ k[g, :n].astype(np.float64).T * scale
            row_max.append((float(s.max(-1).min()), float(s.max(-1).max())))
        ref_cat = np.concatenate([r.ravel() for r in refs])
        emu_err = rel_l2(np.concatenate([e.ravel() for e in emus]), ref_cat)
        tb_err = None
        if tbs and all(t is not None for t in tbs):
            tb_err = rel_l2(np.concatenate([t.ravel() for t in tbs]), ref_cat)
        if cpath:
            os.makedirs(os.path.dirname(cpath), exist_ok=True)
            np.savez(cpath, ref_cat=ref_cat, emu_err=emu_err, tb_err=np.nan if tb_err is None else tb_err,
                     row_max=np.array(row_max))
    ref_s = round(time.time() - t0, 1)
    if args.refs_only:
        info = dict(case=case, refs_only=True, emu_bf16_rel_l2=emu_err, torch_bf16_rel_l2=tb_err, ref_s=ref_s,
                    cache=cpath)
        print(json.dumps(info), flush=True)
        return []

    run = Runner(args.mode, args.art, args.prebuilt)
    kern = a2mod.attention2_fm
    results = []
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") or 1)
    reuse_hit = bool(cfg.get("reuse")) and B // lnc >= 2      # 코어마다 샘플이 둘 이상: 분모 열 재설정 분기를 지난다
    paths = cfg["paths"] if args.path == "all" else tuple(p for p in cfg["paths"] if p == args.path)
    for path in paths:
        sm = cs if path == "fast" else None
        base_kw = dict(heads=G, score_max=sm, **args.kw)
        info = dict(case=case, path=path, mode=args.mode, heads_per_sample=H, B=B, N=N, n_valid=n_valid,
                    mask_tail=bucket, score_max=None if sm is None else round(sm, 3),
                    valid_row_max_range=[round(min(a for a, _ in row_max), 2), round(max(b for _, b in row_max), 2)],
                    emu_bf16_rel_l2=emu_err, torch_bf16_rel_l2=tb_err,
                    emu_over_torch=None if tb_err is None else round(emu_err / tb_err, 4), ref_s=ref_s,
                    lnc=os.environ.get("NEURON_LOGICAL_NC_CONFIG"), seed=args.seed, kw=args.kw)

        # 정확한 길이, 마스크 없음(J2). 샘플마다 길이가 다르면 샘플별로.
        kwtag = "".join(f"_{k_}{v_}" for k_, v_ in sorted(args.kw.items()))
        epath = (os.path.join(os.path.expanduser(args.cache), f"{tag}_{path}{kwtag}_{args.mode}_exact.npy")
                 if args.cache and args.mode != "compile" else None)
        if epath and os.path.exists(epath):
            ex_cat = np.load(epath)
            info["exact_from_cache"] = epath
        else:
            exact = {}
            for nl_ in sorted(set(n_valid)):
                hs = [g for g in range(G) if nv_head[g] == nl_]
                raw, dt = run(kern, f"exact_{path}_{nl_}", q[hs, :nl_], k[hs, :nl_], v[hs, :nl_],
                              heads=len(hs), score_max=sm, **args.kw)
                o = from_kernel(raw, len(hs), dh, nl_)
                for j, g in enumerate(hs):
                    exact[g] = o[j]
                info.setdefault("run_s", {})[f"exact_{nl_}"] = dt
            ex_cat = np.concatenate([exact[g].ravel() for g in range(G)])
            if epath:
                np.save(epath, ex_cat)
        info["exact_kernel_rel_l2"] = rel_l2(ex_cat, ref_cat)

        def judge(o_full, tag):
            valid = np.concatenate([o_full[g, :nv_head[g]].ravel() for g in range(G)])
            e1 = rel_l2(valid, ref_cat)
            e2 = rel_l2(valid, ex_cat)
            fin = bool(np.isfinite(o_full).all())
            return dict(rel_l2=e1, ratio_emu=round(e1 / emu_err, 4),
                        ratio_torch=None if tb_err is None else round(e1 / tb_err, 4),
                        j1=bool(fin and e1 <= 1.5 * emu_err),
                        bucket_rel_l2=e2, bucket_ratio_emu=round(e2 / emu_err, 5),
                        j2=bool(fin and e2 <= 0.1 * emu_err), j3=fin,
                        n_nonfinite=int((~np.isfinite(o_full)).sum()))

        raws = {}
        for mm in args.mask:
            kw = dict(base_kw)
            if mm != "none":
                kw.update(key_mask=mask, mask_tail=bucket)
            raw, dt = run(kern, f"{mm}_{path}", q, k, v, **kw)
            raws[mm] = raw
            if mm == "none" and args.cache and args.mode != "compile":
                np.save(os.path.join(os.path.expanduser(args.cache), f"{tag}_{path}{kwtag}_{args.mode}_none_raw.npy"),
                        np.asarray(raw).view(np.uint16))
            r = judge(from_kernel(raw, G, dh, N), mm)
            r["run_s"] = dt
            r["sha"] = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()[:16]
            info[mm] = r
        none_raw = np.asarray(raws["none"]).view(np.uint16) if "none" in raws else None
        npath = (os.path.join(os.path.expanduser(args.cache), f"{tag}_{path}{kwtag}_{args.mode}_none_raw.npy")
                 if args.cache else None)
        if none_raw is None and npath and os.path.exists(npath):
            none_raw = np.load(npath)
        if none_raw is not None and "mask" in raws:
            info["mask"]["bytes_equal_none"] = bool(np.array_equal(np.asarray(raws["mask"]).view(np.uint16), none_raw))
        n_pad = min(N - n for n in n_valid)
        detect = bool(cfg.get("detect", False))
        info["detect_ignore"] = detect
        q_T, k_T, v_in = to_kernel(q, k, v)
        _, k_Traw, v_inraw = to_kernel(q, k_raw, v_raw)
        neff = os.path.join(os.path.expanduser(args.art), f"mask_{path}", "kernel.neff") if args.art else None
        reuse = args.mode == "device" and "mask" in raws and neff and os.path.exists(neff)
        info["reuse_branch_hit"] = reuse_hit
        if reuse:
            # 같은 NEFF를 nrtpy로 다시 돌린다. 먼저 올바른 입력으로 nki.execute 출력과 바이트가 같은지 본다(이 경로가 같은 계산).
            same = run_neff(neff, {"q_T": q_T, "k_T": k_T, "v": v_in, "key_mask": mask})
            info["mask"]["neff_rerun_bytes_equal"] = bool(np.array_equal(
                same.reshape(-1).view(np.uint16), np.asarray(raws["mask"]).reshape(-1).view(np.uint16)))
        for w in (args.wrong if n_pad > 0 else []):     # 채운 키가 없으면(ones 경우) 틀린 변형이 틀리지 않는다
            if "mask" not in args.mask:
                continue
            if w == "tail" and n_pad < 2:
                continue
            if args.mode == "compile" and w in ("ones", "kv"):   # 실행 중 입력만 다르다: 마스크 NEFF를 다시 쓴다
                continue
            kern_w = kern
            kw = dict(base_kw, key_mask=mask, mask_tail=bucket)
            arrs = {"q_T": q_T, "k_T": k_T, "v": v_in, "key_mask": mask}
            qkv = (q, k, v)
            if w == "ones":
                kw["key_mask"] = np.ones_like(mask)
                arrs["key_mask"] = kw["key_mask"]
            elif w == "kv":
                qkv = (q, k_raw, v_raw)
                arrs.update(k_T=k_Traw, v=v_inraw)
            elif w == "tail":
                kw["mask_tail"] = n_pad // 2
            elif w in MUTANTS:
                kern_w = mutant_kernel(w, args.cache)
            else:
                raise ValueError(w)
            if reuse and w in ("ones", "kv"):           # 실행 중 입력만 다르다: 같은 NEFF(다시 컴파일하지 않는다)
                t0 = time.time()
                raw = run_neff(neff, arrs).reshape(G * dh, N)
                dt, via = round(time.time() - t0, 1), "nrtpy_same_neff"
            else:
                raw, dt = run(kern_w, f"wrong_{w}_{path}", *qkv, **kw)
                via = run.last_via
            r = judge(from_kernel(raw, G, dh, N), f"wrong_{w}")
            req = reuse_hit if w in MUTANTS else (w == "kv" or detect)
            r.update(run_s=dt, via=via, caught=not r["j1"], required=req)
            info[f"wrong_{w}"] = r

        if args.mode == "compile":
            info["pass"] = True
            info["compiled"] = True
            results.append({k_: info[k_] for k_ in ("case", "path", "mode", "N", "pass", "compiled")})
            print(json.dumps(results[-1]), flush=True)
            continue
        ok = True
        if "mask" in raws:
            r = info["mask"]
            ok = r["j1"] and r["j2"] and r["j3"]
            if case == "ones":
                ok = ok and r.get("bytes_equal_none", False)
            if "neff_rerun_bytes_equal" in r:
                ok = ok and r["neff_rerun_bytes_equal"]
        for key, r in info.items():
            if key.startswith("wrong_") and r["required"]:
                ok = ok and r["caught"]
        info["pass"] = bool(ok)
        results.append(info)
        print(json.dumps(info), flush=True)
    return results


BASE_CFGS = {
    # 이름: (Tq, Tk, 빠른 경로인가, 추가 인자)
    "self": (4096, 4096, True, {}),
    "cross": (4096, 512, True, {}),
    "gen": (4096, 4096, False, {}),
    "odd": (4173, 4173, True, {}),
    "short_gen": (300, 200, False, {}),
    "check": (1000, 1000, True, {"check": True}),
    "seg": (2048, 2048, True, {"seg_tiles": 40}),
    "moss": (4224, 4224, True, {}),
}


def run_base(args):
    spec = importlib.util.spec_from_file_location("a2base", os.path.expanduser(args.base_file))
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    run = Runner(args.mode, args.art)
    out = []
    ok_all = True
    for name in args.base_cfg:
        Tq, Tk, fast, extra = BASE_CFGS[name]
        G, dh = args.heads, 128
        rng_q = make_inputs(G, dh, max(Tq, Tk), 1.5, 0.02, args.seed)
        q, k, v = rng_q[0][:, :Tq], rng_q[1][:, :Tk], rng_q[2][:, :Tk]
        scale = 1.0 / math.sqrt(dh)
        cs = float(np.linalg.norm(q.astype(np.float32), axis=-1).max()
                   * np.linalg.norm(k.astype(np.float32), axis=-1).max() * scale)
        kw = dict(heads=G, score_max=cs if fast else None, **extra)

        def call(kernel, tag):
            q_T = np.ascontiguousarray(q.transpose(0, 2, 1).reshape(G * dh, Tq))
            k_T = np.ascontiguousarray(k.transpose(0, 2, 1).reshape(G * dh, Tk))
            v_in = np.ascontiguousarray(v.transpose(1, 0, 2).reshape(Tk, G * dh))
            t0 = time.time()
            if args.mode == "sim":
                res = nki.simulate(kernel)(q_T, k_T, v_in, **kw)
            else:
                if args.art:
                    d = os.path.join(os.path.expanduser(args.art), f"base_{name}_{tag}")
                    os.makedirs(d, exist_ok=True)
                    os.environ["NKI_ARTIFACTS_DIR"] = d
                res = nki.execute(kernel, q_T, k_T, v_in, **kw)
            res = res if isinstance(res, tuple) else (res,)
            return [np.asarray(x) for x in res], round(time.time() - t0, 1)

        rb, tb = call(base.attention2_fm, "main")
        rn, tn = call(a2mod.attention2_fm, "new")
        eq = all(np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))
                 for a, b in zip(rb, rn))
        fin = all(bool(np.isfinite(np.asarray(x, dtype=np.float32)).all()) for x in rn)
        sha = hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in rn)).hexdigest()[:16]
        info = dict(case="base", cfg=name, mode=args.mode, heads=G, tq=Tq, tk=Tk, fast=fast, extra=extra,
                    n_outputs=len(rn), bytes_equal=bool(eq), finite=fin, run_s=[tb, tn], sha=sha,
                    lnc=os.environ.get("NEURON_LOGICAL_NC_CONFIG"))
        if not eq and args.base_diff:
            # 비트가 바뀐 구성: 두 출력의 차이와, 둘 다 fp64 정확값 대비 상대 L2(BF16 모사 오차에 대한 비)를 적는다
            ob, on = (from_kernel(x[0], G, dh, Tq) for x in (rb, rn))
            info["old_new_rel_l2"] = float(np.linalg.norm(on - ob) / np.linalg.norm(ob))
            e_old = e_new = e_emu = 0.0
            nrm = 0.0
            for g in range(G):
                ref, emu = ref_head(q[g], k[g], v[g], scale)
                nrm += float((ref ** 2).sum())
                e_old += float(((ob[g] - ref) ** 2).sum())
                e_new += float(((on[g] - ref) ** 2).sum())
                e_emu += float(((emu - ref) ** 2).sum())
            info["old_ratio_emu"] = round(math.sqrt(e_old / e_emu), 4)
            info["new_ratio_emu"] = round(math.sqrt(e_new / e_emu), 4)
            info["emu_rel_l2"] = math.sqrt(e_emu / nrm)
        info["pass"] = bool(eq and fin)
        ok_all = ok_all and info["pass"]
        print(json.dumps(info), flush=True)
        out.append(info)
    return out, ok_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device", "compile"], required=True,
                   help="compile: 칩 없이 NEFF만(--art). device --prebuilt가 그 NEFF를 돌린다")
    p.add_argument("--prebuilt", action="store_true", help="device: <art>/<이름>/kernel.neff가 있으면 nrtpy로 돌린다")
    p.add_argument("--case", required=True, help="경우 이름(쉼표로 여럿) 또는 base")
    p.add_argument("--path", choices=["fast", "general", "all"], default="all")
    p.add_argument("--mask", default="none,mask", help="none(마스크 없는 커널), mask(마스크 커널) 중 쉼표 목록")
    p.add_argument("--wrong", default="", help="kv,ones,tail,reuse_noreset 중 쉼표 목록(틀린 변형)")
    p.add_argument("--heads", type=int, default=None, help="샘플당 head 수(기본: sim 2, device 24)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--art", default=None, help="device: 실행마다 NEFF를 남길 폴더")
    p.add_argument("--out", default=None, help="결과 JSONL을 덧붙일 파일")
    p.add_argument("--no-torch", action="store_true")
    p.add_argument("--cache", default=None, help="기준값·정확한 길이 출력·마스크 없는 출력을 저장·재사용할 폴더")
    p.add_argument("--refs-only", action="store_true", help="기준값만 만들어 --cache에 저장하고 끝낸다(칩 안 씀)")
    p.add_argument("--base-file", default=None, help="--case base: 비교할 main의 attention2.py 경로")
    p.add_argument("--base-cfg", default="self,cross,gen,odd,short_gen,check,seg")
    p.add_argument("--base-diff", action="store_true",
                   help="--case base: 비트가 바뀐 구성의 두 출력 차이와 fp64 대비 오차(BF16 모사에 대한 비)를 적는다")
    p.add_argument("--kw", action="append", default=[], help="커널 추가 인자 key=value(모든 실행에 같이 넘긴다)")
    args = p.parse_args()
    kw = {}
    for item in args.kw:
        key, val = item.split("=", 1)
        vv = {"true": True, "false": False, "none": None}.get(val.lower(), "x")
        if vv == "x":
            try:
                vv = float(val) if "." in val else int(val)
            except ValueError:
                vv = val
        kw[key] = vv
    args.kw = kw
    args.mask = [m for m in args.mask.split(",") if m]
    args.wrong = [w for w in args.wrong.split(",") if w]
    args.base_cfg = [c for c in args.base_cfg.split(",") if c]
    if args.heads is None:
        args.heads = 2 if args.mode == "sim" else 24
    if args.mode == "compile":
        args.no_torch = True
    ok = True
    res = []
    if args.case == "base":
        res, ok = run_base(args)
    else:
        for case in args.case.split(","):
            r = run_case(args, case)
            res += r
            ok = ok and all(x["pass"] for x in r)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args.out))), exist_ok=True)
        with open(os.path.expanduser(args.out), "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"summary": True, "n": len(res), "n_pass": sum(1 for r in res if r["pass"]), "pass": ok}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
