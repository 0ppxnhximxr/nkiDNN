"""MOSS-Image 결합 어텐션의 실측 점수 범위(K2-T4). attention2_fm 빠른 경로의 블록별 상수 C를 정할 근거를 만든다.

    # 측정(GPU 인스턴스 ~/venvs/moss, CPU FP32. GPU를 쓰지 않게 CUDA_VISIBLE_DEVICES를 비운다)
    CUDA_VISIBLE_DEVICES= NKIDNN_SRC=~/nkidnn/k2-score/src ~/venvs/moss/bin/python moss_score_range.py measure \
        --images p012_1024x1024_s1000,p4096_1024x1024_s1011 --steps 0,10,25,40,49 --threads 14 \
        --out ~/nkidnn/out/k2-score/r1024.jsonl
    # 이미 점수를 잰 통과에서 |v| 최대만: --no-scores. GPU에서 돌릴 때는 --device cuda(블록을 하나씩 올린다)
    # 요약(어디서나, torch 없이)
    python moss_score_range.py summarize ~/nkidnn/out/k2-score/r*.jsonl ~/nkidnn/out/k2-score/v*.jsonl [--json <파일>]

측정: R 트랙의 FP32 궤적(img/<이미지>/traj_fp32_c32.pt, 스텝마다 DiT 입력 latent와 timestep)과 C32 조건
(cond/c32/<프롬프트>.pt, 비조건은 cond/c32/neg_empty.pt)으로 우리 기준 구현(nkidnn/models/moss_image.py,
import만 한다)을 FP32로 한 번 통과시키며, 블록마다 attn.q_tap·attn.k_tap 훅으로 정규화·RoPE 뒤 q, k
[1, N, heads, Dh]를 받아 점수 s = q·k / sqrt(Dh)(SDPA와 같은 배율)를 query 묶음별로 계산한다. 비조건은 블록 22를
건너뛴다(공식 샘플링과 같다). 텍스트 블록 둘(t0, t1)도 같은 방식으로 잰다(타임스텝과 무관).
- query별 최대 점수 m_q = max_k s_qk, query별 log 합 lse_q = log sum_k exp(s_qk)(모든 키가 유효: 기준 구현은 텍스트를
  실제 길이로 돈다). 빠른 경로의 커널은 exp(s - C')를 쓰므로 log 분모는 lse_q - C'다(check=True의 den과 같은 값).
- 통과(블록, 이미지, 스텝, 조건)마다 한 줄: 관측 최대 m_max = max_q m_q, query 최대의 최소 m_min = min_q m_q, lse 최소
  lse_min = min_q lse_q(이미지·텍스트 query로도 나눔), head별 최대와 lse 최소, 정적 상한, v 선형층 출력의 |v| 최대.
- 정적 상한은 nkidnn.kernels.attention.qk_norm_score_bound(rope_split_half=True)와 같은 식이다(그 모듈은 nki를 import하므로
  여기에 옮겨 둔다).
- 검증: 통과 출력이 R의 capture.pt(같은 입력의 GPU FP32 출력)와 맞는지 상대 L2를 기록한다(캡처 스텝만). --selfcheck는
  블록 0·41·t0의 묶음 계산을 head 하나, query 64개에서 float64 직접 계산과 대조한다.

요약:
- 블록별 표: 관측 최대, query 최대의 최소, 정적 상한, lse 최소, 버킷 128 채움을 분모에 넣었을 때의 lse 최소(키 마스크는
  채운 키를 분모에서 빼므로(분모 열 = m = 0) 유효 키만 본 값이 실제 조건이다), |v| 최대.
- 플랜 규칙: C' = ceil(관측 최대 / 간격)·간격(8·ln2, 16·ln2, 32·ln2), 조건 log 분모 >= -50. 빠른 경로 블록 수, 상수 가짓수.
- 창을 양쪽으로 쓰는 상수 하나(window_fit): 블록 묶음을 C'(ln2 배수) 하나로 덮을 때 아래쪽 여유 = min lse - C' + 60(문서의
  한계 -60까지)과 위쪽 여유 = U_max - (m_max - C')의 작은 쪽을 가장 크게 하는 C'. U_max는 넘침 한계: P = e^(s - C') <= e^U를
  bf16로 싣고(ln bf16 최대 88.72), 분모 sum_k P <= N·e^U와 분자 sum_k P·v <= N·e^U·|v|max를 fp32로 쌓으므로(ln fp32 최대
  88.72) U_max = 88.72 - ln N - ln max(1, |v|max)(N = --n-max, 기본 20480). 묶음: 일반 경로(--general, 기본 40·41)를 뺀
  결합 블록 전부, 36·38까지 뺀 것, --split-at(기본 36)에서 둘로 나눈 것, 텍스트 블록. 해상도별로도 낸다.
- 비조건(블록 22 건너뜀)에서 범위가 1 넘게 넓어지는 블록(위로 m_max, 아래로 lse_min).

결과(2026-12-08, FP32 활성값, GPU 인스턴스 CPU): 1024² 이미지 8장(L 12~4096) x 스텝 0·10·25·40·49 x 조건·비조건,
1456²(p034)·2048²(p062) 한 장씩 x 스텝 0·25·49. 점수 통과 92번, |v|만 잰 통과 86번. capture 대비 상대 L2 <= 4.1e-6.
- 정적 상한이 창 59를 넘는 블록은 12개(25, 27, 30~34, 36~38, 40, 41)이고, 관측 최대가 정적 상한을 넘은 블록은 없다.
- 40·41은 관측 최대와 lse 최소의 폭이 451, 616이라(head 하나 안에서도 421, 494) 상수 하나로 덮지 못한다: 일반 경로.
- 플랜 규칙(C' = 관측 최대를 8·ln2로 올림, log 분모 >= -50): 38/42블록, 상수 8가지, 최소 log 분모 -49.05.
- 상수 하나로 창을 양쪽으로(40·41 뺀 40블록, U_max = 88.72 - ln 20480 - ln |v|max = 73.4~76.4): C' = 42·ln2 =
  29.11에서 아래 여유 29.5(log 분모 최소 -30.5), 위 여유 28.9(관측 최대가 C'를 최대 44.8 넘음). 둘 다 블록 38이 정한다.
  해상도별로도 같은 C'(2048²는 43·ln2)에서 31 안팎이다. 36·38을 빼면(38블록) C' = 29·ln2에서 40.2 / 39.9.
  둘로 나누면 0~35는 C' 29·ln2에서 40.2 / 39.9, 36~39는 42·ln2에서 29.5 / 28.9.
- 비조건이 범위를 아래로 1 넘게 넓히는 블록이 10개(8, 14, 15, 16, 19, 21, 27, 28, 29, 31. 1.2~3.0)다. 22보다 앞 블록도
  있으므로 블록 22 건너뛰기가 아니라 빈 부정 프롬프트(L 10) 때문이다. 묶음의 여유를 정하는 블록(38, 17, 31)은 바뀌지 않는다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

LN2 = math.log(2.0)
WINDOW = 59.0          # attention.choose_score_max의 창(정적 상한이 이를 넘으면 일반 경로)
LOGDEN_MIN = -50.0     # 플랜 K2-T4: 모든 관측에서 log 분모 >= -50(한계 -60에 여유 10)
STEPS = {"8ln2": 8 * LN2, "16ln2": 16 * LN2, "32ln2": 32 * LN2}


def static_bound(w_q, w_k, head_dim, softmax_scale=None):
    """attention.qk_norm_score_bound(w_q, w_k, head_dim, rope_split_half=True)와 같은 식."""
    wq = [abs(float(x)) for x in w_q]
    wk = [abs(float(x)) for x in w_k]
    dh = head_dim
    scale = 1.0 / math.sqrt(dh) if softmax_scale is None else float(softmax_scale)
    half = dh // 2
    mq = [max(wq[i], wq[i + half]) for i in range(half)]
    mk = [max(wk[i], wk[i + half]) for i in range(half)]
    m = max(a * b for a, b in zip(mq, mk))
    return scale * dh * m * (1 + 2.0 ** -8) ** 2


# --------------------------------------------------------------------------- 측정


def score_stats(q, k, hw, chunk, scale):
    """q, k [1, N, H, D] -> query별 최대 m [H, N], log 합 lse [H, N](float32, q의 장치에서 묶음별로)."""
    import torch
    qh = q[0].transpose(0, 1).float()                 # [H, N, D]
    kt = k[0].permute(1, 2, 0).float()                # [H, D, N]
    H, N, _ = qh.shape
    m = torch.empty(H, N, dtype=torch.float32, device=q.device)
    lse = torch.empty(H, N, dtype=torch.float32, device=q.device)
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        s = torch.matmul(qh[:, r0:r1], kt) * scale   # [H, c, N]
        m[:, r0:r1] = s.amax(-1)
        lse[:, r0:r1] = torch.logsumexp(s, -1)
        del s
    return m, lse


def summarize_tensors(m, lse, hw):
    """[H, N] 둘 -> 통과 한 줄의 값. hw = 이미지 토큰 수(앞쪽), 나머지는 텍스트 query."""
    out = {"m_max": float(m.max()), "m_min": float(m.min()), "lse_min": float(lse.min()),
           "head_m_max": [round(float(x), 4) for x in m.amax(1)],
           "head_lse_min": [round(float(x), 4) for x in lse.amin(1)]}
    for tag, sl in (("img", slice(0, hw)), ("txt", slice(hw, m.shape[1]))):
        if sl.stop - sl.start > 0 and m[:, sl].numel():
            out[f"m_max_{tag}"] = float(m[:, sl].max())
            out[f"m_min_{tag}"] = float(m[:, sl].min())
            out[f"lse_min_{tag}"] = float(lse[:, sl].min())
    return out


class Recorder:
    """블록마다 q_tap에서 q를 잡아 두고 k_tap에서 점수 통계를 낸다(그 블록의 q, k만 메모리에 둔다)."""

    def __init__(self, model, chunk, selfcheck=False, scores=True):
        self.chunk = chunk
        self.selfcheck = selfcheck
        self.scores = scores
        self._v = {}
        self.scale = 1.0 / math.sqrt(model.cfg.head_dim)
        self.rows = []
        self.ctx = {}
        self.hw = 0
        self._q = {}
        self.handles = []
        self.bounds = {}
        dh = model.cfg.head_dim
        for i, blk in enumerate(model.blocks):
            self._hook(blk.attn, str(i))
            self._hook_v(blk.attn.v, str(i), None)
            self.bounds[str(i)] = static_bound(blk.attn.q_norm.weight.detach().cpu().tolist(),
                                               blk.attn.k_norm.weight.detach().cpu().tolist(), dh)
        for j, blk in enumerate(model.text.blocks):
            self._hook(blk.attn, f"t{j}")
            self._hook_v(blk.attn.qkv, f"t{j}", 2)   # 합친 qkv의 셋째 몫이 v
            self.bounds[f"t{j}"] = static_bound(blk.attn.q_norm.weight.detach().cpu().tolist(),
                                                blk.attn.k_norm.weight.detach().cpu().tolist(), dh)

    def _hook_v(self, linear, name, third):
        """v 선형층의 출력 |v| 최대(분자 넘침 한계의 근거). v는 q·k 관측 지점보다 먼저 계산된다."""
        def on_v(mod, inp, out):
            v = out if third is None else out.chunk(3, -1)[third]
            self._v[name] = float(v.detach().abs().max())

        self.handles.append(linear.register_forward_hook(on_v))

    def _hook(self, attn, name):
        def on_q(mod, inp, out):
            self._q[name] = out.detach()

        def on_k(mod, inp, out):
            q = self._q.pop(name)
            k = out.detach()
            assert q.shape == k.shape and q.dim() == 4 and q.shape[0] == 1, (name, q.shape)
            text_block = name.startswith("t")
            hw = 0 if text_block else self.hw
            t0 = time.time()
            row = dict(self.ctx, block=name, N=int(q.shape[1]), hw=hw, bound=round(self.bounds[name], 4),
                       v_absmax=self._v.pop(name, None))
            if not self.scores:
                row["v_only"] = True
                self.rows.append(row)
                return
            m, lse = score_stats(q, k, hw, self.chunk, self.scale)
            row.update(summarize_tensors(m, lse, hw))
            row["stat_s"] = round(time.time() - t0, 2)
            if self.selfcheck and name in ("0", "41", "t0"):
                row["selfcheck"] = selfcheck(q, k, m, lse, self.scale)
            self.rows.append(row)

        self.handles.append(attn.q_tap.register_forward_hook(on_q))
        self.handles.append(attn.k_tap.register_forward_hook(on_k))


def selfcheck(q, k, m, lse, scale, head=3, nq=64):
    """head 하나, query 몇 개를 float64로 직접 계산해 묶음 계산과 비교한다(최대 절대 차)."""
    import torch
    N = q.shape[1]
    idx = torch.linspace(0, N - 1, nq).long()
    qq = q[0, idx, head].double().cpu()
    kk = k[0, :, head].double().cpu()
    s = qq @ kk.T * scale
    dm = (s.amax(-1) - m[head, idx].double().cpu()).abs().max().item()
    dl = (torch.logsumexp(s, -1) - lse[head, idx].double().cpu()).abs().max().item()
    return {"max_abs_m": dm, "max_abs_lse": dl}


def mem_available_gib():
    """/proc/meminfo의 MemAvailable(GiB). 페이지 캐시는 비울 수 있으므로 free가 아니라 이 값을 본다."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2 ** 20
    return float("inf")


def offload_blocks(model, device):
    """큰 해상도용: 블록 밖의 모듈은 device에 두고, 블록은 CPU에 두었다가 돌 때만 올린다."""
    for name, mod in model.named_children():
        if name != "blocks":
            mod.to(device)

    def pre(mod, args):
        mod.to(device)

    def post(mod, args, out):
        mod.to("cpu")

    for blk in model.blocks:
        blk.register_forward_pre_hook(pre)
        blk.register_forward_hook(post)


def measure(a):
    import torch
    src = os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/k2-score/src"))
    sys.path.insert(0, src)
    from nkidnn.models import moss_image as mi

    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    avail = mem_available_gib()
    if avail < a.min_free_gib:
        raise SystemExit(f"available memory {avail:.1f} GiB < {a.min_free_gib} GiB; stopping")
    root = Path(os.path.expanduser(a.ref_root))
    t0 = time.time()
    sd = mi.load_official_checkpoint(Path(os.path.expanduser(a.models)) / "transformer", dtype=torch.float32)
    model = mi.build_model(mi.config_from_state_dict(sd), device="meta")
    model.load_official_state_dict(sd, assign=True)
    model.eval().requires_grad_(False)
    del sd
    if a.device != "cpu":
        offload_blocks(model, a.device)
    print(f"model loaded in {time.time() - t0:.1f}s, threads {torch.get_num_threads()}, device {a.device}", flush=True)
    rec = Recorder(model, a.chunk, a.selfcheck, scores=not a.no_scores)
    neg = torch.load(root / "cond" / "c32" / "neg_empty.pt", map_location="cpu", weights_only=True)
    out_path = Path(os.path.expanduser(a.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():   # 끊겼다가 다시 걸면 끝난 통과는 건너뛴다
        for line in open(out_path):
            r = json.loads(line)
            if r.get("pass_done"):
                done.add((r["image"], r["step"], r["kind"]))
    steps = [int(s) for s in a.steps.split(",")]
    for image in a.images.split(","):
        d = root / "img" / image
        pid = image.split("_")[0]
        pos = torch.load(root / "cond" / "c32" / f"{pid}.pt", map_location="cpu", weights_only=True)
        traj = torch.load(d / "traj_fp32_c32.pt", map_location="cpu", weights_only=True)
        cap = torch.load(d / "capture.pt", map_location="cpu", weights_only=True) if (d / "capture.pt").exists() \
            else None
        hh, ww = traj["x"].shape[-2:]
        for s in steps:
            for kind in a.kinds.split(","):
                if (image, s, kind) in done:
                    continue
                c = pos if kind == "cond" else neg
                skip = () if kind == "cond" else tuple(int(x) for x in a.uncond_skip.split(",") if x)
                x = traj["x"][s].to(a.device)
                t = traj["timesteps"][s].to(a.device)
                rec.hw = int(hh * ww)
                rec.ctx = {"image": image, "H": int(hh) * 16, "W": int(ww) * 16, "L": int(c["L"]), "kind": kind,
                           "step": s, "t": float(traj["timesteps"][s])}
                rec.rows = []
                t1 = time.time()
                with torch.no_grad():
                    y = model(x, t, c["embeds"].to(a.device), c["mask"].to(a.device), skip)
                wall = time.time() - t1
                info = dict(image=image, step=s, kind=kind, L=int(c["L"]), pass_done=True, wall_s=round(wall, 1),
                            n_rows=len(rec.rows), skip=list(skip), finite=bool(torch.isfinite(y).all()))
                if cap is not None and s in [int(v) for v in cap["steps"]]:
                    i = [int(v) for v in cap["steps"]].index(s)
                    ref = cap["out"]["fp32_c32"][kind][i].float()
                    yy = y.float().cpu()
                    info["capture_rel_l2"] = float((yy - ref).norm() / ref.norm())
                with open(out_path, "a") as f:
                    for r in rec.rows:
                        f.write(json.dumps(r) + "\n")
                    f.write(json.dumps(info) + "\n")
                vmax = max(r["v_absmax"] for r in rec.rows)
                if a.no_scores:
                    print(f"{image} step {s} {kind}: {wall:.0f}s, {len(rec.rows)} blocks, cap "
                          f"{info.get('capture_rel_l2')}, max |v| {vmax:.1f}", flush=True)
                else:
                    worst = min(rec.rows, key=lambda r: r["lse_min"])
                    print(f"{image} step {s} {kind}: {wall:.0f}s, {len(rec.rows)} blocks, cap "
                          f"{info.get('capture_rel_l2')}, max m {max(r['m_max'] for r in rec.rows):.2f}, "
                          f"worst lse {worst['lse_min']:.2f} (block {worst['block']}), max |v| {vmax:.1f}",
                          flush=True)
                avail = mem_available_gib()
                if avail < a.min_free_gib:
                    raise SystemExit(f"available memory {avail:.1f} GiB < {a.min_free_gib} GiB; stopping")


# --------------------------------------------------------------------------- 요약


def ceil_to(x, step):
    return math.ceil(x / step - 1e-9) * step


def lse2(a, b):
    """log(e^a + e^b)."""
    hi, lo = max(a, b), min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


def block_agg(rows):
    """점수 행 -> 블록별 관측 최대, query 최대의 최소, lse 최소(어디서 나왔는지 포함)."""
    top = max(rows, key=lambda r: r["m_max"])
    worst = min(rows, key=lambda r: r["lse_min"])
    pads = [lse2(r["lse_min"], math.log((-r["L"]) % 128)) if (-r["L"]) % 128 else r["lse_min"] for r in rows]
    return dict(n_obs=len(rows), bound=rows[0]["bound"], m_max=top["m_max"],
                m_max_at=f"{top['image']} s{top['step']} {top['kind']}", m_min=min(r["m_min"] for r in rows),
                lse_min=worst["lse_min"], lse_min_at=f"{worst['image']} s{worst['step']} {worst['kind']}",
                lse_min_pad128=min(pads))


def window_fit(agg, group, umax):
    """블록 묶음을 상수 하나 C'(ln2 배수)로 덮을 때 아래쪽 여유(min lse - C' + 60)와 위쪽 여유
    (umax_b - (m_max_b - C'))의 작은 쪽을 가장 크게 하는 C'와 두 여유."""
    if not group:
        return None
    B = min(agg[b]["lse_min"] for b in group)
    A = min(umax[b] - agg[b]["m_max"] for b in group)
    best = None
    k0 = (B + 60.0 - A) / 2 / LN2
    for k in (math.floor(k0) - 1, math.floor(k0), math.ceil(k0), math.ceil(k0) + 1):
        c = k * LN2
        lower, upper = B - c + 60.0, A + c
        if best is None or min(lower, upper) > min(best["lower"], best["upper"]):
            best = {"k": k, "C": round(c, 4), "lower": round(lower, 2), "upper": round(upper, 2),
                    "min_logden": round(B - c, 2), "max_over": round(max(agg[b]["m_max"] for b in group) - c, 2),
                    "lower_block": min(group, key=lambda b: agg[b]["lse_min"]),
                    "upper_block": min(group, key=lambda b: umax[b] - agg[b]["m_max"])}
    return best


def summarize(a):
    rows, passes = [], []
    for p in a.files:
        for line in open(os.path.expanduser(p)):
            r = json.loads(line)
            (passes if r.get("pass_done") else rows).append(r)
    if a.res:
        keep = {int(x) for x in a.res.split(",")}
        rows = [r for r in rows if r["H"] in keep]
    srows = [r for r in rows if "m_max" in r]
    blocks = sorted({r["block"] for r in srows}, key=lambda b: (b.startswith("t"), int(b.lstrip("t"))))
    joint = [b for b in blocks if not b.startswith("t")]
    agg = {b: block_agg([r for r in srows if r["block"] == b]) for b in blocks}
    # |v| 최대(점수 행과 v만 잰 행 모두에서)
    vmax = {}
    for r in rows:
        if r.get("v_absmax") is not None:
            vmax[r["block"]] = max(vmax.get(r["block"], 0.0), r["v_absmax"])
    vall = max(vmax.values()) if vmax else None
    # 위쪽 한계: P = e^(s - C') <= e^U를 bf16로 싣고, 분모 sum P <= N e^U, 분자 sum P v <= N e^U |v|max를 fp32로 쌓는다
    ln_f32 = math.log(3.4028234663852886e38)
    ln_bf16 = math.log(3.3895313892515355e38)
    ln_n = math.log(a.n_max)
    u_p = ln_bf16
    u_den = ln_f32 - ln_n
    umax = {b: min(u_p, u_den, ln_f32 - ln_n - math.log(max(1.0, vmax.get(b, vall or 1.0)))) for b in blocks}
    limits = {"ln_fp32_max": round(ln_f32, 3), "ln_bf16_max": round(ln_bf16, 3), "N_max": a.n_max,
              "U_P_bf16": round(u_p, 2), "U_den_fp32": round(u_den, 2),
              "v_absmax_all": vall, "U_num_fp32_global": round(ln_f32 - ln_n - math.log(max(1.0, vall or 1.0)), 2)}
    res = {"n_score_rows": len(srows), "n_rows": len(rows), "n_passes": len(passes), "limits": limits,
           "images": sorted({r["image"] for r in srows}), "res": sorted({r["H"] for r in srows}),
           "L": sorted({r["L"] for r in srows}), "steps": sorted({r["step"] for r in srows}),
           "capture_rel_l2_max": max((p_["capture_rel_l2"] for p_ in passes if "capture_rel_l2" in p_), default=None),
           "all_finite": all(p_.get("finite", True) for p_ in passes),
           "bound_violations": [b for b in blocks if agg[b]["m_max"] > agg[b]["bound"]],
           "static_over_window": [b for b in joint if agg[b]["bound"] > WINDOW], "blocks": agg, "vmax": vmax,
           "umax": {b: round(u, 2) for b, u in umax.items()}}
    # 규칙 ceil(플랜): 블록마다 C' = ceil(관측 최대 / 간격)·간격, 조건 log 분모 >= -50
    for k, st in STEPS.items():
        fast = [b for b in joint if agg[b]["lse_min"] - ceil_to(agg[b]["m_max"], st) >= LOGDEN_MIN]
        res[f"ceil_{k}"] = {"fast": len(fast), "general": [b for b in joint if b not in fast],
                            "constants": sorted({round(ceil_to(agg[b]["m_max"], st), 4) for b in fast}),
                            "min_logden": round(min(agg[b]["lse_min"] - ceil_to(agg[b]["m_max"], st)
                                                    for b in fast), 2) if fast else None}
    # 상수 하나(창을 양쪽으로): 40·41을 뺀 결합 블록, 36·38까지 뺀 것, 둘로 나눈 것, 텍스트 블록
    general = [b for b in a.general.split(",") if b]
    g40 = [b for b in joint if b not in general]
    fits = {"one_all_but_general": window_fit(agg, g40, umax),
            "one_without_36_38": window_fit(agg, [b for b in g40 if b not in ("36", "38")], umax),
            "split_lo": window_fit(agg, [b for b in g40 if int(b) < a.split_at], umax),
            "split_hi": window_fit(agg, [b for b in g40 if int(b) >= a.split_at], umax),
            "text": window_fit(agg, [b for b in blocks if b.startswith("t")], umax)}
    res["fits"] = fits
    # 해상도별로도
    per_res = {}
    for H in res["res"]:
        rs = [r for r in srows if r["H"] == H]
        ag = {b: block_agg([r for r in rs if r["block"] == b]) for b in blocks if any(r["block"] == b for r in rs)}
        per_res[H] = window_fit(ag, [b for b in g40 if b in ag], umax)
    res["fits_per_res"] = per_res
    # 비조건(블록 22 건너뜀)에서 범위가 달라지는 블록
    cu = {}
    for b in blocks:
        c = [r for r in srows if r["block"] == b and r["kind"] == "cond"]
        u = [r for r in srows if r["block"] == b and r["kind"] == "uncond"]
        if c and u:
            cm, um = max(r["m_max"] for r in c), max(r["m_max"] for r in u)
            cl, ul = min(r["lse_min"] for r in c), min(r["lse_min"] for r in u)
            cu[b] = {"m_max_cond": round(cm, 2), "m_max_uncond": round(um, 2), "lse_min_cond": round(cl, 2),
                     "lse_min_uncond": round(ul, 2), "uncond_extends": bool(um > cm + 1.0 or ul < cl - 1.0)}
    res["cond_uncond"] = cu
    # 출력
    print(f"score rows {len(srows)} (rows {len(rows)}), passes {len(passes)}, res {res['res']}, images "
          f"{len(res['images'])}, L {res['L']}, steps {res['steps']}; capture rel L2 max {res['capture_rel_l2_max']}, "
          f"finite {res['all_finite']}")
    print(f"static bound > {WINDOW}: {res['static_over_window']}; observed > static bound: {res['bound_violations']}")
    print(f"limits: {limits}")
    print("block | bound | m_max | m_min | lse_min | lse_pad128 | |v|max | Umax | C8 | ld8 | worst lse at | max at")
    for b in blocks:
        g = agg[b]
        c8 = ceil_to(g["m_max"], STEPS["8ln2"])
        print(" | ".join([b, f"{g['bound']:.1f}", f"{g['m_max']:.2f}", f"{g['m_min']:.2f}", f"{g['lse_min']:.2f}",
                          f"{g['lse_min_pad128']:.2f}", f"{vmax.get(b, float('nan')):.1f}", f"{umax[b]:.1f}",
                          f"{c8:.2f}", f"{g['lse_min'] - c8:.1f}", g["lse_min_at"], g["m_max_at"]]))
    for k in STEPS:
        q = res[f"ceil_{k}"]
        print(f"[ceil {k}] fast {q['fast']}/{len(joint)}, general {q['general']}, constants {len(q['constants'])}, "
              f"min logden {q['min_logden']}")
    for name, f in fits.items():
        print(f"[window {name}] {f}")
    for H, f in per_res.items():
        print(f"[window res {H}] {f}")
    ext = {b: v for b, v in cu.items() if v["uncond_extends"]}
    print(f"uncond (block 22 skipped) extends the range in {len(ext)} blocks: {ext}")
    if a.json:
        Path(os.path.expanduser(a.json)).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--images", required=True, help="img/ 아래 폴더 이름, 쉼표로")
    m.add_argument("--steps", default="0,10,25,40,49")
    m.add_argument("--kinds", default="cond,uncond")
    m.add_argument("--uncond-skip", default="22")
    m.add_argument("--ref-root", default="~/nkidnn/out/moss_ref")
    m.add_argument("--models", default="~/models/moss_image")
    m.add_argument("--device", default="cpu")
    m.add_argument("--threads", type=int, default=14)
    m.add_argument("--chunk", type=int, default=512)
    m.add_argument("--min-free-gib", type=float, default=40.0)
    m.add_argument("--selfcheck", action="store_true")
    m.add_argument("--no-scores", action="store_true", help="점수를 세지 않고 |v| 최대만 모은다(이미 점수를 잰 통과용)")
    m.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("files", nargs="+")
    s.add_argument("--res", default=None, help="해상도(H)만 골라 요약, 쉼표로")
    s.add_argument("--json", default=None)
    s.add_argument("--n-max", type=int, default=20480, help="위쪽 한계 계산의 최대 시퀀스 길이")
    s.add_argument("--general", default="40,41", help="일반 경로로 두는 결합 블록")
    s.add_argument("--split-at", type=int, default=36, help="상수 둘로 나눌 때의 경계 블록")
    a = p.parse_args()
    return measure(a) if a.cmd == "measure" else summarize(a)


if __name__ == "__main__":
    sys.exit(main())
