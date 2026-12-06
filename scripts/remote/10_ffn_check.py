"""ffn_half_fm(융합 feed-forward 반쪽)을 실제 Anima 가중치로 시뮬레이터와 Trn2에서 검증한다. 인스턴스에서 실행한다.

    # 1) 실제 활성값 확보: 독립 구현을 FP32로 잡음 latent에 돌려 블록 0/13/27의 mlp 입력을 뜬다
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/10_ffn_check.py --mode capture
    # 2) 시뮬레이터(부분 타일, 샘플 경계가 블록 안에 걸리는 shape)
    bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/10_ffn_check.py --mode sim --tokens 1000
    # 3) 칩: 첫 케이스는 nki.execute로 컴파일하고(NEFF가 남는다) 나머지 케이스는 그 NEFF를 nrtpy로 돌린다
    NEURON_RT_VISIBLE_CORES=0 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/10_ffn_check.py --mode device --tokens 4096

기준값은 같은 입력(bf16 x, bf16 가중치, bf16로 반올림한 shift/scale/gate)을 FP32로 계산한
PyTorch 결과다. 같은 입력을 PyTorch BF16으로 돌린 오차도 같이 재서, 커널 오차가 그 1.5배
이하인지 본다. residual 덧셈이 갱신항의 잘못을 가릴 수 있으므로 갱신항 gate*y의 오차
(out - x 대 기준 gate*y)도 따로 본다. --wrong은 일부러 틀린 변형(tanh GELU, 1+scale 대신
scale)을 같은 검사에 넣어 검사가 실제로 걸러내는지 확인한다.
"""

import argparse
import glob
import json
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

SRC = os.path.expanduser("~/nkidnn/src")
OUT = os.path.expanduser("~/nkidnn/out/ffn")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
NOISE_INPUT = os.path.expanduser("~/nkidnn/out/ref_128_b2.pt")   # 02_dit_check.py가 만든 잡음 latent 입력
CAPTURE = os.path.join(OUT, "act_128_b2.pt")             # --mode capture: 독립 구현을 잡음 latent에 돌린 값
COMFY_CAPTURE = os.path.expanduser("~/nkidnn/out/capture/step10_blocks.pt")  # ComfyUI 실제 샘플링 10스텝 캡처
REAL = os.path.join(OUT, "act_comfy_step10.pt")          # --mode convert_real 결과
BLOCKS = (0, 13, 27)
BF16 = ml_dtypes.bfloat16
TOL_RATIO = 1.5

sys.path.insert(0, SRC)


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- 활성값 캡처


def stage_capture(args):
    from safetensors.torch import load_file
    from nkidnn.models import cosmos_predict2 as cp2

    t0 = time.time()
    sd = load_file(MODEL)
    file_dtypes = sorted({str(v.dtype) for v in sd.values()})
    model = cp2.build_model(sd, dtype=torch.float32)
    del sd
    log(f"model built in {time.time() - t0:.1f}s; checkpoint dtypes {file_dtypes}")

    src = torch.load(NOISE_INPUT)
    x, t, ctx = src["x"], src["t"], src["ctx"]
    if args.t is not None:
        t = torch.full_like(t, args.t)
    store = {}

    def hook(i):
        def fn(mod, a):
            store[i] = tuple(v.detach().clone() if v is not None else None for v in a)
        return fn

    handles = [model.blocks[i].mlp.register_forward_pre_hook(hook(i)) for i in BLOCKS]
    t0 = time.time()
    with torch.inference_mode():
        model(x, t, ctx)
    for h in handles:
        h.remove()
    log(f"fp32 forward on latent {list(x.shape)} t={t.tolist()} in {time.time() - t0:.1f}s")

    data = {"source": f"noise latent {list(x.shape)} from {os.path.basename(NOISE_INPUT)}, random context, "
                      f"t={t.tolist()}", "file_dtypes": file_dtypes, "blocks": {}}
    with torch.inference_mode():
        for i in BLOCKS:
            xi, emb, lora = store[i]
            mlp = model.blocks[i].mlp
            shift, scale, gate = mlp.modulation(emb, lora)
            data["blocks"][i] = {
                "x": xi.float(),                                   # [B, L, D] mlp 반쪽에 들어가는 residual
                "shift": shift[:, 0].float(), "scale": scale[:, 0].float(), "gate": gate[:, 0].float(),
                "w1": mlp.layer1.weight.detach().to(torch.bfloat16).clone(),
                "w2": mlp.layer2.weight.detach().to(torch.bfloat16).clone(),
            }
            log(f"block {i}: x absmax {xi.abs().max():.3e} rms {xi.pow(2).mean().sqrt():.3e} | "
                f"scale [{scale.min():.2f}, {scale.max():.2f}] shift absmax {shift.abs().max():.2f} "
                f"gate absmax {gate.abs().max():.2f}")
    os.makedirs(OUT, exist_ok=True)
    torch.save(data, CAPTURE)
    log("saved", CAPTURE)


def stage_convert_real(args):
    """ComfyUI 캡처(블록 입력, 반쪽별 출력, 변조)에서 mlp 반쪽 입력 residual을 순전파 식 그대로 다시 만든다."""
    d = torch.load(COMFY_CAPTURE, mmap=True)
    c = d["calls"][0]
    noise = torch.load(CAPTURE)
    out = {"source": f"ComfyUI fp32 sampling capture, step {d['step']}, sigma {d['sigma']:.4f}, "
                     f"batch 2 (negative, positive), 1024x1024", "blocks": {}}
    for i in BLOCKS:
        k = f"block{i:02d}"

        def mods(half):
            m = (c[f"{k}.adaln_mod.{half}"] + c[f"{k}.adaln_lora"])[:, 0]
            return m.chunk(3, dim=-1)       # shift, scale, gate [B, D]

        B = c[f"{k}.x_in"].shape[0]
        D = c[f"{k}.x_in"].shape[-1]
        x = c[f"{k}.x_in"].reshape(B, -1, D)
        # 블록 안 순서 그대로: x += g_sa * sa_out; x += g_ca * ca_out (ComfyUI는 addcmul)
        for half in ("self_attn", "cross_attn"):
            _, _, g = mods(half)
            x = torch.addcmul(x, g[:, None, :], c[f"{k}.{half}.out"].reshape(B, -1, D))
        shift, scale, gate = mods("mlp")
        mlp_in = c[f"{k}.mlp.in"].reshape(B, -1, D)
        mlp_out = c[f"{k}.mlp.out"].reshape(B, -1, D)
        x_out = c[f"{k}.x_out"].reshape(B, -1, D)
        h = F.layer_norm(x, (D,), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]
        chk = {
            "x_out_recon_rel": ((torch.addcmul(x, gate[:, None], mlp_out) - x_out).norm() / x_out.norm()).item(),
            "mlp_in_recon_rel": ((h - mlp_in).norm() / mlp_in.norm()).item(),
            "x_absmax": x.abs().max().item(), "x_rms": x.pow(2).mean().sqrt().item(),
            "top_channels_absmax": [(int(j), float(v)) for v, j in zip(*x.abs().amax(dim=(0, 1)).topk(4))],
            "scale_range": [scale.min().item(), scale.max().item()],
            "shift_absmax": shift.abs().max().item(), "gate_absmax": gate.abs().max().item(),
            "samples_share_modulation": bool(torch.equal(gate[0], gate[1])),
        }
        log(f"block {i}: {json.dumps(chk)}")
        out["blocks"][i] = {"x": x.clone(), "shift": shift.clone(), "scale": scale.clone(), "gate": gate.clone(),
                            "w1": noise["blocks"][i]["w1"], "w2": noise["blocks"][i]["w2"], "check": chk}
    torch.save(out, REAL)
    log("saved", REAL)


# --------------------------------------------------------------------------- 케이스와 기준값


def to_np_bf16(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16).numpy().view(BF16)


def make_case(blk, kind, tokens, batch, seed=0):
    """-> dict: 커널 입력(NumPy)과 PyTorch 입력. x는 [B, Ts, D].

    kind: real = ComfyUI 실제 샘플링 캡처, noise = 독립 구현을 잡음 latent에 돌린 값, random = 난수.
    """
    D = blk["w1"].shape[1]
    ts = tokens // batch
    if kind in ("real", "noise"):
        x = blk["x"][:batch, :ts, :]
        shift, scale, gate = blk["shift"][:batch], blk["scale"][:batch], blk["gate"][:batch]
        if x.shape[0] < batch:
            raise SystemExit(f"captured batch {x.shape[0]} < {batch}")
    else:
        g = torch.Generator().manual_seed(seed)
        # 실제 residual과 비슷한 크기(RMS 1e3), 토큰별 평균 이동과 큰 채널 몇 개를 섞는다
        x = torch.randn(batch, ts, D, generator=g) * 300
        x = x + torch.randn(batch, ts, 1, generator=g) * 100
        x[:, :, :8] *= 30
        shift = torch.randn(batch, D, generator=g) * 5
        scale = torch.randn(batch, D, generator=g) * 5
        gate = torch.randn(batch, D, generator=g) * 20
    case = {
        "x": x.to(torch.bfloat16), "shift": shift.to(torch.bfloat16), "scale": scale.to(torch.bfloat16),
        "gate": gate.to(torch.bfloat16), "w1": blk["w1"], "w2": blk["w2"], "batch": batch, "tokens": tokens,
    }
    return case


def kernel_inputs(case, scale1p_override=None):
    from nkidnn.kernels.ffn import ffn_tile_weight
    x = case["x"]
    B, ts, D = x.shape
    x_T = to_np_bf16(x.permute(2, 0, 1).reshape(D, B * ts))
    s1p = (1.0 + case["scale"].float()).numpy() if scale1p_override is None else scale1p_override
    if "w1_t" not in case:
        case["w1_t"] = ffn_tile_weight(to_np_bf16(case["w1"]))
        case["w2_t"] = ffn_tile_weight(to_np_bf16(case["w2"]))
    return {
        "x_T": x_T,
        "scale1p": np.ascontiguousarray(s1p, dtype=np.float32),
        "shift": case["shift"].float().numpy(),
        "gate": case["gate"].float().numpy(),
        "w1_t": case["w1_t"],
        "w2_t": case["w2_t"],
    }


def ffn_half_torch(x, shift, scale, gate, w1, w2):
    """독립 구현(FeedForwardHalf)과 같은 식. 입력 dtype 그대로 계산한다."""
    D = x.shape[-1]
    h = F.layer_norm(x, (D,), eps=1e-6)
    h = h * (1 + scale[:, None, :]) + shift[:, None, :]
    y = F.linear(F.gelu(F.linear(h, w1)), w2)
    return torch.addcmul(x, gate[:, None, :], y), y


def references(case):
    """-> (out_ref fp32, upd_ref fp32, out_bf16, upd_bf16) 모두 [D, T] NumPy."""
    def fm(t):
        B, ts, D = t.shape
        return t.permute(2, 0, 1).reshape(D, B * ts).float().numpy()

    with torch.inference_mode():
        args32 = [case[k].float() for k in ("x", "shift", "scale", "gate", "w1", "w2")]
        out32, y32 = ffn_half_torch(*args32)
        upd32 = case["gate"].float()[:, None, :] * y32
        args16 = [case[k] for k in ("x", "shift", "scale", "gate", "w1", "w2")]
        out16, y16 = ffn_half_torch(*args16)
        # addcmul은 bf16 y와 bf16 gate의 곱을 fp32로 더한다. 갱신항 오차는 y의 bf16 오차만 본다.
        upd16 = case["gate"].float()[:, None, :] * y16.float()
    return fm(out32), fm(upd32), fm(out16), fm(upd16)


def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def judge(out_k, x_T, refs, out_f32=None):
    """out_k: 커널 bf16 출력. out_f32: 같은 커널을 fp32 출력으로 돌린 결과(갱신항 검사용, 없으면 생략)."""
    out_ref, upd_ref, out16, upd16 = refs
    out_k = np.asarray(out_k).astype(np.float32)
    x = x_T.astype(np.float32)
    r = {
        "kernel_out": rel_l2(out_k, out_ref),
        "bf16_out": rel_l2(out16, out_ref),
        "kernel_upd": rel_l2(out_k - x, upd_ref),         # bf16 출력에서 x를 뺀 갱신항
        "bf16_upd_via_out": rel_l2(out16 - x, upd_ref),
        "bf16_upd_direct": rel_l2(upd16, upd_ref),         # PyTorch bf16의 gate*y(반올림 전)
        "finite": bool(np.isfinite(out_k).all()),
        "out_absmax": float(np.abs(out_ref).max()),
        "upd_over_x_rms": float(np.sqrt((upd_ref.astype(np.float64) ** 2).mean() / (x.astype(np.float64) ** 2).mean())),
    }
    r["ratio_out"] = r["kernel_out"] / r["bf16_out"]
    r["ratio_upd"] = r["kernel_upd"] / r["bf16_upd_via_out"]
    ok = r["finite"] and r["ratio_out"] <= TOL_RATIO and r["ratio_upd"] <= TOL_RATIO
    if out_f32 is not None:
        o32 = np.asarray(out_f32).astype(np.float32)
        r["kernel_upd_f32"] = rel_l2(o32 - x, upd_ref)
        # 코어마다 첫 토큰 블록은 LN 통계를 다른 경로로 낸다. 그 토큰들만 따로 본다(진단용, 판정에는 안 쓴다).
        T = x.shape[1]
        first = np.zeros(T, bool)
        half = -(-T // 2 // 64) * 64
        for t0 in (0, half):
            first[t0:min(T, t0 + 512)] = True
        r["kernel_upd_f32_first_blocks"] = rel_l2(o32[:, first] - x[:, first], upd_ref[:, first])
        r["kernel_upd_f32_other_blocks"] = (rel_l2(o32[:, ~first] - x[:, ~first], upd_ref[:, ~first])
                                            if (~first).any() else None)
        r["bf16_upd_direct_first_blocks"] = rel_l2(upd16[:, first], upd_ref[:, first])
        r["ratio_upd_f32"] = r["kernel_upd_f32"] / r["bf16_upd_direct"]
        ok = ok and bool(np.isfinite(o32).all()) and r["ratio_upd_f32"] <= TOL_RATIO
    r["pass"] = bool(ok)
    return r


def fmt(r):
    s = (f"out {r['kernel_out']:.3e} (bf16 {r['bf16_out']:.3e}, x{r['ratio_out']:.2f}) | "
         f"upd via bf16 out {r['kernel_upd']:.3e} (bf16 {r['bf16_upd_via_out']:.3e}, x{r['ratio_upd']:.2f})")
    if "kernel_upd_f32" in r:
        s += f" | upd f32-out {r['kernel_upd_f32']:.3e} (bf16 gate*y {r['bf16_upd_direct']:.3e}, x{r['ratio_upd_f32']:.2f})"
    return s + f" | |upd|/|x| {r['upd_over_x_rms']:.2f} {'PASS' if r['pass'] else 'FAIL'}"


# --------------------------------------------------------------------------- 실행 경로


ARG_ORDER = ("x_T", "scale1p", "shift", "gate", "w1_t", "w2_t")


def run_sim(inputs, kw):
    import nki
    from nkidnn.kernels.ffn import ffn_half_fm
    return np.asarray(nki.simulate(ffn_half_fm)(*[inputs[k] for k in ARG_ORDER], **kw))


def run_execute(inputs, kw, art_dir):
    import nki
    from nkidnn.kernels.ffn import ffn_half_fm
    os.makedirs(art_dir, exist_ok=True)
    for f in glob.glob(os.path.join(art_dir, "*.neff")):
        os.remove(f)
    os.environ["NKI_ARTIFACTS_DIR"] = art_dir
    t0 = time.time()
    out = np.asarray(nki.execute(ffn_half_fm, *[inputs[k] for k in ARG_ORDER], **kw))
    return out, time.time() - t0


class NeffRunner:
    """컴파일된 NEFF를 다른 입력으로 다시 돌린다(같은 shape이면 다시 컴파일하지 않는다)."""

    def __init__(self, neff, out_dtype):
        from nrtpy import NrtpyModel
        self.model = NrtpyModel.load_from_neff(neff)
        self.in_names = list(self.model.input_tensors_info)
        self.out_dtype = out_dtype

    def __call__(self, inputs):
        from nrtpy import NrtpyTensor
        ins = {}
        for name in self.in_names:
            key = next((k for k in ARG_ORDER if name == k or name.endswith(k)), None)
            if key is None:
                raise SystemExit(f"cannot map NEFF input {name} to a kernel argument")
            ins[name] = NrtpyTensor.from_numpy(np.ascontiguousarray(inputs[key]), name=name)
        outs = self.model(inputs=ins)          # 출력은 런타임이 잡는다(void dtype으로 온다)
        (o,) = outs.values()
        a = np.ascontiguousarray(o.numpy())
        if a.dtype != self.out_dtype:
            a = a.view(np.uint8).view(self.out_dtype)
        return a.reshape(inputs["x_T"].shape)


class Executor:
    """sim: 매번 시뮬레이터. device: 변형마다 첫 호출만 nki.execute로 컴파일하고 이후는 NEFF 재사용."""

    def __init__(self, mode, art_root, info):
        self.mode, self.art_root, self.info = mode, art_root, info
        self.runners = {}

    def __call__(self, variant, inputs, kw):
        if self.mode == "sim":
            return run_sim(inputs, kw)
        if variant in self.runners:
            return self.runners[variant](inputs)
        art_dir = f"{self.art_root}_{variant}"
        out, t_comp = run_execute(inputs, kw, art_dir)
        neffs = glob.glob(os.path.join(art_dir, "*.neff"))
        runner = NeffRunner(neffs[0], np.dtype(out.dtype))
        out2 = runner(inputs)
        self.info[variant] = {"first_execute_s": round(t_comp, 1), "neff": neffs[0], "inputs": runner.in_names,
                              # 같은 입력을 nrtpy 경로로도 돌려 두 경로가 같은 값을 내는지 본다
                              "execute_vs_nrtpy_maxabs": float(np.abs(out.astype(np.float32) - out2.astype(np.float32)).max())}
        log(f"compiled {variant}: {self.info[variant]}")
        self.runners[variant] = runner
        return out


def stage_check(args):
    import nki.language as nl
    sources = {}
    if os.path.exists(REAL):
        sources["real"] = torch.load(REAL)
    sources["noise"] = torch.load(CAPTURE)
    sources["random"] = sources["noise"]          # 가중치만 쓴다
    for kname, src in sources.items():
        log(f"{kname}: {src['source']}")
    kw = {"tok_block": args.tok_block or None, **json.loads(args.kw)}
    for k in ("w_dma", "mod_dma"):
        if kw.get(k) == "none":
            kw[k] = None
    blocks = [int(b) for b in args.blocks.split(",")]
    kinds = args.inputs.split(",")
    results = {"mode": args.mode, "tokens": args.tokens, "batch": args.batch, "kw": kw,
               "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "compiled": {}, "cases": {}}
    art_root = os.path.join(OUT, f"art_T{args.tokens}_B{args.batch}_tb{args.tok_block}{args.tag}")
    run = Executor(args.mode, art_root, results["compiled"])
    for bi in blocks:
        for kind in kinds:
            case = make_case(sources[kind]["blocks"][bi], kind, args.tokens, args.batch)
            t0 = time.time()
            refs = references(case)
            t_ref = time.time() - t0
            inputs = kernel_inputs(case)
            t0 = time.time()
            out = run("main", inputs, kw)
            out32 = run("f32", inputs, dict(kw, out_dtype=nl.float32)) if args.upd_f32 else None
            t_run = time.time() - t0
            r = judge(out, inputs["x_T"], refs, out32)
            r["ref_s"], r["run_s"] = round(t_ref, 1), round(t_run, 1)
            results["cases"][f"block{bi}_{kind}"] = r
            log(f"[block {bi:2d} {kind:6s} T={args.tokens} B={args.batch}] {fmt(r)}  (ref {t_ref:.0f}s, run {t_run:.0f}s)")

            if args.wrong and bi == blocks[0] and kind == kinds[0]:
                # 검사 자체의 검증: 틀린 변형이 걸러져야 한다
                bad = {}
                wrong_inputs = dict(inputs)
                wrong_inputs["scale1p"] = case["scale"].float().numpy()   # 1+scale 대신 scale
                bad["scale_without_1"] = judge(run("main", wrong_inputs, kw), inputs["x_T"], refs)
                # 샘플별 변조를 뒤바꾼다(샘플 경계 처리 검사)
                swapped = {k: (v[::-1].copy() if k in ("scale1p", "shift", "gate") else v) for k, v in inputs.items()}
                bad["samples_swapped"] = judge(run("main", swapped, kw), inputs["x_T"], refs)
                tanh32 = (run("gelutanh_f32", inputs, dict(kw, act="gelu_tanh", out_dtype=nl.float32))
                          if args.upd_f32 else None)
                bad["gelu_tanh"] = judge(run("gelutanh", inputs, dict(kw, act="gelu_tanh")), inputs["x_T"], refs, tanh32)
                for name, rb in bad.items():
                    log(f"    wrong variant {name:16s}: {fmt(rb)}")
                results["cases"][f"block{bi}_{kind}"]["wrong_variants"] = bad
    results["all_pass"] = all(c["pass"] for c in results["cases"].values())
    if args.wrong:
        results["wrong_all_fail"] = all(not w["pass"] for c in results["cases"].values()
                                        for w in c.get("wrong_variants", {}).values())
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"check_{args.mode}_T{args.tokens}_B{args.batch}_tb{args.tok_block}"
                             f"_lnc{results['lnc']}{args.tag}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    log(json.dumps({k: v for k, v in results.items() if k != "cases"}))
    log("saved", path)
    sys.exit(0 if results["all_pass"] else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["capture", "convert_real", "sim", "device"], required=True)
    p.add_argument("--tokens", type=int, default=4096, help="T_total = batch * 샘플당 토큰")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--blocks", default=",".join(str(b) for b in BLOCKS))
    p.add_argument("--inputs", default="random,real")
    p.add_argument("--tok-block", type=int, default=0, help="0이면 커널이 SBUF에 맞춰 고른다(ffn_plan)")
    p.add_argument("--wrong", action="store_true", help="일부러 틀린 변형도 돌려 검사가 걸러내는지 본다")
    p.add_argument("--upd-f32", action="store_true", help="fp32 출력 변형으로 갱신항 gate*y를 반올림 없이 본다")
    p.add_argument("--t", type=float, default=None, help="capture: timestep 덮어쓰기")
    p.add_argument("--tag", default="")
    p.add_argument("--kw", default="{}", help='커널 추가 인자 JSON, 예: {"w_dma": "none", "w_ring": 4}')
    args = p.parse_args()
    torch.set_num_threads(min(8, os.cpu_count()))
    if args.mode == "capture":
        stage_capture(args)
    elif args.mode == "convert_real":
        stage_convert_real(args)
    else:
        stage_check(args)


if __name__ == "__main__":
    main()
