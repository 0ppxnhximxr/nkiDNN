"""gate형 FFN의 nkilib 쪽 기준을 칩에서 확인한다(K3-T1). 인스턴스에서 실행한다.

    # (1) nkilib experimental/kimi_k3/situ_mlp가 Trn2·LNC 2에서 도는지. 돌면 torch 기준과 대조하고 NEFF를 남긴다.
    corerun.sh 3 bash ~/nkidnn/remote/run.sh situ_ref_probe.py situ --tokens 128 --out <dir>
    # (2) nkilib core mlp SwiGLU 기준선(판정 3): 컴파일·정확성 확인 후 NEFF와 meta.json(gflop)을 남긴다.
    corerun.sh 3 bash ~/nkidnn/remote/run.sh situ_ref_probe.py mlp --case swiglu_3072_8192_4096 --out <dir>
    # 시간은 act_table_probe.py bench <dir>...로 잰다(nrtpy device, --perf 잠금 안에서).

nkilib 코드는 번들(SDK 2.34.0) 그대로 import만 한다. 옮기거나 고치지 않는다.
오차는 torch fp32 기준과의 상대 L2이고, 같은 연산을 torch bf16으로 돌린 오차를 같이 적는다.
"""

import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

# 이름: (D, I, 토큰, 정규화). 정규화가 "rms"면 nkilib RMSNorm(gamma)을 켠다.
MLP_CASES = {
    "swiglu_3072_8192_4096": (3072, 8192, 4096, None),     # 판정 3의 기준 크기(MOSS 폭)
    "swiglu_3072_8192_4224": (3072, 8192, 4224, None),     # MOSS 1024² + 버킷 128
    "swiglu_rms_3072_8192_4096": (3072, 8192, 4096, "rms"),
    "swiglu_4096_12288_4096": (4096, 12288, 4096, None),   # 텍스트 인코더 FFN(긴 프롬프트)
    "swiglu_4096_12288_512": (4096, 12288, 512, None),     # 텍스트 인코더 FFN(짧은 프롬프트)
    "swiglu_4096_12288_128": (4096, 12288, 128, None),     # 텍스트 인코더 FFN(가중치 읽기에 묶이는 크기)
}


def rel_l2(out, ref):
    out = np.asarray(out, dtype=np.float32).reshape(ref.shape)
    return float(np.linalg.norm(out.astype(np.float64) - ref) / np.linalg.norm(ref))


def cmd_mlp(args):
    import ml_dtypes
    import torch

    import nki
    from nkilib.core.mlp.mlp import mlp
    from nkilib.core.utils.common_types import ActFnType, ComputationMode, NormType

    BF16 = ml_dtypes.bfloat16
    D, I, T, norm = MLP_CASES[args.case]
    os.makedirs(args.out, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = args.out
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, T, D)).astype(np.float32)
    wg = (rng.standard_normal((D, I)) / math.sqrt(D)).astype(np.float32)
    wu = (rng.standard_normal((D, I)) / math.sqrt(D)).astype(np.float32)
    wd = (rng.standard_normal((I, D)) / math.sqrt(I)).astype(np.float32)
    nw = (1.0 + 0.5 * rng.standard_normal((1, D))).astype(np.float32)
    xb, wgb, wub, wdb, nwb = (a.astype(BF16) for a in (x, wg, wu, wd, nw))
    info = {"case": args.case, "D": D, "I": I, "T": T, "norm": norm,
            "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE"),
            "gflop": round(2 * T * D * I * 3 / 1e9, 2)}
    kw = dict(activation_fn=ActFnType.SiLU, normalization_type=NormType.RMS_NORM if norm == "rms" else NormType.NO_NORM,
              skip_gate_proj=False, mode=ComputationMode.PREFILL, eps=1e-6)
    if norm == "rms":
        kw["normalization_weights_tensor"] = nwb
    t0 = time.time()
    try:
        out = nki.execute(mlp, xb, wgb, wub, wdb, **kw)
        info["first_call_s"] = round(time.time() - t0, 1)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out = np.asarray(out)
        with torch.no_grad():
            t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).double()
            h = t(xb)
            if norm == "rms":
                h = h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-6) * t(nwb)
            ref = ((torch.nn.functional.silu(h @ t(wgb)) * (h @ t(wub))) @ t(wdb)).numpy()
            tb = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(torch.bfloat16)
            hb = tb(xb)
            if norm == "rms":
                hb = (hb.float() * torch.rsqrt((hb.float() ** 2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * tb(nwb)
            ob = (torch.nn.functional.silu(hb @ tb(wgb)) * (hb @ tb(wub))) @ tb(wdb)
        info["rel_l2"] = rel_l2(out, ref)
        info["torch_bf16_rel_l2"] = rel_l2(ob.float().numpy(), ref)
        info["ratio_to_torch_bf16"] = info["rel_l2"] / info["torch_bf16_rel_l2"]
        info["ok"] = bool(np.isfinite(out.astype(np.float32)).all())
    except Exception as e:
        info["ok"] = False
        info["error"] = f"{type(e).__name__}: {e}"[:4000]
        info["traceback_tail"] = traceback.format_exc()[-3000:]
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"kind": "nkilib_mlp", **info}, f, indent=1)
    print("RESULT " + json.dumps(info))
    return 0 if info["ok"] else 1


def cmd_situ(args):
    """kimi_k3_situ_mlp(hidden_states [T, H], gate [I, H], up [I, H], down [H, I], beta, linear_beta)를 문서의 배치로 부른다."""
    import ml_dtypes
    import torch

    import nki

    BF16 = ml_dtypes.bfloat16
    os.makedirs(args.out, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = args.out
    info = {"T": args.tokens, "H": args.hidden, "I": args.inter, "beta": 4.0, "linear_beta": 25.0,
            "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "target": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE"),
            "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES")}
    try:
        import nkilib.experimental.kimi_k3.situ_mlp as sm
        info["module_file"] = sm.__file__
        from nkilib.experimental.kimi_k3.situ_mlp import kimi_k3_situ_mlp, kimi_k3_situ_mlp_torch_ref
    except Exception as e:
        info["import_error"] = f"{type(e).__name__}: {e}"
        print("RESULT " + json.dumps(info))
        return 1
    T, H, I = args.tokens, args.hidden, args.inter
    rng = np.random.default_rng(0)
    x = rng.standard_normal((T, H)).astype(np.float32).astype(BF16)
    wg = (rng.standard_normal((I, H)) * (8.0 / math.sqrt(H))).astype(np.float32).astype(BF16)
    wu = (rng.standard_normal((I, H)) * (20.0 / math.sqrt(H))).astype(np.float32).astype(BF16)
    wd = (rng.standard_normal((H, I)) / math.sqrt(I)).astype(np.float32).astype(BF16)
    info["gflop"] = round(2 * T * H * I * 3 / 1e9, 3)
    t0 = time.time()
    try:
        out = nki.execute(kimi_k3_situ_mlp, x, wg, wu, wd, 4.0, 25.0)
        info["first_call_s"] = round(time.time() - t0, 1)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out = np.asarray(out).astype(np.float32)
        ref_bf16 = kimi_k3_situ_mlp_torch_ref(x, wg, wu, wd, 4.0, 25.0)["output"].float().numpy()
        with torch.no_grad():
            t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).double()
            gg = t(x) @ t(wg).T
            uu = t(x) @ t(wu).T
            a = 4.0 * torch.tanh(gg / 4.0) * torch.sigmoid(gg) * 25.0 * torch.tanh(uu / 25.0)
            ref = (a @ t(wd).T).numpy()
        info["rel_l2_vs_fp64"] = rel_l2(out, ref)
        info["torch_ref_bf16_rel_l2_vs_fp64"] = rel_l2(ref_bf16, ref)
        info["rel_l2_vs_torch_ref"] = rel_l2(out, ref_bf16.astype(np.float64))
        info["ok"] = bool(np.isfinite(out).all())
    except Exception as e:
        info["ok"] = False
        info["first_call_s"] = round(time.time() - t0, 1)
        info["error"] = f"{type(e).__name__}: {e}"[:4000]
        info["traceback_tail"] = traceback.format_exc()[-3000:]
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"kind": "situ_mlp", **info}, f, indent=1)
    print("RESULT " + json.dumps(info))
    return 0 if info.get("ok") else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("situ")
    s.add_argument("--tokens", type=int, default=128)
    s.add_argument("--hidden", type=int, default=3072)
    s.add_argument("--inter", type=int, default=8192)
    s.add_argument("--out", required=True)
    m = sub.add_parser("mlp")
    m.add_argument("--case", required=True, choices=sorted(MLP_CASES))
    m.add_argument("--out", required=True)
    args = p.parse_args()
    args.out = os.path.expanduser(args.out)
    return {"situ": cmd_situ, "mlp": cmd_mlp}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
