"""attention2_fm exp 오프셋을 실행 중 입력으로(K2-T3) 탐침: score_bias([1] fp32 = -C') 판과 컴파일 시점 상수 판의 출력 대조.

    # WSL 시뮬레이터(head 2)
    wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/k2-attn && OMP_NUM_THREADS=1 \\
        NEURON_LOGICAL_NC_CONFIG=2 NKIDNN_SRC=. bash scripts/sim.sh scripts/remote/a2_bias_probe.py --mode sim \\
        --config anima --what runtime,const --cache out/k2-attn/t3sim"
    # 칩(호출 하나는 10분 안: 실행 중 판 한 번 + 상수 판 몇 개씩 나눠 부른다. a2_bias_device.sh 참고)

구성(--config): anima = head 16(시뮬레이터 2), Tq = Tk = 4096, 빠른 경로. moss = head 24(시뮬레이터 2), N 4224.
moss_mask = moss에 키 마스크(버킷 128, 유효 4158, 채운 k·v 0). anima_check = anima에 check=True(분모 출력도 대조).
상수(--consts): 기본은 anima가 8·ln2의 1~10배(블록별 상수 block_score_max가 고르는 값은 이 중에 있다. Anima 셀프 8종 포함),
moss가 입력의 코시-슈바르츠 상한과 8·ln2 x {3, 7}.
--what runtime: score_bias 판을 한 번 컴파일하고(정적 score_max=0.0) 상수마다 score_bias만 바꿔 돌린다(칩은 같은 NEFF를
    nrtpy로). 출력을 캐시에 둔다. 틀린 변형 bias+100(오프셋을 100 덜 빼 exp가 넘친다)도 돌린다.
--what const: 상수마다 score_max=C로 컴파일한 판을 돌려 캐시의 실행 중 판 출력과 바이트를 대조한다.
판정: 상수마다 바이트 동일(check면 분모도), 출력 유한, 정확한 기준(fp64) 대비 상대 L2 <= 1.5 x BF16 모사.
틀린 변형은 바이트가 다르고 (비유한 또는 기준 대비 1.5 x 모사 초과)여야 걸린 것이다.
게이트에서 빼면 안 되는 것: 상수 판과의 바이트 대조(--what const). score_bias를 GpSimd 몫(gp_bias)에 쓰지 않는
변이는 정확도로는 걸리지 않고(기준 대비 BF16 모사의 1.11배, 적대 리뷰 측정) 바이트 대조만 잡는다.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/src")))

import nki  # noqa: E402

from nkidnn.kernels import attention2 as a2mod  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LN2 = math.log(2.0)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


probe = _load("a2probe", "a2_mask_probe.py")

CONFIGS = {
    "anima": dict(heads=(16, 2), N=4096, mask=None, check=False),
    "anima_check": dict(heads=(16, 2), N=4096, mask=None, check=True),
    "moss": dict(heads=(24, 2), N=4224, mask=None, check=False),
    "moss_mask": dict(heads=(24, 2), N=4224, mask=(128, 4158), check=False),
}


def sha(arrs):
    return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrs)).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sim", "device"], required=True)
    p.add_argument("--config", required=True, choices=sorted(CONFIGS))
    p.add_argument("--what", default="runtime,const")
    p.add_argument("--consts", default=None, help="쉼표 목록(숫자). 기본은 구성별(모듈 설명)")
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--cache", required=True)
    p.add_argument("--art", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cfg = CONFIGS[args.config]
    H = args.heads or (cfg["heads"][0] if args.mode == "device" else cfg["heads"][1])
    G, dh, N = H, 128, cfg["N"]
    scale = 1.0 / math.sqrt(dh)
    q, k, v = probe.make_inputs(G, dh, N, 1.5, 0.02, args.seed)
    kw_mask = {}
    nv = N
    if cfg["mask"] is not None:
        tail, nv = cfg["mask"]
        k[:, nv:] = 0
        v[:, nv:] = 0
        mk = np.zeros((1, N), dtype=np.float32)
        mk[:, :nv] = 1.0
        kw_mask = dict(key_mask=mk, mask_tail=tail)
    cs = float(np.linalg.norm(q.astype(np.float32), axis=-1).max()
               * np.linalg.norm(k.astype(np.float32), axis=-1).max() * scale)
    if args.consts:
        consts = [float(x) for x in args.consts.split(",")]
    elif args.config.startswith("anima"):
        consts = [m * 8 * LN2 for m in range(1, 11)]
    else:
        consts = [cs, 3 * 8 * LN2, 7 * 8 * LN2]
    cache = os.path.expanduser(args.cache)
    os.makedirs(cache, exist_ok=True)
    tag = f"{args.config}_{args.mode}_h{H}_s{args.seed}"
    q_T, k_T, v_in = probe.to_kernel(q, k, v)

    # 기준(fp64)과 BF16 모사: 유효 key만(마스크가 있으면 잘라낸 길이)
    rpath = os.path.join(cache, f"{tag}_ref.npz")
    if os.path.exists(rpath):
        z = np.load(rpath)
        ref_cat, emu_err = z["ref_cat"], float(z["emu_err"])
    else:
        refs, emus = [], []
        for g in range(G):
            r, e = probe.ref_head(q[g, :nv], k[g, :nv], v[g, :nv], scale)
            refs.append(r)
            emus.append(e)
        ref_cat = np.concatenate([r.ravel() for r in refs])
        emu_err = probe.rel_l2(np.concatenate([e.ravel() for e in emus]), ref_cat)
        np.savez(rpath, ref_cat=ref_cat, emu_err=emu_err)

    def judge(raw):
        o = probe.from_kernel(raw, G, dh, N)
        valid = np.concatenate([o[g, :nv].ravel() for g in range(G)])
        fin = bool(np.isfinite(o).all())
        e = probe.rel_l2(valid, ref_cat) if fin else float("nan")
        return dict(finite=fin, rel_l2=e, ratio_emu=None if not fin else round(e / emu_err, 4),
                    accurate=bool(fin and e <= 1.5 * emu_err))

    run = probe.Runner(args.mode, args.art)
    kern = a2mod.attention2_fm
    base_kw = dict(heads=G, check=cfg["check"], **kw_mask)
    results = []
    ok = True
    if "runtime" in args.what.split(","):
        bias0 = a2mod.a2_score_bias(consts[0])
        t0 = time.time()
        res = (nki.simulate(kern)(q_T, k_T, v_in, score_max=0.0, score_bias=bias0, **base_kw) if args.mode == "sim"
               else None)
        if args.mode == "device":
            d = os.path.join(os.path.expanduser(args.art), "runtime")
            os.makedirs(d, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = d
            res = nki.execute(kern, q_T, k_T, v_in, score_max=0.0, score_bias=bias0, **base_kw)
        compile_s = round(time.time() - t0, 1)
        first = [np.asarray(x) for x in (res if isinstance(res, tuple) else (res,))]
        neff = os.path.join(os.path.expanduser(args.art), "runtime", "kernel.neff") if args.mode == "device" else None
        for i, c in enumerate(consts + ["wrong"]):
            bias = a2mod.a2_score_bias(consts[0]) + np.float32(100.0) if c == "wrong" else a2mod.a2_score_bias(c)
            if i == 0:
                outs = first
            elif args.mode == "sim":
                r_ = nki.simulate(kern)(q_T, k_T, v_in, score_max=0.0, score_bias=bias, **base_kw)
                outs = [np.asarray(x) for x in (r_ if isinstance(r_, tuple) else (r_,))]
            else:
                outs = run_neff_all(neff, {"q_T": q_T, "k_T": k_T, "v": v_in, "score_bias": bias,
                                           **({"key_mask": kw_mask["key_mask"]} if kw_mask else {})}, cfg["check"],
                                    first)
            name = "wrong" if c == "wrong" else f"{c:.6f}"
            np.savez(os.path.join(cache, f"{tag}_rt_{name}.npz"), *outs)
            j = judge(outs[0])
            info = dict(config=args.config, mode=args.mode, heads=G, N=N, what="runtime", const=c if c != "wrong" else None,
                        bias=float(bias[0]), sha=sha(outs), compile_s=compile_s if i == 0 else None,
                        emu_bf16_rel_l2=emu_err, **j)
            if c == "wrong":
                ok_c = sha(outs) != sha(first) and (not j["finite"] or not j["accurate"])
                info["caught"] = bool(ok_c)
            else:
                ok_c = j["finite"] and j["accurate"]
            info["pass"] = bool(ok_c)
            ok = ok and ok_c
            results.append(info)
            print(json.dumps(info), flush=True)
    if "const" in args.what.split(","):
        for c in consts:
            raw, dt = None, None
            t0 = time.time()
            if args.mode == "sim":
                res = nki.simulate(kern)(q_T, k_T, v_in, score_max=c, **base_kw)
            else:
                d = os.path.join(os.path.expanduser(args.art), f"const_{c:.6f}")
                os.makedirs(d, exist_ok=True)
                os.environ["NKI_ARTIFACTS_DIR"] = d
                res = nki.execute(kern, q_T, k_T, v_in, score_max=c, **base_kw)
            dt = round(time.time() - t0, 1)
            outs = [np.asarray(x) for x in (res if isinstance(res, tuple) else (res,))]
            rp = os.path.join(cache, f"{tag}_rt_{c:.6f}.npz")
            eq = None
            if os.path.exists(rp):
                z = np.load(rp)
                rt = [z[f"arr_{i}"] for i in range(len(z.files))]
                eq = len(rt) == len(outs) and all(
                    np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))
                    for a, b in zip(outs, rt))
            j = judge(outs[0])
            info = dict(config=args.config, mode=args.mode, heads=G, N=N, what="const", const=c,
                        c_prime=math.ceil(c / LN2) * LN2, sha=sha(outs), run_s=dt, bytes_equal_runtime=eq,
                        emu_bf16_rel_l2=emu_err, **j)
            info["pass"] = bool(eq and j["finite"] and j["accurate"])
            ok = ok and info["pass"]
            results.append(info)
            print(json.dumps(info), flush=True)
    if args.out:
        with open(os.path.expanduser(args.out), "a") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"summary": True, "n": len(results), "n_pass": sum(r["pass"] for r in results), "pass": ok}))
    sys.exit(0 if ok else 1)


def run_neff_all(neff, arrays, check, like):
    """같은 NEFF를 nrtpy로 다시 돌려 출력 전부(check면 o_T, den)를 처음 실행과 같은 모양·dtype으로 돌려준다."""
    from nrtpy import NrtpyModel, NrtpyTensor
    model = NrtpyModel.load_from_neff(neff)
    inputs = {}
    for n, t in model.input_tensors_info.items():
        a = np.ascontiguousarray(arrays[n])
        assert a.size == int(np.prod(t.shape)), (n, a.shape, t.shape)
        inputs[n] = NrtpyTensor.from_numpy(a.reshape(tuple(t.shape)), name=n)   # score_bias [1]은 NEFF에서 [1, 1]이다
    outs = model(inputs=inputs)
    vals = [np.ascontiguousarray(np.asarray(t.numpy())).view(np.uint8).reshape(-1) for t in outs.values()]
    assert len(vals) == len(like), (list(outs), len(like))
    res = []
    for ref in like:                     # 출력 이름 순서를 모르므로 바이트 수로 짝짓는다(o_T bf16과 den fp32는 크기가 다르다)
        m = [o for o in vals if o.size == ref.nbytes]
        assert len(m) == 1, (ref.shape, [o.size for o in vals])
        res.append(m[0].view(ref.dtype).reshape(ref.shape))
    return res


if __name__ == "__main__":
    main()
