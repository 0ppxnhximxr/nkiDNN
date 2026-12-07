"""T-T6 첫 일: nkilib gdn_cte가 실행기(torch neuron 텐서 호출)에서 호출당 9.2 ms(호스트)인데 조사 때 nrtpy device
시간은 5.23 ms였다. 그 차이를 가른다. 인스턴스에서 잠금 래퍼로 부른다.

    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/te/remote/te_gdn_gap.py <mode> --S 4096 --out <폴더>

mode
  execute  nki.execute로 같은 입력(fp32, B 1, Hk 16, Hv 32, d 128)을 돌려 NEFF를 <폴더>/execute/에 남긴다.
  torch    torch neuron 텐서로 n번 부른다: (a) 호출 n번을 내는 데 든 호스트 시간(큐에 넣는 시간), (b) 동기화까지의 시간,
           (c) 한 번씩 동기화한 시간. NKI_ARTIFACTS_DIR=<폴더>/torch로 그 경로가 만든 NEFF도 남긴다.
그 뒤 두 NEFF를 kbench.py(nrtpy device)로 재면 커널 자체의 시간이 나온다.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

SRC = os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def inputs(S, seed=0):
    rng = np.random.default_rng(seed)

    def l2(x):
        return (x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)).astype(np.float32)
    q = l2(rng.standard_normal((1, 16, S, 128)))
    k = l2(rng.standard_normal((1, 16, S, 128)))
    v = rng.standard_normal((1, 32, S, 128)).astype(np.float32)
    g = (-rng.random((1, 32, S)) * 2.0).astype(np.float32)
    b = rng.random((1, 32, S)).astype(np.float32)
    return q, k, v, g, b


def incontext(args):
    """전체 실행기(가중치 12.9 GiB 상주)에서: 통과 한 번(부품마다 동기화) 뒤, 층 0의 gdn_cte를 실행기가 만든 입력으로
    다섯 번 동기화하며 다시 부르고, 출력 크기의 텐서 할당 시간도 잰다."""
    import json
    import torch
    from nkidnn.models import qwen35_text as qt
    from nkidnn.models import te_runner as tr
    from nkilib.experimental.gdn.gdn_cte import gdn_cte
    te = os.path.expanduser("~/models/moss_image/text_encoder")
    cfg, state = qt.load_weights(te, torch.bfloat16)
    runner = tr.TeRunner(te, cfg=cfg, state=state, buckets=(args.S,))
    rows = json.load(open(os.path.expanduser("~/nkidnn/out/te/prompts.json")))["prompts"]
    ids = max(rows, key=lambda r: r["L"])["ids"][:args.S]
    for rep in range(2):
        timing = {}
        cap = {}
        runner.forward(ids, bucket=args.S, timing=timing)
        print(f"pass {rep}: gdn_core synced total {timing['gdn_core(nkilib gdn_cte)'] * 1e3:.1f} ms "
              f"({timing['gdn_core(nkilib gdn_cte)'] / 24 * 1e3:.2f} ms/call)", flush=True)
    runner.forward(ids, bucket=args.S, layers=1, capture=cap)
    q, k, v, g, b = cap["gdn_prep(compiler)"]
    LNC = tr.LNC
    with torch.inference_mode():
        for i in range(5):
            torch.neuron.synchronize()
            t0 = time.perf_counter()
            gdn_cte[LNC](q, k, v, g, b, scale=128 ** -0.5, mask_pack=runner.mask_pack)
            torch.neuron.synchronize()
            print(f"  gdn_cte on runner tensors, synced: {(time.perf_counter() - t0) * 1e3:.2f} ms", flush=True)
        for i in range(3):
            torch.neuron.synchronize()
            t0 = time.perf_counter()
            x = torch.empty(1, 32, args.S, 128, dtype=torch.float32, device=q.device)
            x.zero_()
            torch.neuron.synchronize()
            print(f"  alloc+zero {x.numel() * 4 / 2 ** 20:.0f} MiB: {(time.perf_counter() - t0) * 1e3:.2f} ms", flush=True)
            del x
    st = torch.neuron.memory_stats()
    print({k: v for k, v in st.items() if any(s in k for s in ("num_", "segment", "reserved_bytes.all.current",
                                                                 "allocated_bytes.all.current"))}, flush=True)


def switch(args):
    """같은 gdn_cte 호출을 (a) 연달아, (b) 다른 NKI 커널(mlp) 뒤에, (c) 컴파일된 torch 연산 뒤에 낸다.
    gdn_cte 호출만 동기화로 감싸 잰다. 앞 커널은 따로 동기화한 뒤 낸다."""
    import torch
    import torch_neuronx  # noqa: F401
    from nkilib.experimental.gdn.gdn_cte import gdn_cte
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    from nkilib.core.mlp.mlp import mlp
    from nkilib.core.utils.common_types import ActFnType, ComputationMode, NormType
    dev = torch.device("neuron")
    S = args.S
    q, k, v, g, b = (torch.from_numpy(x).to(dev) for x in inputs(S))
    mp = torch.from_numpy(np.ascontiguousarray(build_mask_pack(), dtype=np.float32)).to(dev)
    gen = torch.Generator().manual_seed(1)
    x = (torch.randn(1, S, 4096, generator=gen) * 0.5).bfloat16().to(dev)
    wg = (torch.randn(4096, 12288, generator=gen) / 64).bfloat16().to(dev)
    wu = (torch.randn(4096, 12288, generator=gen) / 64).bfloat16().to(dev)
    wd = (torch.randn(12288, 4096, generator=gen) / 110).bfloat16().to(dev)
    big = torch.randn(4096, S, generator=gen).to(dev)
    comp = torch.compile(lambda t: t * 1.0001 + 1.0, backend="neuron", fullgraph=True, dynamic=False)
    kw = dict(activation_fn=ActFnType.SiLU, normalization_type=NormType.NO_NORM, mode=ComputationMode.PREFILL)
    sync = torch.neuron.synchronize

    def gdn():
        return gdn_cte[2](q, k, v, g, b, scale=128 ** -0.5, mask_pack=mp)[0]

    def timed(pre):
        out = []
        for _ in range(6):
            if pre is not None:
                pre()
            sync()
            t0 = time.perf_counter()
            gdn()
            sync()
            out.append((time.perf_counter() - t0) * 1e3)
        return out
    with torch.inference_mode():
        gdn(); mlp[2](x, wg, wu, wd, **kw); comp(big); sync()
        for rep in range(2):
            for name, pre in (("gdn after gdn", None), ("gdn after mlp", lambda: mlp[2](x, wg, wu, wd, **kw)),
                              ("gdn after compiled op", lambda: comp(big))):
                t = timed(pre)
                print(f"rep {rep} {name:<24} min {min(t):7.2f} median {sorted(t)[3]:7.2f} ms  all {['%.1f' % a for a in t]}",
                      flush=True)
            t = []
            for _ in range(6):
                gdn()
                sync()
                t0 = time.perf_counter()
                mlp[2](x, wg, wu, wd, **kw)
                sync()
                t.append((time.perf_counter() - t0) * 1e3)
            print(f"rep {rep} {'mlp after gdn':<24} min {min(t):7.2f} median {sorted(t)[3]:7.2f} ms", flush=True)


def glue(args):
    """실행기와 같은 컴파일러 경로 함수(glue_gdn_prep)로 gdn_cte 입력을 만들고, 텐서의 stride와 gdn_cte 시간을 본다.
    같은 값을 연속 텐서로 다시 만든 입력과 번갈아 잰다."""
    import torch
    import torch_neuronx  # noqa: F401
    from nkidnn.models import te_runner as tr
    from nkilib.experimental.gdn.gdn_cte import gdn_cte
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    dev = torch.device("neuron")
    S = args.S
    gen = torch.Generator().manual_seed(2)
    conv = torch.randn(1, 8192, S, generator=gen).bfloat16().to(dev)
    a = torch.randn(32, S, generator=gen).bfloat16().to(dev)
    b = torch.randn(32, S, generator=gen).bfloat16().to(dev)
    valid = torch.ones(S).to(dev)
    a_log = (torch.rand(32, generator=gen) * 2).to(dev)
    dt = torch.randn(32, generator=gen).to(dev)
    prep = torch.compile(tr.glue_gdn_prep, backend="neuron", fullgraph=True, dynamic=False)
    mp = torch.from_numpy(np.ascontiguousarray(build_mask_pack(), dtype=np.float32)).to(dev)
    sync = torch.neuron.synchronize
    with torch.inference_mode():
        outs = prep(conv, a, b, valid, a_log, dt, 16, 32, 128, 128)
        sync()
        for name, t in zip("qkvgb", outs):
            print(f"{name}: shape {tuple(t.shape)} stride {t.stride()} offset {t.storage_offset()} contiguous {t.is_contiguous()}",
                  flush=True)
        clean = tuple(torch.from_numpy(t.cpu().numpy()).to(dev) for t in outs)
        sync()
        for rep in range(3):
            for name, ins in (("glue outputs", outs), ("re-uploaded copies", clean)):
                ts = []
                for _ in range(5):
                    sync()
                    t0 = time.perf_counter()
                    gdn_cte[2](*ins, scale=128 ** -0.5, mask_pack=mp)
                    sync()
                    ts.append((time.perf_counter() - t0) * 1e3)
                print(f"rep {rep} {name:<20} min {min(ts):7.2f} median {sorted(ts)[2]:7.2f} ms", flush=True)
            ts = []
            for _ in range(3):
                sync()
                t0 = time.perf_counter()
                fresh = prep(conv, a, b, valid, a_log, dt, 16, 32, 128, 128)
                gdn_cte[2](*fresh, scale=128 ** -0.5, mask_pack=mp)
                sync()
                ts.append((time.perf_counter() - t0) * 1e3)
            print(f"rep {rep} {'prep + gdn (fresh)':<20} min {min(ts):7.2f} median {sorted(ts)[1]:7.2f} ms", flush=True)
            tp, tg = [], []
            for _ in range(3):
                sync()
                t0 = time.perf_counter()
                fresh = prep(conv, a, b, valid, a_log, dt, 16, 32, 128, 128)
                t1 = time.perf_counter()
                sync()
                t2 = time.perf_counter()
                gdn_cte[2](*fresh, scale=128 ** -0.5, mask_pack=mp)
                sync()
                t3 = time.perf_counter()
                tp.append(((t1 - t0) * 1e3, (t2 - t0) * 1e3))
                tg.append((t3 - t2) * 1e3)
            print(f"rep {rep} prep dispatch / prep+sync {['%.2f/%.2f' % x for x in tp]} ms; gdn after synced prep "
                  f"{['%.2f' % x for x in tg]} ms", flush=True)


def addr(args):
    """같은 값의 입력 두 벌 A, B. (1) A만 연달아, (2) A와 B를 번갈아, (3) 매번 새로 만든 입력(같은 값을 복사)으로
    gdn_cte를 부른다. 각 호출은 동기화로 감싼다. 입력 주소가 바뀔 때만 느리면 원인은 NEFF 입출력의 주소 바인딩이다.
    비교로 같은 실험을 우리 gemm_fm(4096 -> 12416, 토큰 S)에도 한다."""
    import torch
    import torch_neuronx  # noqa: F401
    from nkidnn.kernels.gemm import gemm_fm
    from nkilib.experimental.gdn.gdn_cte import gdn_cte
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    dev = torch.device("neuron")
    S = args.S
    host = [torch.from_numpy(x) for x in inputs(S)]
    A = [t.to(dev) for t in host]
    B = [t.to(dev) for t in host]
    mp = torch.from_numpy(np.ascontiguousarray(build_mask_pack(), dtype=np.float32)).to(dev)
    gen = torch.Generator().manual_seed(3)
    xh = torch.randn(4096, S, generator=gen).bfloat16()
    w = (torch.randn(4096, 12416, generator=gen) / 64).bfloat16().to(dev)
    XA, XB = xh.to(dev), xh.to(dev)
    sync = torch.neuron.synchronize

    def run(label, fn, sets, n=8):
        ts = []
        for i in range(n):
            ins = sets(i)
            sync()
            t0 = time.perf_counter()
            fn(ins)
            sync()
            ts.append((time.perf_counter() - t0) * 1e3)
        print(f"{label:<44} {['%.2f' % t for t in ts]}", flush=True)
    gdn = lambda ins: gdn_cte[2](*ins, scale=128 ** -0.5, mask_pack=mp)  # noqa: E731
    gem = lambda x: gemm_fm(x, w)  # noqa: E731
    with torch.inference_mode():
        gdn(A); gem(XA); sync()
        for rep in range(2):
            run(f"rep {rep} gdn_cte same inputs A", gdn, lambda i: A)
            run(f"rep {rep} gdn_cte alternate A/B", gdn, lambda i: A if i % 2 == 0 else B)
            run(f"rep {rep} gdn_cte fresh copies each call", gdn, lambda i: [t.to(dev) for t in host])
            run(f"rep {rep} gemm_fm same input", gem, lambda i: XA)
            run(f"rep {rep} gemm_fm alternate A/B", gem, lambda i: XA if i % 2 == 0 else XB)


def addr_ours(args):
    """addr과 같은 실험을 우리 gdn_fused_fm(conv까지, Qwen3.5 크기)으로: 같은 입력 반복, A/B 번갈아, 매번 새로 복사."""
    import torch
    import torch_neuronx  # noqa: F401
    from nkidnn.kernels.gdn import gdn_consts, gdn_fused_fm
    dev = torch.device("neuron")
    S = args.S
    gen = torch.Generator().manual_seed(4)
    host = [(torch.randn(8192, S, generator=gen) * 0.5).bfloat16(), torch.randn(4096, S, generator=gen).bfloat16(),
            torch.randn(32, S, generator=gen).bfloat16(), torch.randn(32, S, generator=gen).bfloat16(),
            torch.ones(1, S), (torch.rand(32, 1, generator=gen) * 2), torch.randn(32, 1, generator=gen),
            torch.ones(128, 1), torch.from_numpy(gdn_consts()), (torch.randn(8192, 4, generator=gen) * 0.5).bfloat16()]
    A = [t.to(dev) for t in host]
    B = [t.to(dev) for t in host]
    sync = torch.neuron.synchronize

    def call(ins):
        return gdn_fused_fm(*ins[:9], n_k_heads=16, conv_w=ins[9], scale=128 ** -0.5)

    def run(label, sets, n=8):
        ts = []
        for i in range(n):
            ins = sets(i)
            sync()
            t0 = time.perf_counter()
            call(ins)
            sync()
            ts.append((time.perf_counter() - t0) * 1e3)
        print(f"{label:<44} {['%.2f' % t for t in ts]}", flush=True)
    with torch.inference_mode():
        call(A)
        sync()
        for rep in range(2):
            run(f"rep {rep} gdn_fused_fm same inputs A", lambda i: A)
            run(f"rep {rep} gdn_fused_fm alternate A/B", lambda i: A if i % 2 == 0 else B)
            run(f"rep {rep} gdn_fused_fm fresh copies each call", lambda i: [t.to(dev) for t in host])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("execute", "torch", "capture", "incontext", "switch", "glue", "addr", "addr_ours"))
    p.add_argument("--real", action="store_true", help="torch: capture로 저장한 실제 층 0 입력을 쓴다")
    p.add_argument("--compiled", action="store_true", help="torch: 입력을 torch.compile 함수 하나를 거친 텐서로 준다")
    p.add_argument("--S", type=int, default=4096)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", default=os.path.expanduser("~/nkidnn/out/te/gap"))
    args = p.parse_args()
    import nki
    from nkilib.experimental.gdn.gdn_cte import gdn_cte
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    real_path = os.path.join(args.out, f"real_S{args.S}.npz")
    if args.mode == "capture":
        import json
        import torch
        from nkidnn.models import qwen35_text as qt
        from nkidnn.models import te_runner as tr
        te = os.path.expanduser("~/models/moss_image/text_encoder")
        cfg, state = qt.load_weights(te, torch.bfloat16)
        runner = tr.TeRunner(te, cfg=cfg, state=state, only_layers={0}, buckets=(args.S,))
        rows = json.load(open(os.path.expanduser("~/nkidnn/out/te/prompts.json")))["prompts"]
        ids = max(rows, key=lambda r: r["L"])["ids"][:args.S]
        cap = {}
        runner.forward(ids, bucket=args.S, layers=1, capture=cap)
        qq, kk, vv, gg, bb = (t.float().cpu().numpy() for t in cap["gdn_prep(compiler)"])
        np.savez(real_path, q=qq, k=kk, v=vv, g=gg, b=bb)
        print(f"saved {real_path}: g min {gg.min():.3f} max {gg.max():.3g}, beta min {bb.min():.3g}", flush=True)
        return
    if args.mode == "addr":
        addr(args)
        return
    if args.mode == "addr_ours":
        addr_ours(args)
        return
    if args.mode == "glue":
        glue(args)
        return
    if args.mode == "switch":
        switch(args)
        return
    if args.mode == "incontext":
        incontext(args)
        return
    if getattr(args, "real", False):
        z = np.load(real_path)
        q, k, v, g, b = (np.ascontiguousarray(z[n]) for n in ("q", "k", "v", "g", "b"))
    else:
        q, k, v, g, b = inputs(args.S)
    mp = np.ascontiguousarray(build_mask_pack(), dtype=np.float32)
    if args.mode == "execute":
        d = os.path.join(args.out, f"execute_S{args.S}")
        os.makedirs(d, exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = d
        t0 = time.time()
        out = nki.execute(gdn_cte, q, k, v, g, b, scale=128 ** -0.5, mask_pack=mp)
        print(f"execute: {time.time() - t0:.1f}s, out {np.asarray(out[0]).shape}; artifacts {sorted(os.listdir(d))}",
              flush=True)
        return
    import torch
    import torch_neuronx  # noqa: F401
    d = os.path.join(args.out, f"torch_S{args.S}{'_real' if args.real else ''}")
    os.makedirs(d, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = d
    dev = torch.device("neuron")
    tq, tk, tv, tg, tb = (torch.from_numpy(x).to(dev) for x in (q, k, v, g, b))
    if args.compiled:
        ident = torch.compile(lambda *xs: tuple(x * 1.0 for x in xs), backend="neuron", fullgraph=True, dynamic=False)
        tq, tk, tv, tg, tb = ident(tq, tk, tv, tg, tb)
        torch.neuron.synchronize()
    print(f"inputs: real={args.real} compiled={args.compiled} g min {float(g.min()):.3f}", flush=True)
    tmp = torch.from_numpy(mp).to(dev)
    LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))

    def call():
        return gdn_cte[LNC](tq, tk, tv, tg, tb, scale=128 ** -0.5, mask_pack=tmp)[0]
    with torch.inference_mode():
        t0 = time.time()
        call()
        torch.neuron.synchronize()
        print(f"first call {time.time() - t0:.1f}s", flush=True)
        for rep in range(3):
            torch.neuron.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.n):
                call()
            t_enq = time.perf_counter() - t0
            torch.neuron.synchronize()
            t_all = time.perf_counter() - t0
            each = []
            for _ in range(args.n):
                t1 = time.perf_counter()
                call()
                torch.neuron.synchronize()
                each.append(time.perf_counter() - t1)
            print(f"rep {rep}: enqueue {t_enq / args.n * 1e3:.2f} ms/call, enqueue+sync {t_all / args.n * 1e3:.2f} ms/call,"
                  f" synced each min {min(each) * 1e3:.2f} median {sorted(each)[len(each) // 2] * 1e3:.2f} ms", flush=True)
    print(f"artifacts {sorted(os.listdir(d))[:20]}", flush=True)


if __name__ == "__main__":
    main()
