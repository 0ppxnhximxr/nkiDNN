"""K1-T8 확인: 긴 시퀀스용 head 묶음 사슬이 head 전부를 한 번에 부른 경로와 바이트 단위로 같은가.

    # 시뮬레이터(WSL)
    NKIDNN_SRC=<트리> NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/k1_head_groups_check.py --mode sim <구성>...
    # 칩(인스턴스, TorchNeuron eager. 구성 하나 = 잠금 래퍼 호출 하나)
    NKIDNN_SRC=<트리> bash ~/nkidnn/remote/corerun.sh 0 bash ~/nkidnn/remote/run.sh k1_head_groups_check.py --mode chip <구성> [--time]

구성: "<bench front 문제>|G=3[|tail=128|pads=50/..][|rms]"(proj=qkv 셀프, v 토큰 우선).
    한 번에: 앞단 -> attention2_fm(head 전부) -> 뒷단
    묶음:    앞단 -> head_group_views -> attention2_fm x G(묶음마다 heads = B*H/G) -> join_head_groups -> 뒷단
             (nkidnn/spec/head_groups.py)
    어텐션은 일반 경로(score_max None)이고, key_mask·mask_tail은 두 경로에 같게 준다. 뒷단의 gate와 W_o는 seed 고정 난수다.
판정: 이은 어텐션 출력과 뒷단 출력이 모두 한 번에 부른 경로와 바이트 동일이면 PASS.
    칩에서는 텐서가 neuron 장치에 있는 채로 뷰를 만든다(q·k 행 뷰, v 열 뷰를 커널에 그대로 넘긴다).
    시뮬레이터는 NumPy 뷰를 연속 배열로 바꿔 넘긴다(뷰의 의미는 같다. 칩의 뷰 동작은 칩에서 본다).
--time(칩): 묶음 0의 attention2_fm 호출 시간을 v 열 뷰 그대로와 미리 .contiguous()로 만든 v로 번갈아 잰다(sync 포함,
    호스트 시간, 반복 중앙값). 런타임이 연속이 아닌 입력을 속으로 복사하는지 본다. join_head_groups 시간도 잰다.
변이 RED: nkidnn/spec/head_groups.py를 고친 사본 트리로 --expect fail(묶음 순서 바꾸기, head 경계를 하나 밀기).
"""

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.expanduser(os.environ.get("NKIDNN_SRC", os.path.join(HERE, "..", ".."))))
sys.path.insert(0, SRC)
sys.path.insert(1, HERE)
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np  # noqa: E402


def parse_spec(spec):
    parts = spec.split("|")
    o = {"G": "1", "tail": None, "pads": None, "rms": False}
    for t in parts[1:]:
        if t == "rms":
            o["rms"] = True
        else:
            k, v = t.split("=", 1)
            o[k] = v
    return parts[0], int(o["G"]), o


class Runner:
    """sim: nki.simulate(NumPy). chip: 커널을 neuron 장치 텐서로 바로 부른다(TorchNeuron eager)."""

    def __init__(self, mode):
        self.mode = mode
        if mode == "chip":
            import torch
            import torch_neuronx  # noqa: F401
            self.torch = torch

    def dev(self, a):
        if self.mode == "sim" or not isinstance(a, np.ndarray):
            return a
        from nkidnn.bench.drivers._common import _to_neuron
        return _to_neuron(a)

    def sync(self):
        if self.mode == "chip":
            self.torch.neuron.synchronize()

    def call(self, kernel, *args, **kw):
        import inspect
        inspect.signature(getattr(kernel, "func", kernel)).bind(*args, **kw)     # eager는 없는 키워드를 조용히 버린다
        if self.mode == "sim":
            import nki
            args = [np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a for a in args]
            kw = {k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
            r = nki.simulate(kernel)(*args, **kw)
        else:
            r = kernel(*args, **kw)
        return r

    def host(self, t):
        if self.mode == "sim":
            return np.asarray(t)
        from nkidnn.bench.drivers._common import _from_torch
        return _from_torch(t)


def _bits(a):
    a = np.ascontiguousarray(np.asarray(a))
    return a.view(np.uint16) if a.dtype.itemsize == 2 else a.view(np.uint32)


def compare(a, b):
    a, b = _bits(a), _bits(b)
    if a.shape != b.shape:
        return False, {"shape": [list(a.shape), list(b.shape)]}
    n = int((a != b).sum())
    d = {"diff_elems": n}
    if n:
        d["first"] = [int(i) for i in np.argwhere(a != b)[0]]
    return n == 0, d


def chain(spec, mode, do_time, lnc):
    from nkidnn.bench.drivers._common import build_call, weight
    from nkidnn.bench.problem import driver_module, parse
    from nkidnn.bench.refs import bf
    from nkidnn.kernels.attention2 import attention2_fm
    from nkidnn.kernels.attn_proj import attn_back_fm, attn_front_fm, attn_tile_weight
    from nkidnn.spec.head_groups import head_group_views, join_head_groups
    prob, G, opts = parse_spec(spec)
    p = parse("front:" + prob)
    m = driver_module("front")
    x = m.make_inputs(p, np.random.default_rng(p.seed))
    c = build_call(m, p, x)
    B, L, F, D, dh = p.B, p.L, p.F, p.D, p.dh
    H = F // dh
    kw = dict(c.kw)
    if opts["rms"]:
        kw["x_norm"] = "rms"
    akw = {}
    if opts["tail"] is not None:
        pads = [int(v) for v in opts["pads"].split("/")] if opts["pads"] else [0] * B
        mask = np.ones((B, L), np.float32)
        for b, n in enumerate(pads):
            if n:
                mask[b, L - n:] = 0.0
        kw.update(key_mask=mask, mask_tail=int(opts["tail"]))
        akw = {"key_mask": mask, "mask_tail": int(opts["tail"])}
    rng = np.random.default_rng(7)
    wo = attn_tile_weight(bf(weight(rng, D, F)))
    gate = (0.5 + rng.random((B, D))).astype(np.float32)
    R = Runner(mode)
    fargs = [R.dev(a) for a in c.args.values()]
    fkw = {k: R.dev(v) for k, v in kw.items()}
    akw = {k: R.dev(v) for k, v in akw.items()}
    xd, wod, gated = fargs[0], R.dev(wo), R.dev(gate)
    q, k, v = R.call(attn_front_fm, *fargs, **fkw)
    # 한 번에
    o1 = R.call(attention2_fm, q, k, v, B * H, **akw)
    out1 = R.call(attn_back_fm, xd, o1, gated, wod)
    # 묶음
    views = head_group_views(q, k, v, H, G, batch=B, lnc=lnc)
    os_ = [R.call(attention2_fm, qg, kg, vg, B * H // G, **akw) for qg, kg, vg in views]
    oj = join_head_groups(os_, batch=B)
    outg = R.call(attn_back_fm, xd, oj, gated, wod)
    R.sync()
    ok_o, d_o = compare(R.host(oj), R.host(o1))
    ok, d = compare(R.host(outg), R.host(out1))
    rec = {"attn_out": d_o, "out": d, "heads": H, "groups": G}
    if do_time and mode == "chip":
        qg, kg, vg = views[0]
        vc = vg.contiguous()
        R.sync()

        def t_call(vv, reps=20):
            ts = []
            for _ in range(reps):
                R.sync()
                t0 = time.perf_counter()
                R.call(attention2_fm, qg, kg, vv, B * H // G, **akw)
                R.sync()
                ts.append((time.perf_counter() - t0) * 1e3)
            return ts
        a_view, a_cont = [], []
        for _ in range(3):                                   # 번갈아
            a_view += t_call(vg)
            a_cont += t_call(vc)
        tj = []
        for _ in range(20):
            R.sync()
            t0 = time.perf_counter()
            join_head_groups(os_, batch=B)
            R.sync()
            tj.append((time.perf_counter() - t0) * 1e3)
        rec["time_ms"] = {"attn_v_view_median": round(statistics.median(a_view), 4),
                          "attn_v_contig_median": round(statistics.median(a_cont), 4),
                          "attn_v_view_min": round(min(a_view), 4), "attn_v_contig_min": round(min(a_cont), 4),
                          "join_median": round(statistics.median(tj), 4), "v_view_is_contiguous": bool(vg.is_contiguous())}
    return ok and ok_o, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--mode", choices=("sim", "chip"), default="sim")
    ap.add_argument("--expect", choices=("pass", "fail"), default="pass")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    bad = 0
    for spec in a.cases:
        t0 = time.time()
        rec = {"case": spec, "mode": a.mode, "src": SRC, "lnc": lnc}
        try:
            ok, d = chain(spec, a.mode, a.time, lnc)
            rec.update(verdict="PASS" if ok else "FAIL", **d)
        except Exception as e:  # noqa: BLE001
            rec.update(verdict="ERROR", exc=type(e).__name__, msg=str(e)[:300])
        rec["want"] = a.expect.upper()
        good = rec["verdict"] == rec["want"] or (a.expect == "fail" and rec["verdict"] == "ERROR")
        rec["ok"] = good
        rec["sec"] = round(time.time() - t0, 1)
        bad += not good
        print(("OK  " if good else "BAD ") + json.dumps(rec, ensure_ascii=False)[:700], flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
