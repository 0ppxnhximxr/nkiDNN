"""M-T1 완료 기준 1: 호스트 FP32 경로. 배선(MossWiring)이 만든 커널 입력(타일 배치 가중치, 접은 공유 변조, 커널 배치
RoPE 표, 텍스트 경로)을 커널 계약대로 FP32로 계산한 통과(contract_forward_fp32)가 기준 구현 moss_image.py(FP32)와
같은지 본다. 칩을 쓰지 않는다(CPU). Trn2 인스턴스에서:

    NKIDNN_SRC=~/nkidnn/moss/src ~/venvs/anima/bin/python ~/nkidnn/moss/remote/moss_trn2_host.py equiv [--threads 8]
    NKIDNN_SRC=~/nkidnn/moss/src ~/venvs/anima/bin/python ~/nkidnn/moss/remote/moss_trn2_host.py equiv --wrong all
    NKIDNN_SRC=~/nkidnn/moss/src ~/venvs/anima/bin/python ~/nkidnn/moss/remote/moss_trn2_host.py rope

equiv: 1024², GPU 캡처(p062, seed 1003)의 스텝 25 입력 latent·timestep, 텍스트 조건 C32 p062(L=62)와 p512(L=512)를
       조건(42블록)·비조건(블록 22 건너뜀)으로, 빈 부정 프롬프트(L=10)는 비조건으로. 판정: 상대 L2 ≤ 1e-5.
       텍스트 경로(텍스트 임베딩 + 텍스트 블록 2개)도 따로 대조한다.
       --wrong: 배선을 일부러 틀리게 한 변형(u·g 뒤바꿈, 회전 없는 16쌍에 h축 회전, scale_a·scale_f 뒤바꿈, 정규화
       가중치를 접지 않음)이 걸러지는지.
rope:  RoPE 적용 정밀도. 블록 13의 실제 q(스텝 25, L=62, FP32 기준 구현)로 (가) 커널 방식(fp32 표, fp32 회전, bf16 한 번
       반올림)과 (나) 기준 구현 BF16 방식(표와 입력을 bf16으로, bf16 원소 연산)을 FP32 정답과 비교한다.
결과: ~/nkidnn/out/moss/m_t1/host_equiv[_wrong].json, host_rope.json
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_trn2_common as mc  # noqa: E402

import torch  # noqa: E402

from nkidnn.models import moss_image as mi  # noqa: E402
from nkidnn.models.specs import moss_wiring as mw  # noqa: E402

R = mc.OUT / "m_t1"
TOL = 1e-5
CASES = [("p062", ()), ("p062", (22,)), ("p512", ()), ("p512", (22,)), ("neg_empty", (22,))]
WRONGS = ["ug_swap", "rope_unrotated", "mod_swap", "norm_unfolded"]


def ref32():
    """FP32 기준 구현(BF16 가중치를 FP32로)."""
    sd = mi.load_official_checkpoint(mc.MODELS / "transformer", dtype=torch.float32)
    m = mi.build_model(mi.config_from_state_dict(sd), device="meta")
    m.load_official_state_dict(sd, assign=True)
    return m.eval().requires_grad_(False)


class Wrong:
    """배선을 일부러 틀리게(with 안에서만). 배선 파일은 고치지 않는다."""

    def __init__(self, name, w):
        self.name, self.w, self.undo = name, w, []

    def __enter__(self):
        w = self.w
        if self.name == "ug_swap":
            for i in range(w.num_blocks):
                b = getattr(w, f"b{i}_w1")
                old = b.clone()
                b[0::2], b[1::2] = old[1::2].clone(), old[0::2].clone()
                self.undo.append(lambda b=b, old=old: b.copy_(old))
        elif self.name == "rope_unrotated":
            orig = mi.rope_coordinates

            def coords(h, wd, L, device=None):
                c = orig(h, wd, L, device)
                c[:, 0] = c[:, 2]          # r축(회전 없는 16쌍)에 h 좌표를 준다
                return c
            mi.rope_coordinates = coords
            self.undo.append(lambda: setattr(mi, "rope_coordinates", orig))
        elif self.name == "mod_swap":
            orig = w.host_modulation

            def swapped(t):
                blk, fin = orig(t)
                return blk[:, [0, 4, 2, 3, 1, 5]], fin   # scale_a <-> scale_f
            w.host_modulation = swapped
            self.undo.append(lambda: delattr(w, "host_modulation"))
        elif self.name == "norm_unfolded":
            n1, n2 = w._host["n1"].clone(), w._host["n2"].clone()
            w._host["n1"].fill_(1.0)
            w._host["n2"].fill_(1.0)
            self.undo.append(lambda: (w._host["n1"].copy_(n1), w._host["n2"].copy_(n2)))
        else:
            raise ValueError(self.name)
        return self

    def __exit__(self, *exc):
        for f in reversed(self.undo):
            f()


def cmp(a, b):
    a, b = a.double(), b.double()
    d = a - b
    return {"rel_l2": float(d.norm() / b.norm()), "max_abs": float(d.abs().max()), "ref_rms": float(b.pow(2).mean().sqrt()),
            "bit_identical": bool(torch.equal(a, b))}


@torch.no_grad()
def cmd_equiv(a):
    cap = mc.load_capture()
    si = cap["steps"].index(25) if isinstance(cap["steps"], list) else 1
    x = cap["x"][si]                                  # [1, 128, 64, 64]
    if a.hw:
        x = x[..., : a.hw, : a.hw].contiguous()       # 빠른 시험용(--hw 16)
    t = float(cap["timesteps"][si])
    mc.log(f"capture step 25: t={t}")
    w = mc.make_wiring("fp32")
    r = ref32()
    res = {"tolerance": TOL, "timestep": t, "cases": [], "text": {}, "wiring": w.summary(), "kernel_files": mc.kernel_files_hash()}
    pids = sorted({p for p, _ in CASES})
    ctx = {p: mc.load_cond("c32", p)[0] for p in pids}
    names = [None] if not a.wrong else (WRONGS if a.wrong == ["all"] else a.wrong)
    want_cache = {}

    def reference(p, skip):
        # 틀린 변형(rope_unrotated)이 moss_image의 함수를 바꾸므로 기준은 변형 밖에서 미리 만든다
        k = (p, tuple(skip))
        if k not in want_cache:
            want_cache[k] = r(x, torch.tensor([t]), ctx[p][None].float(), None, skip_layers=skip)
        return want_cache[k]
    if a.wrong:
        reference("p062", ())
    for name in names:
        rows = []
        cm = Wrong(name, w) if name else None
        if cm:
            cm.__enter__()
        try:
            cases = CASES if name is None else [("p062", ())]
            if name is None:
                for p in pids:
                    t0 = time.time()
                    got = mw.contract_text_fp32(w, ctx[p])
                    L = ctx[p].shape[0]
                    cos, sin = r.rope(0, 0, L)
                    want = r.text_tokens(ctx[p][None].float(), cos, sin)[0].t()
                    res["text"][p] = {"L": L, **cmp(got, want), "seconds": round(time.time() - t0, 1)}
                    mc.log(f"text {p} L={L}: {res['text'][p]}")
            for p, skip in cases:
                t0 = time.time()
                got = mw.contract_forward_fp32(w, x, t, ctx[p], skip)
                t1 = time.time()
                want = reference(p, skip)
                t2 = time.time()
                row = {"cond": p, "L": int(ctx[p].shape[0]), "skip": list(skip), **cmp(got, want),
                       "contract_s": round(t1 - t0, 1), "reference_s": round(t2 - t1, 1)}
                row["pass"] = row["rel_l2"] <= TOL and bool(torch.isfinite(got).all())
                rows.append(row)
                mc.log(("" if name is None else f"[{name}] ") + str(row))
        finally:
            if cm:
                cm.__exit__(None, None, None)
        if name is None:
            res["cases"] = rows
            res["all_pass"] = all(r_["pass"] for r_ in rows) and all(v["rel_l2"] <= TOL for v in res["text"].values())
        else:
            res.setdefault("wrong", {})[name] = {"rows": rows, "caught": any(not r_["pass"] for r_ in rows)}
    if a.wrong:
        # 되돌린 뒤 다시 맞는지
        got = mw.contract_forward_fp32(w, x, t, ctx["p062"], ())
        res["after_restore"] = cmp(got, reference("p062", ()))
        res["all_caught"] = all(v["caught"] for v in res["wrong"].values())
        mc.write_json(R / f"host_equiv_wrong{a.tag}.json", res)
        mc.log({"all_caught": res["all_caught"], "after_restore": res["after_restore"]})
        ok = res["all_caught"] and res["after_restore"]["rel_l2"] <= TOL
    else:
        mc.write_json(R / f"host_equiv{a.tag}.json", res)
        mc.log({"all_pass": res["all_pass"]})
        ok = res["all_pass"]
    if not ok:
        raise SystemExit(1)


@torch.no_grad()
def cmd_bucket(a):
    """버킷 경로의 식(0행 채움, 채운 key를 뺀 어텐션, 이미지 f = 실제 길이인 RoPE 표)을 칩 없이 본다: 배선 텐서로 계약대로
    FP32 계산한 통과를 버킷 길이와 정확한 길이로 내서 대조한다(판정: 상대 L2 ≤ 1e-5). 틀린 변형(채운 key를 빼지 않음,
    이미지 f를 버킷 길이로)이 걸러지는지도 본다."""
    cap = mc.load_capture()
    si = cap["steps"].index(25)
    x = cap["x"][si]
    if a.hw:
        x = x[..., : a.hw, : a.hw].contiguous()
    t = float(cap["timesteps"][si])
    w = mc.make_wiring("fp32")
    res = {"tolerance": TOL, "timestep": t, "hw": int(x.shape[-1]), "cases": [], "wrong": {}}
    cases = [("p062", (), 128), ("neg_empty", (22,), 128), ("p062", (), 256)]
    exact = {}
    for p, skip, Lb in cases:
        ctx = mc.load_cond("c32", p)[0]
        k = (p, skip)
        if k not in exact:
            exact[k] = mw.contract_forward_fp32(w, x, t, ctx, skip)
        t0 = time.time()
        got = mw.contract_forward_fp32(w, x, t, ctx, skip, length=Lb)
        row = {"cond": p, "L": int(ctx.shape[0]), "Lb": Lb, "skip": list(skip), **cmp(got, exact[k]),
               "seconds": round(time.time() - t0, 1)}
        row["pass"] = row["rel_l2"] <= TOL and bool(torch.isfinite(got).all())
        res["cases"].append(row)
        mc.log(row)
    ctx = mc.load_cond("c32", "p062")[0]
    orig_kv, orig_rope = mw.key_valid, mw.rope_kernel_table

    def no_mask(n, n_valid, device):
        return orig_kv(n, n, device)

    def image_f_bucket(h, wd, L, hd, base, length=None):
        return orig_rope(h, wd, L if length is None else length, hd, base, length=length)
    for name, patch in (("pad_not_masked", ("key_valid", no_mask)), ("image_f_bucket", ("rope_kernel_table", image_f_bucket))):
        setattr(mw, *patch)
        try:
            got = mw.contract_forward_fp32(w, x, t, ctx, (), length=128)
        finally:
            mw.key_valid, mw.rope_kernel_table = orig_kv, orig_rope
        row = cmp(got, exact[("p062", ())])
        row["caught"] = not (row["rel_l2"] <= TOL)
        res["wrong"][name] = row
        mc.log(name, row)
    res["all_pass"] = all(r_["pass"] for r_ in res["cases"])
    res["all_caught"] = all(v["caught"] for v in res["wrong"].values())
    mc.write_json(mc.OUT / a.outdir / f"host_bucket{a.tag}.json", res)
    mc.log({"all_pass": res["all_pass"], "all_caught": res["all_caught"]})
    if not (res["all_pass"] and res["all_caught"]):
        raise SystemExit(1)


@torch.no_grad()
def cmd_rope(a):
    """RoPE 적용 정밀도: 커널 방식 대 기준 구현 BF16 방식."""
    cap = mc.load_capture()
    x = cap["x"][1]
    t = float(cap["timesteps"][1])
    ctx = mc.load_cond("c32", "p062")[0]
    r = ref32()
    blk_i = a.block
    got = {}

    def hook(mod, args, kwargs=None):
        got["x"] = args[0].clone()
    h = r.blocks[blk_i].register_forward_pre_hook(hook)
    r(x, torch.tensor([t]), ctx[None].float(), None, skip_layers=())
    h.remove()
    xin = got["x"]                                                   # [1, N, D]
    blk_mod, _ = r.modulation(torch.tensor([t]), 1, torch.device("cpu"))
    shift, scale = blk_mod[:, 0, None], blk_mod[:, 1, None]
    at = r.blocks[blk_i].attn
    hh = at.norm(xin) * (1 + scale) + shift
    N = xin.shape[1]
    heads = (1, N, at.num_heads, at.head_dim)
    res = {"block": blk_i, "timestep": t, "N": N}
    for nm, lin, nrm in (("q", at.q, at.q_norm), ("k", at.k, at.k_norm)):
        pre = nrm(lin(hh).view(heads))                              # fp32, RoPE 앞
        cos, sin = r.rope(64, 64, ctx.shape[0])
        exact = mi.apply_rope_split_half(pre.double(), cos.double(), sin.double())
        kern = mi.apply_rope_split_half(pre, cos, sin).to(torch.bfloat16)      # fp32 표·fp32 회전, 한 번 반올림
        offi = mi.apply_rope_split_half(pre.to(torch.bfloat16), cos.to(torch.bfloat16), sin.to(torch.bfloat16))
        pre16 = pre.to(torch.bfloat16)
        exact16in = mi.apply_rope_split_half(pre16.double(), cos.double(), sin.double())
        res[nm] = {"kernel_way_vs_fp64": mc.rel_l2(kern, exact), "official_bf16_way_vs_fp64": mc.rel_l2(offi, exact),
                   "kernel_vs_official": mc.rel_l2(kern, offi),
                   "official_bf16_way_vs_fp64_of_bf16_input": mc.rel_l2(offi, exact16in),
                   "bf16_round_only": mc.rel_l2(exact.to(torch.bfloat16), exact)}
        mc.log(nm, res[nm])
    mc.write_json(R / "host_rope.json", res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["equiv", "rope", "bucket"])
    p.add_argument("--outdir", default="m_t2")
    p.add_argument("--wrong", nargs="*", default=None)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--block", type=int, default=13)
    p.add_argument("--hw", type=int, default=0, help="latent를 hw x hw로 잘라 빠르게 시험(판정용이 아니다)")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    {"equiv": cmd_equiv, "rope": cmd_rope, "bucket": cmd_bucket}[a.cmd](a)


if __name__ == "__main__":
    main()
