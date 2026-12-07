"""R-T2: 우리 기준 구현(nkidnn.models.moss_image)을 공식 MOSSImageTransformer와 대조한다. GPU 인스턴스에서 실행한다.

    cd ~/nkidnn/moss-ref/remote
    NKIDNN_SRC=~/nkidnn/moss-ref/src ~/venvs/moss/bin/python moss_model_equiv.py --dtype fp32
    NKIDNN_SRC=~/nkidnn/moss-ref/src ~/venvs/moss/bin/python moss_model_equiv.py --dtype bf16
    NKIDNN_SRC=~/nkidnn/moss-ref/src ~/venvs/moss/bin/python moss_model_equiv.py --dtype fp32 --wrong all
    NKIDNN_SRC=~/nkidnn/moss-ref/src CUDA_VISIBLE_DEVICES= ~/venvs/moss/bin/python moss_model_equiv.py --cpu-loader

--cpu-loader: CPU FP32, 256²(L=62, 조건·비조건)에서 우리 구현을 safetensors에서 직접 읽어(diffusers 없이,
load_official_checkpoint) 공식 트랜스포머(diffusers from_pretrained)와 비교한다. Trn2 호스트처럼 diffusers가
없는 곳에서 쓰는 적재 경로의 확인이다.

A10에 FP32 두 벌(약 38 GiB)은 들어가지 않으므로, 우리 모듈을 meta 장치에서 만들고 공식 모듈의
파라미터 텐서를 복사 없이 그대로 받는다(load_official_state_dict(..., assign=True)). 모든 파라미터의
data_ptr이 같은지 확인한다.

경우: 1024², 텍스트 조건 L ∈ {10, 62, 512, 4096}(C32 조건 파일: neg_empty, p062, p512, p4096),
타임스텝 3개(공식 스케줄의 0, 25, 49번째), 조건(42블록)·비조건(블록 22 건너뜀).
입력 latent는 x_t = (1 − σ)·x0 + σ·ε(x0 = R-T1의 FP32 최종 latent, ε = R-T1 잡음)로 실제와 비슷하게 만든다.
판정: 출력 상대 L2 ≤ 1e-5(fp32). bf16은 참고값이다.

--wrong: 우리 구현을 일부러 틀리게 바꾼 변형이 판정에서 걸러지는지 본다(L=62, 스텝 25, 조건·비조건 한 번씩).
  situ_beta       SiTU β_u 25 -> 24
  rope_f_padded   이미지 토큰의 RoPE f 좌표를 실제 길이 L 대신 L + 66(버킷까지 채운 길이처럼)
  mod_order       변조 벡터 순서를 (scale, shift, ...)로 뒤바꿈
  skip_wrong      건너뛰는 블록을 22 대신 21
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_common as mc  # noqa: E402

mc.add_src_path()
import torch  # noqa: E402

from nkidnn.models import moss_image as mi  # noqa: E402

TOL = 1e-5
COND_DIR = mc.OUT / "cond" / "c32"
DEFAULT_CONDS = ["neg_empty", "p062", "p512", "p4096"]
STEP_IDX = [0, 25, 49]
WRONGS = ["situ_beta", "rope_f_padded", "mod_order", "skip_wrong"]


def build_pair(dtype):
    off = mc.load_official_transformer(dtype)
    cfg = mi.config_from_state_dict(off.state_dict())
    ours = mi.build_model(cfg, device="meta")
    ours.load_official_state_dict(off.state_dict(), assign=True)
    ours.eval().requires_grad_(False)
    # 파라미터가 정말 같은 텐서인지(복사 없음)
    off_sd = off.state_dict()
    ours_sd = mi.ours_to_official(ours.state_dict())
    shared = sum(1 for k, v in ours_sd.items() if v.data_ptr() == off_sd[k].data_ptr())
    info = {"params": len(ours_sd), "shared_data_ptr": shared, "config": cfg.__dict__,
            "gpu_allocated_GiB": torch.cuda.memory_allocated() / 2**30}
    if shared != len(ours_sd) or set(ours_sd) != set(off_sd) - {"rope.bands"}:
        raise RuntimeError(f"parameters are not shared: {info}")
    return off, ours, info


def inputs(size):
    noise = mc.load_noise(mc.OUT / "r_t1" / f"noise_s42_{size}x{size}.pt")
    x0 = torch.load(mc.OUT / "r_t1" / "latent_fp32.pt", weights_only=True)["latent"]
    timesteps, sigmas = mi.moss_schedule(50)
    cases = []
    for i in STEP_IDX:
        s = sigmas[i]
        cases.append((i, timesteps[i], ((1 - s) * x0 + s * noise)))
    return cases


def compare(a, b):
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    d = a - b
    return {"rel_l2": float(d.norm() / b.norm()), "max_abs": float(d.abs().max()),
            "ref_rms": float(b.pow(2).mean().sqrt()), "bit_identical": bool(torch.equal(a, b))}


@torch.no_grad()
def run_cases(off, ours, conds, cases, skip_sets, wrong_skip=None):
    rows = []
    for cname in conds:
        c = mc.load_cond(COND_DIR / f"{cname}.pt")
        emb, mask = c["embeds"].cuda(), c["mask"].cuda()
        for i, t, x in cases:
            x = x.cuda()
            for kind, skip in skip_sets:
                t0 = time.perf_counter()
                ref = off(x, t, emb, mask, skip_layers=list(skip) or None).sample
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                ours_skip = wrong_skip if (wrong_skip is not None and skip) else skip
                got = ours(x, t, emb, mask, skip_layers=ours_skip)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                row = {"cond": cname, "L": c["L"], "step": i, "t": float(t), "kind": kind,
                       "skip": list(skip), **compare(got, ref),
                       "official_s": round(t1 - t0, 3), "ours_s": round(t2 - t1, 3)}
                row["pass"] = row["rel_l2"] <= TOL and bool(torch.isfinite(got).all())
                rows.append(row)
                mc.log(f"  {cname:>9} L={row['L']:>4} step {i:>2} {kind:>6}: rel_l2 {row['rel_l2']:.3e} "
                       f"max_abs {row['max_abs']:.3e} bit_identical {row['bit_identical']} "
                       f"({row['official_s']}s / {row['ours_s']}s)")
    return rows


class Wrong:
    """우리 구현을 일부러 틀리게 바꾸고(with 안에서만) 되돌린다. 모듈 파일은 고치지 않는다."""

    def __init__(self, name, ours):
        self.name, self.ours, self.undo = name, ours, []

    def __enter__(self):
        o = self.ours
        if self.name == "situ_beta":
            mods = [m for m in o.modules() if hasattr(m, "hidden_beta")]
            for m in mods:
                self.undo.append((m, "hidden_beta", m.hidden_beta))
                m.hidden_beta = 24.0
        elif self.name == "rope_f_padded":
            orig = mi.rope_coordinates

            def padded(height, width, text_length, device=None):
                c = orig(height, width, text_length, device)
                c[: height * width, 1] = float(text_length + 66)
                return c
            self.undo.append((mi, "rope_coordinates", orig))
            mi.rope_coordinates = padded
        elif self.name == "mod_order":
            orig = mi.JointBlock.forward

            def swapped(blk, x, cos, sin, modulation):
                m = modulation[:, [1, 0, 2, 4, 3, 5]]
                return orig(blk, x, cos, sin, m)
            self.undo.append((mi.JointBlock, "forward", orig))
            mi.JointBlock.forward = swapped
        elif self.name == "skip_wrong":
            pass  # run_cases의 wrong_skip으로
        else:
            raise ValueError(self.name)
        return self

    def __exit__(self, *exc):
        for obj, attr, val in reversed(self.undo):
            setattr(obj, attr, val)


@torch.no_grad()
def cpu_loader_check():
    torch.set_num_threads(8)
    off = mc.load_official_transformer(torch.float32, device=None)
    sd = mi.load_official_checkpoint(mc.MODELS / "transformer", dtype=torch.float32)
    ours = mi.build_model(mi.config_from_state_dict(sd), device="meta")
    ours.load_official_state_dict(sd, assign=True)
    independent = ours.patch_embed.weight.data_ptr() != off.video_embedder.weight.data_ptr()
    c = mc.load_cond(COND_DIR / "p062.pt")
    x = mc.make_noise(7, 256, 256)
    rows = []
    for skip in ((), (22,)):
        a = off(x, torch.tensor(700.0), c["embeds"], c["mask"], skip_layers=list(skip) or None).sample
        b = ours(x, torch.tensor(700.0), c["embeds"], c["mask"], skip_layers=skip)
        rows.append({"skip": list(skip), **compare(b, a)})
        mc.log(rows[-1])
    res = {"independent_tensors": independent, "rows": rows,
           "pass": independent and all(r["bit_identical"] for r in rows)}
    mc.write_json(mc.OUT / "r_t2" / "equiv_cpu_loader.json", res)
    if not res["pass"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--conds", nargs="*", default=DEFAULT_CONDS)
    p.add_argument("--wrong", nargs="*", default=None, help="'all' 또는 변형 이름들")
    p.add_argument("--cpu-loader", action="store_true")
    args = p.parse_args()
    if args.cpu_loader:
        return cpu_loader_check()
    mc.strict_fp32()
    flags = mc.assert_no_tf32()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    off, ours, share = build_pair(dtype)
    mc.log("shared parameters:", share["shared_data_ptr"], "/", share["params"],
           f"GPU allocated {share['gpu_allocated_GiB']:.2f} GiB")
    cases = inputs(1024)
    skip_sets = [("cond", ()), ("uncond", (22,))]
    res = {"dtype": args.dtype, "tolerance": TOL, "share": share, "precision_flags": flags, "env": mc.env_info(),
           "nkidnn_src": str(mc.SRC), "moss_image_sha256": mc.file_sha256(mi.__file__)}
    if args.wrong is None:
        rows = run_cases(off, ours, args.conds, cases, skip_sets)
        res["rows"] = rows
        res["all_pass"] = all(r["pass"] for r in rows)
        res["all_bit_identical"] = all(r["bit_identical"] for r in rows)
        res["max_rel_l2"] = max(r["rel_l2"] for r in rows)
        out = mc.OUT / "r_t2" / f"equiv_{args.dtype}.json"
    else:
        names = WRONGS if args.wrong == ["all"] else args.wrong
        res["wrong"] = {}
        for name in names:
            mc.log(f"wrong variant {name}")
            with Wrong(name, ours):
                rows = run_cases(off, ours, ["p062"], [cases[1]], skip_sets,
                                 wrong_skip=(21,) if name == "skip_wrong" else None)
            res["wrong"][name] = {"rows": rows, "caught": any(not r["pass"] for r in rows)}
        # 되돌린 뒤 다시 같은지(원복 확인)
        rows = run_cases(off, ours, ["p062"], [cases[1]], skip_sets)
        res["after_restore"] = {"rows": rows, "pass": all(r["pass"] for r in rows)}
        res["all_caught"] = all(v["caught"] for v in res["wrong"].values())
        out = mc.OUT / "r_t2" / f"equiv_wrong_{args.dtype}.json"
    mc.write_json(out, res)
    mc.log({k: v for k, v in res.items() if k in ("all_pass", "all_bit_identical", "max_rel_l2", "all_caught")})
    if args.wrong is None and not res["all_pass"]:
        raise SystemExit(1)
    if args.wrong is not None and not (res["all_caught"] and res["after_restore"]["pass"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
