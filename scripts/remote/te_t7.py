"""T-T7: Trn2 텍스트 인코더(TeRunner)의 조건 C_trn으로 MOSS-Image를 Trn2에서 생성하고 GPU 기준과 대조한다.

세 단계를 다른 프로세스에서 돌린다(텍스트 인코더와 DiT를 한 프로세스에 올리지 않는다. 조건은 파일로 넘긴다).

  cond   [--proj-norm compiler|fused] [--kind ctrn] [--ids neg_empty p012 ...]      (텍스트 인코더 코드: NKIDNN_SRC)
         moss_prompts.json의 프롬프트와 기본 부정 프롬프트를 TeRunner로 돌려 GPU 조건 파일과 같은 형식
         (moss_common.save_cond: embeds [1, L, 4096], mask [1, L] bool, prompt, L, content_sha256, token_sha256, kind)으로
         MOSS_REF/cond/<kind>/<id>.pt에 쓴다. 먼저 토큰 열이 GPU 쪽과 같은지 본다(TE prompts.json의 토큰 번호 해시 ==
         moss_prompts.json의 token_sha256 == cond/c32/<id>.pt의 token_sha256. 다르면 멈춘다). 프롬프트마다 C_trn 대
         C32, C16 대 C32의 상대 L2. 결과 MOSS_OUT/t_t7/cond_<kind>.json.
  gen    --images <id ...> [--kind ctrn] [--tag T] [--swap <pid>]                 (DiT 코드: NKIDNN_SRC, M_REMOTE)
         M-T3의 생성(moss_trn2_generate: Euler 50스텝, shift 5, CFG 3, 비조건은 블록 22를 건너뜀, 조건·비조건을 두
         장치에서 같이)을 조건만 바꿔 돌린다: 조건·비조건 모두 cond/<kind>/(--swap이면 조건은 다른 프롬프트의 것, 변이).
         조건은 fp32로 바꿔 넣는다(M-T3의 C32와 같은 dtype. bf16 값은 fp32에서 정확하다). 최종 latent는
         MOSS_OUT/t_t7/latents/<id><tag>.pt, 기록은 t_t7/img/<id><tag>.json.
  judge  [--tag T]     이미지마다 Trn2 전체 대 (가)(C32 + FP32 DiT) 상대 L2, 분모 (다)(C16 + BF16 DiT)와 (나)(C32 + BF16
         DiT)(기준 img/summary.json), 같은 이미지의 "C32 + Trn2 DiT"(M-T3 m_t3/img/<id>.json, 그 latent와 Trn2 전체의
         차이도). 통과: ÷(다) 비율의 기하평균 1.15 이하, NaN·Inf 없음. 결과 t_t7/judge<tag>.json.
  compare --tags "" _fused   같은 이미지 두 구성의 비율을 나란히(fused 재판정 자료).
  summary [--out ~/nkidnn/out/te/t7/judge.json]   기본·fused·변이 판정과 조건 텐서 표를 json 하나로.

환경 변수: MOSS_REF(기준, ~/nkidnn/out/moss/ref), MOSS_OUT(~/nkidnn/out/moss), TE_OUT(~/nkidnn/out/te, TE prompts.json),
M_REMOTE(moss_trn2_common.py·moss_trn2_generate.py가 있는 폴더. gen에서만), MOSS_SUMMARY(기준 img/summary.json),
MOSS_PROMPTS(moss_prompts.json).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
REF = Path(os.path.expanduser(os.environ.get("MOSS_REF", "~/nkidnn/out/moss/ref")))
OUT = Path(os.path.expanduser(os.environ.get("MOSS_OUT", "~/nkidnn/out/moss")))
TE_OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))
SUMMARY = Path(os.path.expanduser(os.environ.get("MOSS_SUMMARY", str(HERE / "moss_ref_summary.json"))))
PROMPTS = Path(os.path.expanduser(os.environ.get("MOSS_PROMPTS", str(HERE / "moss_prompts.json"))))
R = OUT / "t_t7"
NEG = "neg_empty"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    tmp.replace(path)


def token_sha256(ids) -> str:
    """moss_common.token_sha256과 같다: 쉼표로 이은 10진 토큰 번호 문자열(UTF-8)의 SHA-256."""
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def tensor_sha256(*tensors):
    """moss_common·moss_trn2_common.tensor_sha256과 같다(load_cond가 이 값을 다시 확인한다)."""
    import torch
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes())
    return h.hexdigest()


def rel_l2(a, b):
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    return float((a - b).norm() / b.norm())


def load_cond_file(kind, pid):
    import torch
    rec = torch.load(REF / "cond" / kind / f"{pid}.pt", map_location="cpu", weights_only=True)
    if tensor_sha256(rec["embeds"], rec["mask"]) != rec["content_sha256"]:
        raise RuntimeError(f"cond {kind}/{pid}: content hash mismatch")
    return rec


def geomean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


# --------------------------------------------------------------------------- cond (텍스트 인코더)


def cmd_cond(a):
    import torch
    src = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
    sys.path.insert(0, str(src))
    from nkidnn.models import qwen35_text as qt
    from nkidnn.models import te_runner as tr
    moss = json.loads(PROMPTS.read_text(encoding="utf-8"))
    mp = {moss["negative"]["id"]: moss["negative"], **{q["id"]: q for q in moss["prompts"]}}
    te = {r["id"]: r for r in json.loads((TE_OUT / "prompts.json").read_text())["prompts"]}
    ids_list = a.ids or list(mp)
    # 1) 토큰 열 확인(세 곳이 같아야 한다)
    tok = {}
    for pid in ids_list:
        ids = te[pid]["ids"]
        th = token_sha256(ids)
        c32 = load_cond_file("c32", pid)
        same = th == mp[pid]["token_sha256"] == c32["token_sha256"] and len(ids) == int(c32["L"])
        tok[pid] = {"L": len(ids), "te_token_sha256": th, "moss_prompts_token_sha256": mp[pid]["token_sha256"],
                    "c32_token_sha256": c32["token_sha256"], "same": same}
        log(f"tokens {pid:>9} L {len(ids):>5}: {'same' if same else 'DIFFERENT'}")
    if not all(t["same"] for t in tok.values()):
        write_json(R / f"cond_{a.kind}_tokens.json", tok)
        raise SystemExit("token sequences differ from the GPU side: stop")
    # 2) TeRunner(지금 main의 기본 구성, proj_norm만 인자). 결과 캐시는 끈다(조건마다 한 번).
    t0 = time.time()
    cfg, state = qt.load_weights(Path(os.path.expanduser("~/models/moss_image")) / "text_encoder", torch.bfloat16)
    runner = tr.TeRunner(Path(os.path.expanduser("~/models/moss_image")) / "text_encoder", cfg=cfg, state=state,
                         proj_norm=a.proj_norm, cache_size=0)
    log(f"TeRunner loaded in {time.time() - t0:.1f}s (proj_norm {runner.proj_norm_impl}, gdn {runner.gdn_impl}, "
        f"conv {runner.gdn_conv}, rstd {runner.gdn_rstd})")
    conf = {"proj_norm": runner.proj_norm_impl, "gdn": runner.gdn_impl, "gdn_conv": runner.gdn_conv,
            "gdn_rstd": runner.gdn_rstd, "buckets": list(runner.buckets),
            "te_runner_sha256": hashlib.sha256(Path(tr.__file__).read_bytes()).hexdigest()}
    out_dir = REF / "cond" / a.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, index = {}, {}
    for pid in ids_list:
        ids = te[pid]["ids"]
        t1 = time.time()
        y = runner.forward(ids, use_cache=False)                   # [L, 4096] bf16
        sec = time.time() - t1
        emb = y[None].contiguous()
        mask = torch.ones(1, emb.shape[1], dtype=torch.bool)
        rec = {"embeds": emb, "mask": mask, "prompt": mp[pid]["text"], "L": int(mask.sum()),
               "content_sha256": tensor_sha256(emb, mask), "token_sha256": tok[pid]["te_token_sha256"],
               "kind": a.kind.upper(), "dtype_run": "torch.bfloat16", "device": "trn2", "runner": conf}
        path = out_dir / f"{pid}.pt"
        torch.save(rec, path)
        index[pid] = {"L": rec["L"], "content_sha256": rec["content_sha256"], "token_sha256": rec["token_sha256"],
                      "path": str(path), "seconds": round(sec, 3), "finite": bool(torch.isfinite(emb.float()).all())}
        c32 = load_cond_file("c32", pid)
        c16 = load_cond_file("c16", pid)
        r32 = c32["embeds"][0][c32["mask"][0]].float()
        r16 = c16["embeds"][0][c16["mask"][0]].float()
        t = emb[0].float()
        row = {"L": rec["L"], "ctrn_vs_c32": rel_l2(t, r32), "c16_vs_c32": rel_l2(r16, r32),
               "ctrn_vs_c16": rel_l2(t, r16)}
        if rec["L"] > 1:
            row["ctrn_vs_c32_excl0"] = rel_l2(t[1:], r32[1:])
            row["c16_vs_c32_excl0"] = rel_l2(r16[1:], r32[1:])
        row["ratio"] = row["ctrn_vs_c32"] / row["c16_vs_c32"]
        rows[pid] = row
        log(f"{a.kind} {pid:>9} L {rec['L']:>5}: C_trn vs C32 {100 * row['ctrn_vs_c32']:.3f}% | C16 vs C32 "
            f"{100 * row['c16_vs_c32']:.3f}% | ratio {row['ratio']:.3f} | {sec:.2f}s")
    write_json(out_dir / "index.json", {"kind": a.kind.upper(), "runner": conf, "conds": index})
    write_json(R / f"cond_{a.kind}.json", {"runner": conf, "tokens": tok, "rows": rows})


# --------------------------------------------------------------------------- gen (DiT)


def cmd_gen(a):
    import torch
    sys.path.insert(0, os.path.expanduser(os.environ.get("M_REMOTE", "~/nkidnn/te/t7/remote")))
    import moss_trn2_common as mc
    import moss_trn2_generate as mg
    multi = mg.make_multi(a.buckets)
    w = multi.runners[0].wiring
    u_emb = mc.load_cond(a.kind, NEG)[0][None].float()
    (R / "latents").mkdir(parents=True, exist_ok=True)
    (R / "img").mkdir(parents=True, exist_ok=True)
    for image in a.images:
        p = mg.ref_paths(image)
        noise = mg._load(p["noise"], "noise")
        f32 = mg._load(p["fp32"], "latent")
        b16 = mg._load(p["bf16"], "latent")
        pid = image.split("_")[0]
        cpid = a.swap or pid
        c_emb = mc.load_cond(a.kind, cpid)[0][None].float()
        L = int(c_emb.shape[1])
        la0 = mg.loadavg()
        t0 = time.time()
        x, times, text_s = mg.generate(multi, noise, c_emb, u_emb)
        wall = time.time() - t0
        finite = bool(torch.isfinite(x).all())
        rec = {"image": image, "prompt": pid, "cond_prompt": cpid, "variant": "swap" if a.swap else "normal",
               "kind": a.kind, "L": L, "bucket": w.text_bucket(L).length, "finite": finite,
               "trn2_full_vs_fp32": mc.rel_l2(x, f32), "gpu_bf16_c32_vs_fp32_recomputed": mc.rel_l2(b16, f32),
               "trn2_full_vs_gpu_bf16_c32": mc.rel_l2(x, b16),
               "steps": len(times), "step_ms_median": statistics.median(times), "step_ms_first": times[0],
               "text_path_s": text_s, "wall_s": wall, "loadavg_before": la0, "loadavg_after": mg.loadavg(),
               "kernel_files": mc.kernel_files_hash(), "run": "corerun.sh 1-2 (normal lock)"}
        m3 = OUT / "m_t3" / "latents" / f"{image}.pt"
        if m3.exists():
            rec["trn2_full_vs_c32_trn2_dit"] = mc.rel_l2(x, mg._load(m3, "latent"))
        torch.save({"latent": x, "image": image, "kind": a.kind, "cond_prompt": cpid, "tag": a.tag},
                   R / "latents" / f"{image}{a.tag}.pt")
        write_json(R / "img" / f"{image}{a.tag}.json", rec)
        log({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items() if k != "kernel_files"})
    multi.close()


# --------------------------------------------------------------------------- judge


def judge_rows(tag):
    summ = {r["id"]: r for r in json.loads(SUMMARY.read_text())["images"]}
    rows = []
    for f in sorted(glob.glob(str(R / "img" / f"*{tag}.json"))):
        r = json.load(open(f))
        if os.path.basename(f) != f"{r['image']}{tag}.json":
            continue
        s = summ[r["image"]]["latent_rel_l2"]
        den_c, den_b = s["bf16_c16_vs_fp32_c32"], s["bf16_c32_vs_fp32_c32"]
        m3f = OUT / "m_t3" / "img" / f"{r['image']}.json"
        m3 = json.load(open(m3f)) if m3f.exists() else None
        full = r["trn2_full_vs_fp32"]
        row = {"image": r["image"], "L": r["L"], "variant": r["variant"], "cond_prompt": r["cond_prompt"],
               "kind": r["kind"], "finite": r["finite"], "trn2_full_vs_fp32": full,
               "den_c16_bf16": den_c, "den_c32_bf16": den_b, "ratio_c16": full / den_c, "ratio_c32bf16": full / den_b,
               "den_c32_bf16_recomputed_matches": abs(r["gpu_bf16_c32_vs_fp32_recomputed"] - den_b) < 1e-9,
               "c32_trn2_dit_vs_fp32": m3["trn2_vs_fp32"] if m3 else None,
               "c32_trn2_dit_ratio_c16": (m3["trn2_vs_fp32"] / den_c) if m3 else None,
               "full_vs_c32_trn2_dit": r.get("trn2_full_vs_c32_trn2_dit"),
               "step_ms_median": r["step_ms_median"]}
        rows.append(row)
    return rows


def cmd_judge(a):
    rows = judge_rows(a.tag)
    normal = [r for r in rows if r["variant"] == "normal"]
    if not normal:                       # 변이만 있는 태그(예: _swap): 줄만 적는다
        write_json(R / f"judge{a.tag}.json", {"variants": rows})
        for r in rows:
            log(f"{r['image']:24s} {r['variant']:6s} cond {r['cond_prompt']} full {100 * r['trn2_full_vs_fp32']:6.2f}% "
                f"ratio ÷(다) {r['ratio_c16']:.3f} ÷(나) {r['ratio_c32bf16']:.3f} finite {r['finite']}")
        return
    gm_c = geomean([r["ratio_c16"] for r in normal])
    gm_b = geomean([r["ratio_c32bf16"] for r in normal])
    m3 = [r for r in normal if r["c32_trn2_dit_ratio_c16"] is not None]
    res = {"n": len(normal), "ratio_c16_geomean": gm_c, "ratio_c32bf16_geomean": gm_b,
           "ratio_c16_min": min(r["ratio_c16"] for r in normal), "ratio_c16_max": max(r["ratio_c16"] for r in normal),
           "geo_std_ratio_c16": math.exp(statistics.pstdev([math.log(r["ratio_c16"]) for r in normal])),
           "all_finite": all(r["finite"] for r in normal),
           "pass": gm_c <= 1.15 and all(r["finite"] for r in normal),
           "c32_trn2_dit_ratio_c16_geomean": geomean([r["c32_trn2_dit_ratio_c16"] for r in m3]) if m3 else None,
           "full_vs_c32_geomean": geomean([r["trn2_full_vs_fp32"] for r in m3]) / geomean(
               [r["c32_trn2_dit_vs_fp32"] for r in m3]) if m3 else None,
           "variants": [r for r in rows if r["variant"] != "normal"], "rows": normal}
    write_json(R / f"judge{a.tag}.json", res)
    for r in rows:
        c32 = (f" | C32+Trn2DiT {100 * r['c32_trn2_dit_vs_fp32']:6.2f}% (÷(다) {r['c32_trn2_dit_ratio_c16']:.3f})"
               if r["c32_trn2_dit_vs_fp32"] is not None else "")
        log(f"{r['image']:24s} {r['variant']:6s} L={r['L']:5d} full {100 * r['trn2_full_vs_fp32']:6.2f}% | (다) "
            f"{100 * r['den_c16_bf16']:6.2f}% ratio {r['ratio_c16']:.3f} | (나) {100 * r['den_c32_bf16']:6.2f}% ratio "
            f"{r['ratio_c32bf16']:.3f}{c32}")
    log({k: v for k, v in res.items() if k not in ("rows", "variants")})


def cmd_compare(a):
    t0, t1 = a.tags
    r0 = {r["image"]: r for r in judge_rows(t0) if r["variant"] == "normal"}
    r1 = {r["image"]: r for r in judge_rows(t1) if r["variant"] == "normal"}
    both = sorted(set(r0) & set(r1))
    rows = []
    import torch
    for im in both:
        x0 = OUT / "t_t7" / "latents" / f"{im}{t0}.pt"
        x1 = OUT / "t_t7" / "latents" / f"{im}{t1}.pt"
        d = rel_l2(torch.load(x1, weights_only=True)["latent"], torch.load(x0, weights_only=True)["latent"])
        rows.append({"image": im, "ratio_c16_" + (t0 or "default"): r0[im]["ratio_c16"],
                     "ratio_c16_" + t1: r1[im]["ratio_c16"], "ratio_change": r1[im]["ratio_c16"] / r0[im]["ratio_c16"],
                     "latent_rel_between": d})
        log(rows[-1])
    res = {"tags": [t0, t1], "rows": rows,
           "geomean_" + (t0 or "default"): geomean([r0[i]["ratio_c16"] for i in both]),
           "geomean_" + t1: geomean([r1[i]["ratio_c16"] for i in both])}
    write_json(R / f"compare{t0}{t1}.json", res)
    log({k: v for k, v in res.items() if k != "rows"})


def cmd_summary(a):
    """판정 요약 하나(a.out): 기본 구성 이미지들, fused 이미지들, 변이(swap), 기본 대 fused 견줌, 조건 텐서 표."""
    def block(tag, normal=True):
        rows = [r for r in judge_rows(tag) if (r["variant"] == "normal") == normal]
        out = {"rows": rows}
        if rows:
            out.update(n=len(rows), ratio_c16_geomean=geomean([r["ratio_c16"] for r in rows]),
                       ratio_c32bf16_geomean=geomean([r["ratio_c32bf16"] for r in rows]),
                       all_finite=all(r["finite"] for r in rows))
            m3 = [r["c32_trn2_dit_ratio_c16"] for r in rows if r["c32_trn2_dit_ratio_c16"] is not None]
            if m3:
                out["c32_trn2_dit_ratio_c16_geomean"] = geomean(m3)
            if normal:
                out["pass"] = out["ratio_c16_geomean"] <= 1.15 and out["all_finite"]
        return out
    res = {"criterion": "Trn2 full (C_trn + Trn2 DiT) vs (a) C32+FP32 DiT, divided by (c) C16+BF16 DiT vs (a); "
                        "geomean <= 1.15 and finite",
           "default": block(""), "fused": block("_fused"), "swap_variant": block("_swap", normal=False)}
    d = {r["image"]: r for r in res["default"]["rows"]}
    f = {r["image"]: r for r in res["fused"]["rows"]}
    res["fused_vs_default"] = [{"image": im, "ratio_c16_default": d[im]["ratio_c16"],
                                "ratio_c16_fused": f[im]["ratio_c16"], "change": f[im]["ratio_c16"] / d[im]["ratio_c16"]}
                               for im in sorted(set(d) & set(f))]
    for kind in ("ctrn", "ctrn_fused"):
        cf = R / f"cond_{kind}.json"
        if cf.exists():
            c = json.load(open(cf))
            res[f"cond_{kind}"] = {"tokens_same": all(t["same"] for t in c["tokens"].values()), "rows": c["rows"],
                                   "runner": c["runner"]}
    write_json(a.out, res)
    log({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rows"})
         for k, v in res.items() if not k.startswith("cond_") and k != "fused_vs_default"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["cond", "gen", "judge", "compare", "summary"])
    p.add_argument("--out", default=os.path.expanduser("~/nkidnn/out/te/t7/judge.json"))
    p.add_argument("--kind", default="ctrn")
    p.add_argument("--proj-norm", default="compiler", choices=("compiler", "fused"))
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--images", nargs="*", default=[])
    p.add_argument("--buckets", type=int, default=128)
    p.add_argument("--tag", default="")
    p.add_argument("--tags", nargs=2, default=None)
    p.add_argument("--swap", default=None, help="gen: 조건에 이 프롬프트의 C_trn을 넣는다(변이)")
    a = p.parse_args()
    {"cond": cmd_cond, "gen": cmd_gen, "judge": cmd_judge, "compare": cmd_compare, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
