"""M-T3: MOSS-Image 이미지를 Trn2에서 끝까지 생성하고(DiT만 Trn2, 조건은 GPU 기준의 C32) GPU 기준과 대조한다.

샘플러는 moss_image.sample_euler_cfg와 같은 계산이다(Euler 50스텝, shift 5, CFG 3, 비조건은 블록 22를 건너뜀, latent는
float32): 스텝마다 조건(42블록)과 비조건(41블록) 통과를 MultiCoreDiT.run_each로 서로 다른 장치에서 같이 내고
v = u + g·(c − u), x <- x + (σ_{i+1} − σ_i)·v. 잡음은 기준의 noise.pt.

명령(Trn2 인스턴스. corerun.sh 1-2 안에서: NEURON_RT_VISIBLE_CORES=1-2 -> neuron:0 = 논리 코어 1(die 1),
neuron:1 = 논리 코어 2(die 0)):

  gen   --images <id ...> [--buckets 128] [--traj <id ...>] [--power <id ...>] [--variant normal|no_skip] [--tag T]
        이미지마다 생성하고 판정한다: 최종 latent의 GPU FP32((가) fp32_c32) 대비 상대 L2, 같은 값의 GPU BF16((나)
        bf16_c32)에 대한 비율, Trn2 대 GPU BF16. 스텝 시간(첫 스텝, 중앙값, 마지막 10스텝 평균)과 호스트 부하 평균.
        --traj의 이미지는 스텝마다 DiT 입력 latent를 GPU FP32 궤적(traj_fp32_c32.pt)과 대조한다. --power의 이미지는
        생성 중에 power_probe.py로 die 전력·스로틀·온도를 기록한다. --variant no_skip은 비조건 통과에서 블록 22를
        건너뛰지 않는 틀린 샘플러(변이). --guidance, --shift로 샘플러 값을 바꿀 수 있다. 정상 구성(normal, 3, 5)이
        아니면 태그가 자동으로 붙어 정상 기록을 덮어쓰지 않는다. 결과 json은 이미지마다 m_t3/img/<id><tag>.json,
        최종 latent는 m_t3/latents/<id><tag>.pt.
  judge [--tag T] [--expect N] [--save-baseline] [--allow-no-baseline] [--force]
        m_t3/img/<id><tag>.json의 판정: 장수(n == N, 태그 없으면 24), 유한, 비율 기하평균 <= 1.15, 이미지마다 기준
        기록(moss_gen_baseline.json) 대비 비율 <= 1.15 x 기준과 같은 코드면 최종 latent sha256 동일. 기준이 없으면 실패.
  same  --images <id> --tags a b   두 생성의 최종 latent가 바이트 동일한지(결정성).

기준 자료: ~/nkidnn/out/moss/ref/img/<id>/{noise.pt, fp32_c32.pt, bf16_c32.pt, traj_fp32_c32.pt(일부)},
cond/c32/<prompt>.pt(로컬 out/moss_ref에서 올린 것).
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_trn2_common as mc  # noqa: E402

import torch  # noqa: E402

R = mc.OUT / "m_t3"
NEG = "neg_empty"
PROBE = os.path.expanduser("~/nkidnn/remote/power_probe.py")
# LNC 2: 논리 코어 1 = 물리 코어 6, 7(die 1), 논리 코어 2 = 물리 코어 2, 3(die 0) (CLAUDE.md "전력 예산과 코어 배치")
PHYS = {"logical1": (6, 7), "logical2": (2, 3)}


def _load(path, key=None):
    o = torch.load(path, map_location="cpu", weights_only=True)
    return o[key] if key else o


def ref_paths(image):
    d = mc.REF / "img" / image
    return {"noise": d / "noise.pt", "fp32": d / "fp32_c32.pt", "bf16": d / "bf16_c32.pt", "traj": d / "traj_fp32_c32.pt"}


def make_multi(buckets, size_limit_gb=None):
    import torch_neuronx  # noqa: F401

    from nkidnn.models.multicore import MultiCoreDiT
    from nkidnn.models.specs.moss_wiring import moss_runner

    def make_runner():
        # size_limit_gb: 계획기의 컴파일 크기 한도(None이면 기본값). 낮추면 결합 블록 대신 stages + head 묶음으로 간다
        return moss_runner(mc.make_wiring("fp32", constants="shared", buckets=buckets or None),
                           size_limit_gb=size_limit_gb)
    devs = [torch.device("neuron:0"), torch.device("neuron:1")]
    t0 = time.time()
    multi = MultiCoreDiT(make_runner, devs, dtype=torch.float32)
    mc.log(f"two runners on {devs} in {time.time() - t0:.1f}s")
    return multi


def loadavg():
    with open("/proc/loadavg") as f:
        return [float(v) for v in f.read().split()[:3]]


def generate(multi, noise, c_emb, u_emb, steps=50, guidance=3.0, shift=5.0, uncond_skip=(22,), on_input=None):
    """moss_image.sample_euler_cfg와 같은 계산을 두 장치로. -> (최종 latent [1, C, H, W] float32, 스텝 시간 ms 목록,
    텍스트 경로 시간 s)."""
    from nkidnn.models import moss_image as mi
    timesteps, sigmas = mi.moss_schedule(steps, shift)
    t0 = time.perf_counter()
    kv_c, kv_u = multi.prepare_context_each([c_emb, u_emb])
    text_s = time.perf_counter() - t0
    x = noise.to(torch.float32)
    opts_u = {"skip_blocks": tuple(uncond_skip)} if uncond_skip else {}
    times = []
    for i, t in enumerate(timesteps):
        if on_input is not None:
            on_input(i, x)
        t0 = time.perf_counter()
        c, u = multi.run_each([(x, t.reshape(1), kv_c, {}), (x, t.reshape(1), kv_u, opts_u)])
        pred = c.float()
        u = u.float()
        pred = u + guidance * (pred - u)
        x = x.to(torch.float32) + (sigmas[i + 1] - sigmas[i]) * pred
        times.append((time.perf_counter() - t0) * 1000)
    return x, times, text_s


def _power_summary(path):
    """power_probe 기록 요약: die별 util_bips, 생성에 쓴 물리 코어의 스로틀 평균값(x/255), 온도."""
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    if not rows:
        return {"samples": 0}
    out = {"samples": len(rows), "seconds": rows[-1]["t"] - rows[0]["t"]}

    def per_index(vectors, fn):
        """길이가 다른 행(센서를 못 읽은 때)은 가장 흔한 길이의 행만 쓴다."""
        vectors = [v for v in vectors if isinstance(v, list) and v]
        if not vectors:
            return None
        n = statistics.mode(len(v) for v in vectors)
        vectors = [v for v in vectors if len(v) == n]
        return [fn([v[k] for v in vectors]) for k in range(n)]

    def thr_vals(part, phys):
        vals = []
        for r in part:
            thr = r.get("throttle") or []
            for p in phys:
                if p < len(thr) and isinstance(thr[p], list):
                    vals.append(thr[p][1])          # [entries, mean, max, min]의 mean(x/255)
        return vals
    temps = [r.get("temp_c") for r in rows]
    bips = [r.get("die_bips") for r in rows]
    out["temp_max"] = per_index(temps, max)
    out["temp_median"] = per_index(temps, statistics.median)
    out["die_bips_median"] = per_index(bips, statistics.median)
    out["die_bips_max"] = per_index(bips, max)
    for name, phys in PHYS.items():
        vals = thr_vals(rows, phys)
        if vals:
            out[f"throttle_{name}"] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    # 시간 구간별(10초) 온도·스로틀·die 전력 흐름
    seg = []
    for k in range(0, int(out["seconds"]) + 1, 10):
        part = [r for r in rows if k <= r["t"] - rows[0]["t"] < k + 10]
        if not part:
            continue
        t1, t2 = thr_vals(part, PHYS["logical1"]), thr_vals(part, PHYS["logical2"])
        seg.append({"t0": k, "temp_max": per_index([r.get("temp_c") for r in part], max),
                    "throttle_l1": statistics.median(t1) if t1 else None,
                    "throttle_l2": statistics.median(t2) if t2 else None,
                    "die_bips": per_index([r.get("die_bips") for r in part], statistics.median)})
    out["by_10s"] = seg
    return out


def gen_tag(a):
    """정상 구성(variant normal, guidance 3, shift 5)이 아니면 태그 없는 정상 기록을 덮어쓰지 않게 태그를 붙인다."""
    nonstd = a.variant != "normal" or a.guidance != 3.0 or a.shift != 5.0
    if nonstd and not a.tag:
        parts = ([a.variant] if a.variant != "normal" else []) + \
                ([f"cfg{a.guidance:g}"] if a.guidance != 3.0 else []) + ([f"shift{a.shift:g}"] if a.shift != 5.0 else [])
        a.tag = "_" + "_".join(parts)
        mc.log(f"non-standard sampler: results go to tag {a.tag}")
    return a.tag


def _schedule_summary(multi):
    """장치마다 실행기가 고른 칸과 head 묶음(일정 키별). 큰 길이에서 어느 칸으로 돌았는지 기록에 남긴다."""
    out = []
    for r in multi.runners:
        for k in sorted(r._schedules):
            rows = {}
            for i, s in enumerate(r._schedules[k]):
                key = f"{s.rung}/G{','.join(str(g.head_groups) for g in s.segments if g.kind != 'compiler')}"
                rows.setdefault(key, []).append(i)
            out.append({"key": list(k), "rungs": rows})
    return out


def cmd_gen(a):
    gen_tag(a)
    multi = make_multi(tuple(a.bucket_list) if a.bucket_list else a.buckets, a.size_limit)
    w = multi.runners[0].wiring
    u_emb = mc.load_cond("c32", NEG)[0][None]
    (R / "latents").mkdir(parents=True, exist_ok=True)
    (R / "img").mkdir(parents=True, exist_ok=True)
    skip = () if a.variant == "no_skip" else (22,)
    for image in a.images:
        p = ref_paths(image)
        noise = _load(p["noise"], "noise")
        f32 = _load(p["fp32"], "latent")
        b16 = _load(p["bf16"], "latent")
        pid = image.split("_")[0]
        c_emb = mc.load_cond("c32", pid)[0][None]
        L = int(c_emb.shape[1])
        traj, rows = None, []
        if image in (a.traj or []):
            traj = _load(p["traj"])

            def on_input(i, x, traj=traj, rows=rows):
                rows.append({"step": i, "rel_l2": mc.rel_l2(x, traj["x"][i])})
        else:
            on_input = None
        probe = None
        if image in (a.power or []):
            ppath = R / f"power_{image}{a.tag}.jsonl"
            now = time.time()
            probe = subprocess.Popen(["python3", PROBE, "--t0", str(now), "--until", str(now + 600), "--out", str(ppath)])
        la0 = loadavg()
        t0 = time.time()
        x, times, text_s = generate(multi, noise, c_emb, u_emb, guidance=a.guidance, shift=a.shift, uncond_skip=skip,
                                    on_input=on_input)
        wall = time.time() - t0
        la1 = loadavg()
        if probe is not None:
            probe.terminate()
            probe.wait()
        finite = bool(torch.isfinite(x).all())
        e_trn, e_bf = mc.rel_l2(x, f32), mc.rel_l2(b16, f32)
        rec = {"image": image, "L": L, "bucket": w.text_bucket(L).length, "variant": a.variant,
               "guidance": a.guidance, "shift": a.shift, "constants": "shared", "residual": w.residual,
               "buckets": a.bucket_list or a.buckets, "latent_sha256": mc.tensor_sha256(x),
               "trn2_vs_fp32": e_trn, "gpu_bf16_vs_fp32": e_bf, "ratio": e_trn / e_bf,
               "trn2_vs_gpu_bf16": mc.rel_l2(x, b16), "finite": finite,
               "steps": len(times), "step_ms_first": times[0], "step_ms_median": statistics.median(times),
               "step_ms_last10_mean": sum(times[-10:]) / 10, "step_ms_all": [round(v, 2) for v in times],
               "text_path_s": text_s, "wall_s": wall, "loadavg_before": la0, "loadavg_after": la1,
               "run": "corerun.sh 1-2 (normal lock, not --perf: the chip is shared)",
               "size_limit_gb": a.size_limit, "schedules": _schedule_summary(multi),
               "kernel_files": mc.kernel_files_hash()}
        if traj is not None:
            rows.append({"step": "final", "rel_l2": e_trn})
            rec["traj"] = rows
        if probe is not None:
            try:
                rec["power"] = _power_summary(ppath)
            except Exception as e:  # noqa: BLE001 (요약이 실패해도 생성 결과는 남긴다. 원자료는 jsonl)
                rec["power"] = {"error": f"{type(e).__name__}: {e}", "raw": str(ppath)}
        torch.save({"latent": x, "image": image, "variant": a.variant, "tag": a.tag}, R / "latents" / f"{image}{a.tag}.pt")
        mc.write_json(R / "img" / f"{image}{a.tag}.json", rec)
        mc.log({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                if k not in ("step_ms_all", "traj", "power", "kernel_files")})
        if not finite:
            mc.log(f"{image}: non-finite latent")
    multi.close()


GEN_BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moss_gen_baseline.json")
REL_TOL = 1.15


def gen_key(r):
    """이미지별 기준 기록의 키: 이미지, 상수 규칙, 잔차 dtype, 버킷. 샘플러 값(guidance, shift)은 키에 넣지 않는다(틀린
    샘플러가 상대 판정에서 걸려야 한다)."""
    b = r.get("buckets", 128)
    b = "-".join(map(str, b)) if isinstance(b, (list, tuple)) else str(b)
    return f"{r['image']}|{r.get('constants', 'shared')}|{r.get('residual', 'fp32')}|b{b}"


def load_gen_baseline(path=None):
    p = path or GEN_BASELINE
    if not os.path.exists(p):
        return {"images": {}}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def cmd_judge(a):
    """이미지 기록(img/<image><tag>.json)의 판정: 장수(n == --expect), 모두 유한, 비율 기하평균 <= 1.15, 이미지마다 기준
    기록(moss_gen_baseline.json) 대비 비율 <= 1.15 x 기준, 같은 코드면 최종 latent sha256 동일. 기준이 없는 이미지는
    실패(--allow-no-baseline이면 상대 판정 없이 둔다). --save-baseline: 판정을 통과할 때만 쓴다(코드가 바뀐 재기록은
    예전 기준 대비 1.15배 이하, 넘으면 --force)."""
    import glob
    recs = []
    for f in sorted(glob.glob(str(R / "img" / f"*{a.tag}.json"))):
        r = json.load(open(f, encoding="utf-8"))
        if os.path.basename(f) != f"{r['image']}{a.tag}.json":
            continue                     # 태그가 정확히 같은 기록만(태그 없는 판정에 반복·변이 기록이 섞이지 않게)
        recs.append(r)
    expect = a.expect if a.expect is not None else (24 if a.tag == "" else len(recs))
    if not recs:
        raise SystemExit("no records")
    base = load_gen_baseline(a.baseline)
    rows = []
    for r in recs:
        lat = _load(R / "latents" / f"{r['image']}{a.tag}.pt", "latent")
        sha = mc.tensor_sha256(lat)
        b = base["images"].get(gen_key(r))
        row = {k: r.get(k) for k in ("image", "L", "bucket", "trn2_vs_fp32", "gpu_bf16_vs_fp32", "ratio",
                                     "trn2_vs_gpu_bf16", "finite", "step_ms_first", "step_ms_median",
                                     "step_ms_last10_mean", "loadavg_before", "guidance", "shift", "variant")}
        row.update(key=gen_key(r), latent_sha256=sha, code_hash=r.get("kernel_files"),
                   sha_matches_record=r.get("latent_sha256") in (None, sha))
        if b is None:
            row.update(base_ratio=None, ratio_vs_base=None, pass_rel=None, bytes_equal=None, no_baseline=True)
        else:
            row.update(base_ratio=b["ratio"], ratio_vs_base=r["ratio"] / b["ratio"], no_baseline=False,
                       pass_rel=r["ratio"] <= REL_TOL * b["ratio"],
                       bytes_equal=(sha == b["sha256"]) if b.get("code_hash") == r.get("kernel_files") else None)
        row["pass"] = bool(r["finite"] and row["sha_matches_record"] and row["pass_rel"] is not False
                           and row["bytes_equal"] is not False and (not row["no_baseline"] or a.allow_no_baseline))
        rows.append(row)
    ratios = [r["ratio"] for r in recs]
    gm = math.exp(sum(math.log(v) for v in ratios) / len(ratios))
    rel_checked = sum(r["pass_rel"] is not None for r in rows)
    ok = (len(recs) == expect and gm <= 1.15 and all(r["pass"] for r in rows)
          and (rel_checked > 0 or a.allow_no_baseline))
    res = {"tag": a.tag, "n": len(recs), "expect": expect, "ratio_geomean": gm, "ratio_min": min(ratios),
           "ratio_max": max(ratios), "all_finite": all(r["finite"] for r in recs), "pass": ok,
           "rel_checked": rel_checked, "bytes_checked": sum(r["bytes_equal"] is not None for r in rows),
           "no_baseline": [r["image"] for r in rows if r["no_baseline"]],
           "failed": [r["image"] for r in rows if not r["pass"]],
           "over_1": [r["image"] for r in recs if r["ratio"] > 1.0],
           "gpu_bf16_geomean": math.exp(sum(math.log(r["gpu_bf16_vs_fp32"]) for r in recs) / len(recs)),
           "trn2_geomean": math.exp(sum(math.log(r["trn2_vs_fp32"]) for r in recs) / len(recs)),
           "step_ms_median_of_medians": statistics.median(r["step_ms_median"] for r in recs), "rows": rows}
    if a.save_baseline:
        res["baseline_written"], res["baseline_refused"] = save_gen_baseline(rows, base, a, ok)
    mc.write_json(R / f"judge{a.tag}.json", res)
    for r in rows:
        vb = "-" if r["ratio_vs_base"] is None else f"{r['ratio_vs_base']:.3f}"
        mc.log(f"{r['image']:24s} L={r['L']:5d} b={r['bucket']:5d} trn2 {100 * r['trn2_vs_fp32']:6.2f}% "
               f"bf16 {100 * r['gpu_bf16_vs_fp32']:6.2f}% ratio {r['ratio']:.3f} vs_base {vb} bytes {r['bytes_equal']} "
               f"step {r['step_ms_median']:.1f} ms")
    mc.log({k: v for k, v in res.items() if k != "rows"})
    if not ok:
        raise SystemExit(1)


def save_gen_baseline(rows, base, a, judged_ok):
    """이미지별 기준 기록을 쓴다(판정을 통과하고 가드를 지날 때만). -> (썼는가, 거부 이유 목록)."""
    why, forced = [], False
    if not judged_ok:
        why.append("judgement failed")
    for r in rows:
        old = base["images"].get(r["key"])
        if r["no_baseline"] and not a.allow_no_baseline:
            why.append(f"{r['image']}: no baseline (first record needs --allow-no-baseline)")
        if old is not None and old.get("code_hash") != r["code_hash"] and r["ratio"] / old["ratio"] > REL_TOL:
            if a.force:
                forced = True
            else:
                why.append(f"{r['image']}: ratio {r['ratio']:.4f} > {REL_TOL} x previous {old['ratio']:.4f} (--force)")
    if why:
        mc.log("generation baseline NOT written:", why[:8])
        return False, why
    p = a.baseline or GEN_BASELINE
    base["about"] = ("MOSS-Image 이미지 생성(moss_trn2_generate.py)의 이미지별 기준 기록. 키: 이미지|상수 규칙|잔차 dtype|버킷. "
                     "ratio = Trn2 최종 latent의 GPU FP32 대비 차이 / GPU BF16의 같은 값, sha256은 최종 latent, code_hash는 "
                     "생성한 코드. judge: 비율 <= 1.15 x 기준, 같은 코드면 sha256 동일, 기준이 없으면 실패.")
    for r in rows:
        old = base["images"].get(r["key"])
        rec = {"ratio": r["ratio"], "sha256": r["latent_sha256"], "code_hash": r["code_hash"],
               "guidance": r["guidance"], "shift": r["shift"]}
        if old is not None and old.get("code_hash") != r["code_hash"]:
            rec["prev"] = {"ratio": old["ratio"], "code_hash": old.get("code_hash"), "sha256": old.get("sha256")}
            rec["ratio_vs_prev"] = r["ratio"] / old["ratio"]
        if forced:
            rec["forced"] = True
        base["images"][r["key"]] = rec
    base["images"] = dict(sorted(base["images"].items()))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(base, f, indent=1, ensure_ascii=False)
        f.write("\n")
    mc.log(f"generation baseline: {len(rows)} images written to {p}" + (" (forced)" if forced else ""))
    return True, []


COARSE = (128, 512, 1024, 2048, 4096)


def pass_tflop(text_len, hw=4096, blocks=42, D=3072, H=8192, lat=128):
    """조건 통과 하나의 행렬곱 TFLOP(구조에서 계산): 블록마다 토큰당 2(4D² + 3DH) + 어텐션 4D·N², 앞뒤 단계."""
    N = hw + text_len
    return (blocks * (N * 2 * (4 * D * D + 3 * D * H) + 4 * D * N * N) + 2 * 2 * lat * D * hw) / 1e12


def cmd_policy(a):
    """버킷 정책 판단 자료: 텍스트 길이마다 128 배수 버킷의 CFG 스텝 시간(이 실행의 실측 중앙값, 두 seed의 중앙값)과
    굵은 버킷 목록 COARSE(꼬리 = 버킷 - 아래 버킷)이면 얼마나 느려지는지(조건 통과 FLOP 비와 토큰 비로 추정. 굵은 버킷
    길이가 128 배수 실측에 있으면 그 실측도). 스텝은 조건(42블록, 4096 + Lb)과 비조건(41블록, 4096 + 128)을 두 코어에서
    같이 내므로 조건 통과가 정한다."""
    import glob
    recs = []
    for f in sorted(glob.glob(str(R / "img" / "*.json"))):
        r = json.load(open(f))
        if os.path.basename(f) == f"{r['image']}.json" and r.get("variant", "normal") == "normal":
            recs.append(r)                  # 태그 붙은 파일(반복, 변이)은 뺀다
    by_b = {}
    for r in recs:
        by_b.setdefault(r["bucket"], []).append(r["step_ms_median"])
    meas = {b: statistics.median(v) for b, v in by_b.items()}
    rows = []
    for L in sorted({r["L"] for r in recs}):
        fine = -(-L // 128) * 128
        coarse = next(c for c in COARSE if c >= L)
        f_fine, f_coarse = pass_tflop(fine), pass_tflop(coarse)
        row = {"L": L, "bucket_128": fine, "step_ms_128": meas.get(fine), "bucket_coarse": coarse,
               "coarse_tail": coarse - max([c for c in COARSE if c < coarse], default=0),
               "tflop_ratio": f_coarse / f_fine, "token_ratio": (4096 + coarse) / (4096 + fine),
               "step_ms_coarse_est": None if meas.get(fine) is None else meas[fine] * f_coarse / f_fine,
               "step_ms_coarse_measured": meas.get(coarse)}
        rows.append(row)
        mc.log(row)
    mc.write_json(R / "bucket_policy.json", {"measured_step_ms_by_bucket": meas, "coarse": COARSE, "rows": rows,
                                            "note": "CFG step median, corerun.sh 1-2 normal lock, shared chip"})


def cmd_record(a):
    """다른 곳에서 만든 최종 latent 파일(--file, 텐서 또는 {"latent": 텐서})을 이미지 기록으로 만든다(판정만 다시 할 때:
    예: 리뷰어가 다른 샘플러 값으로 만든 latent). img/<image><tag>.json과 latents/<image><tag>.pt를 쓴다. 생성 코드를
    모르므로 code_hash가 없어 judge의 바이트 대조는 건너뛴다(상대 판정은 한다)."""
    if not a.tag:
        raise SystemExit("record needs --tag (do not overwrite the untagged generation records)")
    image = a.images[0]
    o = torch.load(os.path.expanduser(a.file), map_location="cpu", weights_only=True)
    x = (o["latent"] if isinstance(o, dict) else o).float()
    p = ref_paths(image)
    f32, b16 = _load(p["fp32"], "latent"), _load(p["bf16"], "latent")
    e_trn, e_bf = mc.rel_l2(x, f32), mc.rel_l2(b16, f32)
    L = int(mc.load_cond("c32", image.split("_")[0])[0].shape[0])
    rec = {"image": image, "L": L, "bucket": -(-L // 128) * 128, "variant": "external", "source": str(a.file),
           "guidance": a.guidance, "shift": a.shift, "constants": "shared", "residual": "fp32", "buckets": a.buckets,
           "latent_sha256": mc.tensor_sha256(x), "trn2_vs_fp32": e_trn, "gpu_bf16_vs_fp32": e_bf, "ratio": e_trn / e_bf,
           "trn2_vs_gpu_bf16": mc.rel_l2(x, b16), "finite": bool(torch.isfinite(x).all()), "steps": None,
           "step_ms_first": float("nan"), "step_ms_median": float("nan"), "step_ms_last10_mean": float("nan"),
           "loadavg_before": None, "kernel_files": None}
    (R / "latents").mkdir(parents=True, exist_ok=True)
    (R / "img").mkdir(parents=True, exist_ok=True)
    torch.save({"latent": x, "image": image, "variant": "external", "tag": a.tag}, R / "latents" / f"{image}{a.tag}.pt")
    mc.write_json(R / "img" / f"{image}{a.tag}.json", rec)
    mc.log({k: rec[k] for k in ("image", "ratio", "trn2_vs_fp32", "gpu_bf16_vs_fp32", "source")})


def cmd_same(a):
    x = _load(R / "latents" / f"{a.images[0]}{a.tags[0]}.pt", "latent")
    y = _load(R / "latents" / f"{a.images[0]}{a.tags[1]}.pt", "latent")
    res = {"image": a.images[0], "tags": a.tags, "identical": bool(torch.equal(x, y)), "rel_l2": mc.rel_l2(x, y)}
    mc.write_json(R / f"same_{a.images[0]}.json", res)
    mc.log(res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "judge", "same", "policy", "record"])
    p.add_argument("--file", default=None, help="record: 판정만 다시 할 최종 latent 파일")
    p.add_argument("--images", nargs="*", default=[])
    p.add_argument("--buckets", type=int, default=128, help="텍스트 버킷 단위(0이면 정확한 길이)")
    p.add_argument("--bucket-list", nargs="*", type=int, default=None,
                   help="버킷 길이 목록(주면 --buckets 대신. 꼬리 = 그 버킷 - 바로 아래 버킷)")
    p.add_argument("--traj", nargs="*", default=[])
    p.add_argument("--power", nargs="*", default=[])
    p.add_argument("--variant", default="normal", choices=["normal", "no_skip"])
    p.add_argument("--guidance", type=float, default=3.0, help="gen: CFG 배수(3이 아니면 태그가 붙는다)")
    p.add_argument("--shift", type=float, default=5.0, help="gen: 스케줄 shift(5가 아니면 태그가 붙는다)")
    p.add_argument("--expect", type=int, default=None, help="judge: 기대 장수(태그 없으면 24)")
    p.add_argument("--baseline", default=None, help="judge: 이미지별 기준 기록(기본 이 스크립트 옆 moss_gen_baseline.json)")
    p.add_argument("--save-baseline", action="store_true", help="judge: 판정을 통과하면 기준 기록에 쓴다")
    p.add_argument("--allow-no-baseline", action="store_true", help="judge: 기준이 없는 이미지를 실패로 하지 않는다(처음 기록)")
    p.add_argument("--force", action="store_true", help="judge --save-baseline: 코드가 바뀐 재기록에서 1.15배를 넘어도 쓴다")
    p.add_argument("--tag", default="")
    p.add_argument("--tags", nargs=2, default=None)
    p.add_argument("--outdir", default="m_t3", help="결과 폴더(~/nkidnn/out/moss/<outdir>)")
    p.add_argument("--size-limit", type=float, default=None,
                   help="gen: 계획기의 컴파일 크기 한도 GB(낮추면 결합 블록 대신 stages + head 묶음. 1456² 이상에서 쓴다)")
    a = p.parse_args()
    global R
    R = mc.OUT / a.outdir
    {"gen": cmd_gen, "judge": cmd_judge, "same": cmd_same, "policy": cmd_policy, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
