"""T-T5a: 실행기의 결과 캐시 확인과 호스트 임베딩 올리기의 시간 분해. 인스턴스에서 잠금 래퍼로 부른다.

    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/te/remote/te_t5a.py [--warm neg_empty] [--ids p062,p512,p4096]

cache  실행기를 cache_size=2, warm_ids=[기본 부정 프롬프트]로 올린다.
       - 적재 때 만든 부정 프롬프트 결과가 첫 호출부터 적중하는지, 그 시간(5번 중앙값)
       - 프롬프트마다(버킷 커널을 먼저 적재한 뒤) 캐시를 끈 호출, 첫 호출(계산해 넣음), 적중 호출(5번 중앙값)의
         호스트 시간, 적중 출력과 첫 출력 == 새로 계산한 출력(바이트)
       - 크기 2를 넘겨 넣으면 가장 오래된 것이 밀려나는지(고정한 부정 프롬프트는 남는지)
       - cache_size = 0으로 바꾼 경로가 같은 출력을 내고 캐시가 늘지 않는지
       - 오염(contam과 같은 검사)
contam (--mode contam, cache_size=4, warm_ids 없음. 고치기 전 실행기에서도 돈다: 변이 RED)
       - 돌려받은 텐서를 네 경로로 고친 뒤(torch 제자리 add_, .data.mul_(0), int16 뷰의 numpy 쓰기,
         torch.from_numpy(int16 뷰 numpy).zero_()) 다음 호출이 원래 값과 바이트 단위로 같은지. 첫 계산 출력을 고친
         경우와 적중 출력을 고친 경우 둘 다.
       - 커널 객체 키: 출력이 다른 두 gdn_kernel 감싸개(A: 그대로, B: × 0.5)를 번갈아 만들고 지우며 부를 때 B의
         결과가 B로 새로 계산한 값과 같은지(id 재사용으로 A의 결과가 적중하면 안 된다).
       결과: TE_OUT/t5a_contam<tag>.json
proj   (--mode proj, 실행기 없이) 무작위 입력으로 층 입력 RMSNorm + 투영 두 경로를 대조한다: attn_front_fm
       (x_norm="rms", v만, 특징 우선)과 컴파일러 경로 RMSNorm + gemm_fm. 둘 다 CPU fp32 기준과의 상대 L2,
       서로의 차이, 호출 시간(동기화, 호스트). D 4096, F 12352(GDN)·10240(attention), 토큰 512·4096.
embed  forward의 "embed+upload(host)" 단계를 나눠 잰다: 토큰 행 꺼내기(예전: table[ids], 지금: 실행기의 gather_rows,
       버킷 버퍼에 한 스레드 index_select), 장치로 올리기, 전치·fp32 변환(컴파일러 경로), 단계 전체(예전과 지금, 결과가 바이트 단위로
       같은지). 버킷 128, 512, 4096. 각 7번의 중앙값(ms).
결과: TE_OUT/t5a.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from nkidnn.models import qwen35_text as qt  # noqa: E402
from nkidnn.models import te_runner as tr  # noqa: E402

MODEL = Path(os.path.expanduser(os.environ.get("TE_MODEL", "~/models/moss_image")))
OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))


def log(*a):
    print(*a, flush=True)


def timed(fn):
    t0 = time.perf_counter()
    r = fn()
    return r, (time.perf_counter() - t0) * 1e3


def med_ms(fn, n):
    """fn을 n번 불러 마지막 결과와 시간 중앙값(ms)."""
    ts, r = [], None
    for _ in range(n):
        r, ms = timed(fn)
        ts.append(ms)
    return r, round(statistics.median(ts), 3)


def cache_check(runner, prompts, warm_id, ids_list, n=5):
    res = {"warm_seconds": round(runner.warm_seconds, 1), "rows": []}
    neg = prompts[warm_id]["ids"]
    h0 = runner.cache_hits
    out, ms = med_ms(lambda: runner.forward(neg), n)
    fresh = runner.forward(neg, use_cache=False)
    res["warm"] = {"id": warm_id, "L": len(neg), "hit_ms_median": ms, "hit": runner.cache_hits == h0 + n,
                   "bitwise_equal_fresh": bool(torch.equal(out, fresh))}
    log(f"warm {warm_id}: hit {ms:.3f} ms (median of {n}), hit {res['warm']['hit']}, "
        f"equal {res['warm']['bitwise_equal_fresh']}")
    for pid in ids_list:
        ids = prompts[pid]["ids"]
        runner.forward(ids, use_cache=False)                   # 버킷의 커널 적재(첫 호출)를 미리
        fresh, ms_fresh = med_ms(lambda: runner.forward(ids, use_cache=False), 3)
        miss, ms_miss = timed(lambda: runner.forward(ids))
        hit, ms_hit = med_ms(lambda: runner.forward(ids), n)
        row = {"id": pid, "L": len(ids), "fresh_ms_median": ms_fresh, "miss_ms": round(ms_miss, 2),
               "hit_ms_median": ms_hit, "hit_equal_fresh": bool(torch.equal(hit, fresh)),
               "miss_equal_fresh": bool(torch.equal(miss, fresh))}
        res["rows"].append(row)
        log(f"{pid} L {len(ids)}: fresh {ms_fresh:.1f} ms, miss {ms_miss:.1f} ms, hit {ms_hit:.3f} ms, "
            f"hit == fresh {row['hit_equal_fresh']}, miss == fresh {row['miss_equal_fresh']}")
    # 크기 2: 위에서 3개를 넣었으므로 첫 프롬프트는 밀려났어야 하고 부정 프롬프트(고정)는 남아 있어야 한다
    h = runner.cache_hits
    runner.forward(prompts[ids_list[0]]["ids"])
    evicted = runner.cache_hits == h
    h = runner.cache_hits
    runner.forward(neg)
    res["eviction"] = {"oldest_evicted": evicted, "pinned_kept": runner.cache_hits == h + 1,
                       "entries": len(runner._cache)}
    log(f"eviction: {res['eviction']}")
    res["contamination"] = contamination(runner, prompts, ids_list[0])
    # 캐시를 끈 경로
    runner.cache_size = 0
    runner.clear_cache()
    ids = prompts[ids_list[-1]]["ids"]
    a = runner.forward(ids)
    b = runner.forward(ids)
    res["disabled"] = {"bitwise_equal": bool(torch.equal(a, b)), "entries": len(runner._cache),
                       "equal_to_cached_run": bool(torch.equal(a, runner.forward(ids, use_cache=False)))}
    log(f"cache off: {res['disabled']}")
    return res


# 돌려받은 텐서를 고치는 경로들(T-T6 델타 리뷰어 재현 셋과 torch 제자리 연산)
def _w_inplace(o):
    o.add_(1.0)


def _w_data(o):
    o.data.mul_(0)


def _w_numpy_view(o):
    o.view(torch.int16).numpy()[...] = 0


def _w_from_numpy(o):
    torch.from_numpy(o.view(torch.int16).numpy()).zero_()


WRITERS = [("torch_inplace_add", _w_inplace), ("data_mul_0", _w_data), ("int16_view_numpy_write", _w_numpy_view),
           ("from_numpy_zero", _w_from_numpy)]


def contamination(runner, prompts, pid):
    """고치는 경로마다: 캐시를 비우고, 첫 계산 출력을 고친 뒤 다음 호출(적중)이 원래 값과 같은지, 그 적중 출력을
    고친 뒤 다음 호출이 원래 값과 같은지. 원래 값은 캐시를 끈 계산이다."""
    ids = prompts[pid]["ids"]
    ref = runner.forward(ids, use_cache=False)
    rows = []
    for name, write in WRITERS:
        runner.clear_cache()
        first = runner.forward(ids)
        write(first)
        changed = not torch.equal(first, ref)
        h = runner.cache_hits
        second = runner.forward(ids)
        hit2 = runner.cache_hits == h + 1
        ok2 = bool(torch.equal(second, ref))
        write(second)
        h = runner.cache_hits
        third = runner.forward(ids)
        hit3 = runner.cache_hits == h + 1
        ok3 = bool(torch.equal(third, ref))
        r = {"path": name, "write_changed_output": changed, "after_first_write_equal": ok2, "second_was_hit": hit2,
             "after_hit_write_equal": ok3, "third_was_hit": hit3, "pass": ok2 and ok3}
        rows.append(r)
        log(f"contamination [{name}] {pid}: write changed output {changed}; next call == original {ok2} (hit {hit2});"
            f" after writing the hit output, next == original {ok3} (hit {hit3}) -> {'PASS' if r['pass'] else 'FAIL'}")
    return {"id": pid, "rows": rows, "pass": all(r["pass"] for r in rows)}


def kernel_ref_check(runner, prompts, pid, rounds=4):
    """gdn_kernel 감싸개 A(그대로)와 B(출력 × 0.5)를 번갈아 만들고 지운다. B로 부른 결과는 B로 새로 계산한 값과
    같아야 한다(키가 id만 쥐면 지운 A의 id를 B가 다시 받아 A의 결과가 적중할 수 있다)."""
    ids = prompts[pid]["ids"]
    orig = runner.gdn_kernel
    size = runner.cache_size
    runner.cache_size = max(size, 4)
    rows = []
    runner.clear_cache()
    try:
        for i in range(rounds):
            a = lambda *x, **kw: orig(*x, **kw)  # noqa: E731
            runner.gdn_kernel = a
            id_a = id(a)
            runner.forward(ids)
            runner.gdn_kernel = orig
            del a
            b = lambda *x, **kw: orig(*x, **kw) * 0.5  # noqa: E731
            runner.gdn_kernel = b
            h = runner.cache_hits
            ob = runner.forward(ids)
            hit = runner.cache_hits == h + 1
            fresh_b = runner.forward(ids, use_cache=False)
            ok = bool(torch.equal(ob, fresh_b))
            rows.append({"round": i, "b_reused_a_id": id(b) == id_a, "b_call_was_hit": hit, "b_equal_fresh_b": ok})
            runner.gdn_kernel = orig
            del b
    finally:
        runner.gdn_kernel = orig
        runner.cache_size = size
        runner.clear_cache()
    res = {"id": pid, "rows": rows, "pass": all(r["b_equal_fresh_b"] for r in rows)}
    log(f"kernel-object key {pid}: {rows} -> {'PASS' if res['pass'] else 'FAIL'}")
    return res


def embed_probe(runner, prompts, src_id, buckets, n=7):
    """forward의 embed+upload 단계를 나눠 잰다. old: table[ids](새 출력 텐서, 여러 스레드), new: 실행기의
    gather_rows(버킷 버퍼에 한 스레드 index_select)."""
    dev = runner.device
    table = runner.embed_table
    rows = []
    for b in buckets:
        ids = torch.as_tensor(prompts[src_id]["ids"][:b])
        ids_p = torch.cat([ids, torch.zeros(b - ids.shape[0], dtype=ids.dtype)])
        t = {k: [] for k in ("index_old", "gather_rows", "upload", "glue_embed", "step_old", "step_new")}
        glue = runner.glue("embed")

        def sync_timed(fn):
            runner._sync()
            t0 = time.perf_counter()
            r = fn()
            runner._sync()
            return r, (time.perf_counter() - t0) * 1e3
        with torch.inference_mode():
            glue(table[ids_p].to(dev))
            runner._sync()
            for _ in range(n):
                r, ms = timed(lambda: table[ids_p])
                t["index_old"].append(ms)
                buf, ms = timed(lambda: runner.gather_rows(ids_p))
                t["gather_rows"].append(ms)
                d, ms = sync_timed(lambda: buf.to(dev))
                t["upload"].append(ms)
                _, ms = sync_timed(lambda: glue(d))
                t["glue_embed"].append(ms)
                x_old, ms = sync_timed(lambda: glue(table[ids_p].to(dev)))
                t["step_old"].append(ms)

                x_new, ms = sync_timed(lambda: glue(runner.gather_rows(ids_p).to(dev)))
                t["step_new"].append(ms)
            same = bool(torch.equal(x_old.cpu(), x_new.cpu()))
        row = {"bucket": b, "rows_mib": round(b * table.shape[1] * 2 / 2 ** 20, 1), "n": n,
               "load_avg": os.getloadavg()[0], "cpus": os.cpu_count(),
               "table_shape": list(table.shape), "table_dtype": str(table.dtype), "threads": torch.get_num_threads(),
               **{k + "_ms": round(statistics.median(v), 3) for k, v in t.items()}, "new_equal_old": same}
        rows.append(row)
        log(f"embed bucket {b}: {row}")
    return rows


def proj_check(Ts=(512, 4096), Fs=(12352, 10240), D=4096, n=5):
    import torch_neuronx  # noqa: F401
    from nkidnn.kernels.attn_proj import attn_front_fm
    from nkidnn.kernels.gemm import gemm_fm
    dev = torch.device("neuron")
    gen = torch.Generator().manual_seed(5)
    rms = torch.compile(tr.glue_rms_fm, backend="neuron", fullgraph=True, dynamic=False)
    rows = []
    for F in Fs:
        w = (torch.randn(F, D, generator=gen) / 64).bfloat16()
        w_front = tr.front_tiles(w).to(dev)
        w_gemm = tr.gemm_tiles(w).to(dev)
        s1p = (1 + 0.1 * torch.randn(D, generator=gen)).float()
        for T in Ts:
            x = torch.randn(D, T, generator=gen) * 30.0
            x[7] *= 40.0                                   # 큰 특징 하나(잔차처럼)
            ref = (((x * torch.rsqrt(x.pow(2).mean(0, keepdim=True) + 1e-6)) * s1p[:, None]).bfloat16().float().t()
                   @ w.float().t()).t()                     # [F, T]
            xd, s1p_d = x.to(dev), s1p.to(dev)
            s1p_row, zero = s1p.reshape(1, -1).to(dev), torch.zeros(1, D).to(dev)

            def fused():
                o = attn_front_fm(xd, s1p_row, zero, wv_t=w_front, v_layout="feature", layout="global",
                                  x_norm="rms", eps=1e-6)
                return o[0] if isinstance(o, (list, tuple)) else o

            def comp():
                return gemm_fm(rms(xd, s1p_d, 1e-6), w_gemm, w_layout="tiles")
            with torch.inference_mode():
                outs, times = {}, {}
                for nm, fn in (("fused", fused), ("compiler", comp)):
                    outs[nm] = fn()
                    torch.neuron.synchronize()
                    ts = []
                    for _ in range(n):
                        t0 = time.perf_counter()
                        fn()
                        torch.neuron.synchronize()
                        ts.append((time.perf_counter() - t0) * 1e3)
                    times[nm] = round(min(ts), 3)
                a = outs["fused"].float().cpu()[:F]
                b = outs["compiler"].float().cpu()[:F]
            rel = lambda u, v: float((u - v).norm() / v.norm())  # noqa: E731
            row = {"F": F, "T": T, "fused_vs_ref": rel(a, ref), "compiler_vs_ref": rel(b, ref),
                   "fused_vs_compiler": rel(a, b),
                   "fused_ms": times["fused"], "compiler_ms": times["compiler"], "fused_rows": outs["fused"].shape[0]}
            rows.append(row)
            log(f"proj F {F} T {T}: {row}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("all", "proj", "contam"))
    ap.add_argument("--tag", default="", help="contam: 결과 파일 이름에 붙인다")
    ap.add_argument("--warm", default="neg_empty", help="적재 때 고정할 프롬프트(prompts.json의 id)")
    ap.add_argument("--ids", default="p062,p512,p4096")
    ap.add_argument("--embed-src", default="p4096")
    ap.add_argument("--embed-buckets", default="128,512,4096")
    a = ap.parse_args()
    if a.mode == "proj":
        rows = proj_check()
        (OUT / "t5a_proj.json").write_text(json.dumps(rows, indent=1))
        return
    prompts = {r["id"]: r for r in json.loads((OUT / "prompts.json").read_text())["prompts"]}
    cfg, state = qt.load_weights(MODEL / "text_encoder", torch.bfloat16)
    env = {"te_runner_sha256": __import__("hashlib").sha256(Path(tr.__file__).read_bytes()).hexdigest(),
           "te_runner_path": str(tr.__file__), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.mode == "contam":
        runner = tr.TeRunner(MODEL / "text_encoder", cfg=cfg, state=state, cache_size=4)
        pid = a.ids.split(",")[0]
        res = {"env": env, "contamination": contamination(runner, prompts, pid),
               "kernel_ref": kernel_ref_check(runner, prompts, pid)}
        res["pass"] = res["contamination"]["pass"] and res["kernel_ref"]["pass"]
        (OUT / f"t5a_contam{a.tag}.json").write_text(json.dumps(res, indent=1))
        log(f"contam: {'PASS' if res['pass'] else 'FAIL'} (te_runner {env['te_runner_sha256'][:12]})")
        return
    runner = tr.TeRunner(MODEL / "text_encoder", cfg=cfg, state=state, cache_size=2,
                         warm_ids=[prompts[a.warm]["ids"]])
    log(f"runner loaded in {runner.load_seconds:.1f}s, warm {runner.warm_seconds:.1f}s")
    res = {"env": env}
    res["cache"] = cache_check(runner, prompts, a.warm, a.ids.split(","))
    res["kernel_ref"] = kernel_ref_check(runner, prompts, a.ids.split(",")[0])
    res["embed"] = embed_probe(runner, prompts, a.embed_src, [int(b) for b in a.embed_buckets.split(",")])
    (OUT / "t5a.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT / 't5a.json'}")


if __name__ == "__main__":
    main()
