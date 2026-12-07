"""T-T5a: 호스트 임베딩 행 꺼내기의 비용을 방식별로 잰다(CPU만, 칩을 쓰지 않는다).

    bash ~/nkidnn/remote/run.sh ~/nkidnn/te/remote/te_embed_probe.py [--buckets 128,512,4096] [--n 7]

임베딩 표(bf16 [248320, 4096])를 safetensors에서 실행기와 같은 방식(get_tensor)으로 읽고, p4096의 앞 b토큰(나머지는 0)
행을 꺼낸다. 방식: table[ids] (실행기 지금), index_select(out=미리 잡은 버퍼), 같은 버퍼 + 첫 접촉을 미리 한 경우,
torch.embedding. 각 방식의 중앙값(ms)과 결과가 바이트 단위로 같은지. 결과: TE_OUT/embed_probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

MODEL = Path(os.path.expanduser(os.environ.get("TE_MODEL", "~/models/moss_image")))
OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))


def load_table():
    from safetensors import safe_open
    path = MODEL / "text_encoder"
    wmap = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(n for n in wmap if n.endswith("embed_tokens.weight") and "visual" not in n)
    with safe_open(str(path / wmap[name]), framework="pt") as f:
        return f.get_tensor(name)


def med(fn, n):
    ts = []
    out = None
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return out, round(statistics.median(ts), 3), round(min(ts), 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--buckets", default="128,512,4096")
    p.add_argument("--n", type=int, default=7)
    args = p.parse_args()
    t0 = time.time()
    table = load_table()
    print(f"table {tuple(table.shape)} {table.dtype} contiguous {table.is_contiguous()} "
          f"load {time.time() - t0:.1f}s threads {torch.get_num_threads()}", flush=True)
    nt0 = torch.get_num_threads()
    prompts = {r["id"]: r for r in json.loads((OUT / "prompts.json").read_text())["prompts"]}
    src = prompts["p4096"]["ids"]
    rows = []
    with torch.inference_mode():
        for b in [int(x) for x in args.buckets.split(",")]:
            ids = torch.as_tensor(src[:b])
            ids_p = torch.cat([ids, torch.zeros(b - ids.shape[0], dtype=ids.dtype)])
            ref = table[ids_p]
            r = {"bucket": b, "rows_mib": b * table.shape[1] * 2 / 2 ** 20}
            _, r["index_ms"], r["index_min_ms"] = med(lambda: table[ids_p], args.n)
            buf = torch.empty(b, table.shape[1], dtype=table.dtype)
            o, r["index_select_out_ms"], r["index_select_out_min_ms"] = med(
                lambda: torch.index_select(table, 0, ids_p, out=buf), args.n)
            r["index_select_out_equal"] = bool(torch.equal(o, ref))
            o, r["embedding_ms"], r["embedding_min_ms"] = med(lambda: torch.embedding(table, ids_p), args.n)
            r["embedding_equal"] = bool(torch.equal(o, ref))
            _, r["empty_alloc_touch_ms"], _ = med(lambda: torch.empty(b, table.shape[1], dtype=table.dtype).fill_(0),
                                                   args.n)
            torch.set_num_threads(1)
            _, r["index_1thread_ms"], _ = med(lambda: table[ids_p], args.n)
            o, r["index_select_out_1thread_ms"], r["index_select_out_1thread_min_ms"] = med(
                lambda: torch.index_select(table, 0, ids_p, out=buf), args.n)
            torch.set_num_threads(nt0)
            import numpy as np
            tab16, ids_np, buf16 = table.view(torch.int16).numpy(), ids_p.numpy(), buf.view(torch.int16).numpy()
            o, r["np_take_out_ms"], r["np_take_out_min_ms"] = med(
                lambda: np.take(tab16, ids_np, axis=0, out=buf16), args.n)
            r["np_take_out_equal"] = bool(torch.equal(buf, ref))
            print(r, flush=True)
            rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "embed_probe.json").write_text(json.dumps({"threads": torch.get_num_threads(), "rows": rows}, indent=1))
    print(f"wrote {OUT / 'embed_probe.json'}")


if __name__ == "__main__":
    main()
