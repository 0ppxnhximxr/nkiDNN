"""텍스트 조건 두 벌을 만든다: C32(HF Qwen3.5 텍스트 인코더 FP32, CPU)와 C16(같은 것을 BF16, A10).

GPU 인스턴스의 ~/venvs/te_ref(torch 2.14.0 + transformers 5.26.0, fla·causal-conv1d 없음)에서 실행한다.
C32와 C16은 같은 환경(같은 transformers 판)에서 나와야 한다.

    cd ~/nkidnn/moss-ref/remote
    ~/venvs/te_ref/bin/python moss_te_cond.py --kind c32 --threads 24      # CPU FP32
    ~/venvs/te_ref/bin/python moss_te_cond.py --kind c16                   # A10 BF16
    ~/venvs/te_ref/bin/python moss_te_cond.py --kind c16 --check-against ~/nkidnn/out/moss_ref/r_t1/cond_neg.pt:neg_empty
    ~/venvs/te_ref/bin/python moss_te_cond.py --kind compare               # C16 대 C32 상대 L2(텍스트 인코더 BF16 폭)

입력은 moss_prompts.json의 프롬프트 전부와 기본 부정 프롬프트(빈 문자열, id neg_empty).
토큰화는 공식 encode_prompt(pipeline_moss_image.py 314-336행)와 같다: 채팅 템플릿
(add_generation_prompt=True, enable_thinking=True), BOS 없음, 4096에서 오른쪽 자르기, 프롬프트마다 따로
(패딩 없음), text_encoder(**inputs, use_cache=False).last_hidden_state. 공식 함수는 diffusers를 불러야 해서
여기서는 같은 순서를 그대로 쓴다. 공식 encode_prompt 출력과 같은지는 --check-against로 확인한다.

출력: ~/nkidnn/out/moss_ref/cond/<kind>/<id>.pt (moss_common.save_cond 형식, embeds [1, L, 4096]:
C32는 float32, C16은 bfloat16. mask [1, L] bool, token_sha256, kind, transformers 판)와 index.json.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_common as mc  # noqa: E402

import torch  # noqa: E402

KINDS = {"c32": (torch.float32, "cpu"), "c16": (torch.bfloat16, "cuda")}


def items_from(prompts_path, ids=None, extra=()):
    doc = json.loads(open(prompts_path, encoding="utf-8").read())
    neg = doc["negative"]
    items = [(neg["id"], neg["text"], neg["token_sha256"])]
    items += [(q["id"], q["text"], q["token_sha256"]) for q in doc["prompts"]]
    for e in extra:
        pid, text = e.split("=", 1)
        items.append((pid, text, None))
    if ids:
        want = set(ids)
        items = [it for it in items if it[0] in want]
    return items


def compare():
    """C16의 C32 대비 상대 L2: 전체, 첫 토큰(<|im_start|>)을 뺀 값, 토큰별 최악값. -> cond/c16_vs_c32.json"""
    d32, d16 = mc.OUT / "cond" / "c32", mc.OUT / "cond" / "c16"
    rows = {}
    for f in sorted(d32.glob("*.pt")):
        g = d16 / f.name
        if not g.exists():
            continue
        a, b = mc.load_cond(g), mc.load_cond(f)
        if a.get("token_sha256") != b.get("token_sha256"):
            raise RuntimeError(f"{f.stem}: token sequences differ")
        x = a["embeds"][0].double()
        r = b["embeds"][0].double()
        tok_err = (x - r).norm(dim=-1) / r.norm(dim=-1)
        rows[f.stem] = {"L": b["L"], "rel_l2": float((x - r).norm() / r.norm()),
                        "rel_l2_without_first_token": float((x[1:] - r[1:]).norm() / r[1:].norm()),
                        "worst_token_rel": float(tok_err.max()), "worst_token_index": int(tok_err.argmax()),
                        "first_token_norm_share": float(r[0].norm() ** 2 / r.norm() ** 2)}
        mc.log(f"  {f.stem:>9} L={b['L']:>5} rel {rows[f.stem]['rel_l2']:.4e}  w/o first "
               f"{rows[f.stem]['rel_l2_without_first_token']:.4e}  worst token {rows[f.stem]['worst_token_rel']:.4e}"
               f" (#{rows[f.stem]['worst_token_index']})")
    mc.write_json(mc.OUT / "cond" / "c16_vs_c32.json", rows)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=sorted(KINDS) + ["compare"], required=True)
    p.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "moss_prompts.json"))
    p.add_argument("--ids", nargs="*", default=None, help="이 id만(기본: 전부)")
    p.add_argument("--extra", nargs="*", default=[], help="묶음 밖 프롬프트 '<id>=<문장>'")
    p.add_argument("--threads", type=int, default=0, help="CPU 스레드 수(c32). 0이면 torch 기본값")
    p.add_argument("--out", default=None)
    p.add_argument("--check-against", nargs="*", default=[],
                   help="'<조건 파일>:<id>': 같은 id의 출력이 그 파일(공식 encode_prompt 출력)과 바이트 단위로 같은지")
    args = p.parse_args()
    if args.kind == "compare":
        return compare()

    import transformers
    from transformers import AutoModel

    dtype, device = KINDS[args.kind]
    out = mc.Path(args.out) if args.out else mc.OUT / "cond" / args.kind
    out.mkdir(parents=True, exist_ok=True)
    if device == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    import importlib.util
    fla = {m: importlib.util.find_spec(m) is not None for m in ("fla", "causal_conv1d")}
    if any(fla.values()):
        raise SystemExit(f"fla/causal_conv1d present: {fla}")

    tok = mc.load_tokenizer()
    t0 = time.time()
    te = AutoModel.from_pretrained(str(mc.MODELS / "text_encoder"), dtype=dtype).eval().to(device)
    load_s = time.time() - t0
    mc.log(f"{args.kind}: text encoder {dtype} on {device} loaded in {load_s:.1f}s, "
           f"attn {te.config._attn_implementation}, threads {torch.get_num_threads()}")
    env = {"torch": torch.__version__, "transformers": transformers.__version__, "dtype": str(dtype),
           "device": device, "threads": torch.get_num_threads() if device == "cpu" else None,
           "fla_find_spec": fla, "hf_revision": mc.HF_REVISION, "python": sys.version.split()[0]}
    if device == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)

    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"env": env, "conds": {}}
    for pid, text, want_hash in items_from(args.prompts, args.ids, args.extra):
        formatted = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=True)
        inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=4096).to(device)
        ids = inputs["input_ids"][0].tolist()
        th = mc.token_sha256(ids)
        if want_hash and th != want_hash:
            raise RuntimeError(f"{pid}: token hash {th} != prompt file {want_hash}")
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        o = te(**inputs, use_cache=False, return_dict=True)
        if device == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - t1
        emb = o.last_hidden_state[0][None].detach().cpu()
        mask = torch.ones(1, emb.shape[1], dtype=torch.bool)
        if not torch.isfinite(emb.float()).all():
            raise RuntimeError(f"{pid}: non-finite text encoder output")
        info = mc.save_cond(out / f"{pid}.pt", emb, mask, text, token_sha256=th, kind=args.kind.upper(),
                            transformers=transformers.__version__, dtype_run=str(dtype), device=device)
        info["seconds"] = round(sec, 3)
        if device == "cuda":
            info["max_memory_allocated_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        index["conds"][pid] = info
        mc.write_json(index_path, index)
        mc.log(f"  {pid:>9} L={info['L']:>5} {sec:8.2f}s content {info['content_sha256'][:16]} token {th[:16]}")
    index["env"] = env
    index["load_seconds"] = load_s
    index["max_rss_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    mc.write_json(index_path, index)

    checks = {}
    for spec in args.check_against:
        path, pid = spec.rsplit(":", 1)
        ref = mc.load_cond(os.path.expanduser(path))
        got = mc.load_cond(out / f"{pid}.pt")
        # content_sha256 = dtype·shape·바이트의 해시(embeds와 mask). 같으면 바이트 단위로 같다.
        same = ref["content_sha256"] == got["content_sha256"]
        checks[spec] = {"byte_identical": bool(same), "ref_sha256": ref["content_sha256"],
                        "got_sha256": got["content_sha256"]}
        mc.log(f"check {spec}: byte identical = {same}")
    if checks:
        index["checks"] = checks
        mc.write_json(index_path, index)
        if not all(c["byte_identical"] for c in checks.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
