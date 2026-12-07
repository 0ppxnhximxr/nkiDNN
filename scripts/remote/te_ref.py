"""T-T1: Qwen3.5 텍스트 인코더(MOSS-Image `text_encoder/`)의 CPU 기준 출력과 우리 기준 구현의 대조.

CPU만 쓴다(GPU·뉴런 코어를 쓰지 않는다). RAM 80 GB 이상의 호스트에서 텍스트 인코더 전용 가상환경으로 돌린다
(transformers 5.26.0 고정, flash-linear-attention·causal-conv1d 없음). 메모리: HF FP32 33.6 GB, 우리 FP32 31.8 GB,
우리 FP64(심판) 약 57 GB. equiv는 앞의 둘을 함께 올리고, --fp64면 둘을 내린 뒤 FP64를 올린다.

    cd ~/nkidnn/te/remote && ~/venvs/te_ref/bin/python te_ref.py <명령> [인자]

명령(차례대로 돌린다. 결과는 TE_OUT, 기본 ~/nkidnn/out/te):
  env        버전, fla·causal_conv1d 부재, CPU, 스레드
  tokenize   프롬프트 묶음 → 토큰 열(prompts.json). --prompts <moss_prompts.json>이 없으면 임시 묶음
  hf         HF transformers 출력. --dtype fp32 → c32/<id>.pt (C32), bf16 → c16cpu/<id>.pt(CPU BF16).
             --layers의 프롬프트는 층별 출력(임베딩 + 층 출력, 마지막 정규화 전)도 c32_layers/, c16cpu_layers/에
  equiv      우리 기준 구현 FP32 대 HF FP32. 최종 출력과 층별 출력 상대 L2 ≤ --tol(1e-5).
             --ref live(HF를 같은 프로세스에서 다시 돌림) | cache(c32/, c32_layers/를 읽음).
             --fp64: 우리 구현 FP64를 심판으로 돌려 HF FP32와 우리 FP32의 FP64 대비 오차를 각각 잰다
             (우리 FP32 ≤ --fp64-factor × HF FP32면 심판 통과). --gate arbiter면 문턱을 넘은 줄은 심판 통과로 대신한다
  pad        오른쪽 채움(채운 토큰 a, b = −1e4 / 그대로)의 유효 토큰 상대 L2 ≤ 1e-6, 왼쪽 채움은 달라야 한다.
             --dtype fp64면 반올림 잡음 없이 채움의 누출만 본다
  stats      층별 잔차 크기, 첫 토큰, GDN g·β와 청크 안 누적 log 감쇠, full attention 점수(우리 구현 FP32)
  bf16       BF16 대 FP32: HF CPU BF16(c16cpu)과 우리 bf16 모드(잔차 bf16, fp32)를 C32와 비교, 층별 BF16 오차
  core       GDN 핵심 단독: 실제 층 입력으로 청크 꼴(64, 128) 대 fp64 토큰별 점화식, 일부러 틀린 핵심
  wrong      일부러 틀린 구현(소스에 패치를 건 사본 모듈)이 equiv(cache)에서 걸러지는지

환경 변수: TE_MODEL(MOSS 모델 폴더, 기본 ~/models/moss_image), TE_OUT, TE_THREADS(기본 16),
NKIDNN_SRC(우리 코드, 기본 ~/nkidnn/te/src).

토큰화는 공식 `encode_prompt`와 같다: 채팅 템플릿(add_generation_prompt=True, enable_thinking=True), BOS 없음,
max_length 4096에서 잘라 낸다. 토큰 열 해시 = 쉼표로 이은 10진 토큰 번호(UTF-8)의 SHA-256(R 트랙과 같은 정의).
상대 L2 = ‖a − b‖ / ‖b‖(fp64), b가 기준.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import random
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from nkidnn.models import qwen35_text as qt  # noqa: E402

MODEL = Path(os.path.expanduser(os.environ.get("TE_MODEL", "~/models/moss_image")))
TE_DIR = MODEL / "text_encoder"
TOK_DIR = MODEL / "tokenizer"
OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))
THREADS = int(os.environ.get("TE_THREADS", "16"))
MAX_LEN = 4096
LAYER_IDS = "L:62,512,2048"

torch.set_num_threads(THREADS)


def log(*a):
    print(*a, flush=True)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env_info() -> dict:
    import transformers
    return {
        "python": sys.version.split()[0], "torch": str(torch.__version__), "transformers": str(transformers.__version__),
        "fla": importlib.util.find_spec("fla") is not None,
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        "threads": torch.get_num_threads(), "cpu": cpu_model(), "cpus": os.cpu_count(),
        "qwen35_text_sha256": file_sha256(qt.__file__), "model_dir": str(MODEL),
    }


# --------------------------------------------------------------------------- 지표


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().double()
    b = b.detach().double()
    n = b.norm()
    d = (a - b).norm()
    return float(d / n) if n > 0 else float(d)


def compare(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """[L, D] 두 개. 전체, 첫 토큰 뺀 값, 토큰별 최악값."""
    o, r = out.detach().double(), ref.detach().double()
    tok = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    w = int(tok.argmax())
    return {
        "rel": rel(o, r),
        "rel_excl0": rel(o[1:], r[1:]) if o.shape[0] > 1 else None,
        "worst_token_rel": float(tok[w]), "worst_token": w,
        "finite": bool(torch.isfinite(out).all()),
    }


def ok(x, tol) -> bool:
    return x is not None and x == x and x <= tol  # NaN이면 실패


# --------------------------------------------------------------------------- 토큰화


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOK_DIR))


def chat_text(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)


def token_ids(tok, prompt: str, max_len: int = MAX_LEN) -> list:
    return list(tok(chat_text(tok, prompt), truncation=True, max_length=max_len)["input_ids"])


def token_ids_full(tok, prompt: str) -> list:
    return list(tok(chat_text(tok, prompt))["input_ids"])


def token_sha256(ids) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


# 임시 프롬프트 묶음(R-T4의 moss_prompts.json이 나오기 전). 문장은 모두 여기서 쓴 것이다.
SHORT_TEXT = (
    "a paper boat drifting down a rain gutter past fallen maple leaves, two children in yellow raincoats "
    "chasing it along the wet sidewalk under a low gray autumn sky, soft reflections of shop signs in the "
    "puddles, photographed from a low angle with a wide lens, shallow depth of field, muted colors and a "
    "little film grain"
)
PLACES = ["a row of narrow fish markets", "a hill of terraced vineyards", "a crowded ferry terminal",
          "a quiet monastery garden", "a shipyard full of half-built hulls", "a covered bazaar of spice stalls",
          "a park with a frozen pond", "a street of tailors and cobblers", "an old observatory on a cliff",
          "a canal lined with houseboats", "a square with a dry fountain", "a warehouse district of red brick"]
PEOPLE = ["two old sailors", "a street sweeper", "a group of schoolchildren", "a baker with flour on her apron",
          "a mail carrier on a bicycle", "three musicians", "a painter with a folding easel", "a night watchman",
          "a pair of tourists with a paper map", "a fruit seller", "a lighthouse mechanic", "a chess club"]
ACTIONS = ["argue cheerfully", "unload wooden crates", "feed a flock of pigeons", "repair a torn sail",
           "sketch the skyline", "share a thermos of tea", "wait for the morning tram",
           "hang laundry between balconies", "count coins on a barrel", "play a slow waltz",
           "sweep up confetti", "measure a broken railing"]
COLORS = ["rust red", "pale yellow", "deep green", "sky blue", "charcoal", "salmon pink", "ochre", "lilac",
          "teal", "ivory"]
THINGS = ["lamppost", "rowboat", "cart", "awning", "bench", "kiosk", "statue", "water pump", "signpost",
          "phone booth"]
LIGHTS = ["early morning fog", "the last orange light of evening", "flat noon light", "string lights and lanterns",
          "a passing rain shower", "pale winter sun"]


def harbor_map(n: int, seed: int) -> str:
    rng = random.Random(seed)
    parts = ["A detailed illustrated map of an imaginary harbor town, drawn as one large poster with labeled "
             "districts, thin ink outlines, and soft watercolor fills."]
    for i in range(1, n + 1):
        parts.append(f"District {i} is {rng.choice(PLACES)}, where {rng.choice(PEOPLE)} {rng.choice(ACTIONS)} "
                     f"near a {rng.choice(COLORS)} {rng.choice(THINGS)}, seen in {rng.choice(LIGHTS)}.")
    parts.append("A compass rose and a scale bar sit in the lower right corner.")
    return " ".join(parts)


def prefix_for_length(tok, text: str, target: int) -> str:
    """낱말 경계에서 자른 앞부분 중 L이 target에 가장 가까운 것(같으면 짧은 쪽)."""
    words = text.split(" ")
    best = None
    lo, hi = 1, len(words)
    while lo < hi:  # L ≤ target인 가장 긴 앞부분
        mid = (lo + hi + 1) // 2
        if len(token_ids_full(tok, " ".join(words[:mid]))) <= target:
            lo = mid
        else:
            hi = mid - 1
    for k in (lo, lo + 1):
        if 1 <= k <= len(words):
            t = " ".join(words[:k])
            L = len(token_ids_full(tok, t))
            if best is None or abs(L - target) < abs(best[1] - target):
                best = (t, L)
    return best[0]


def temp_prompts(tok) -> list:
    out = [{"id": "neg", "text": "", "kind": "default negative prompt (empty)"}]
    for tid, target in (("t012", 12), ("t034", 34), ("t062", 62)):
        out.append({"id": tid, "text": prefix_for_length(tok, SHORT_TEXT, target), "kind": f"hand, ~{target}"})
    for tid, target, seed in (("t300", 300, 300), ("t512", 512, 512), ("t2048", 2048, 2048)):
        n = 1
        while len(token_ids_full(tok, harbor_map(n, seed))) < target + 40:
            n += 1
        out.append({"id": tid, "text": prefix_for_length(tok, harbor_map(n, seed), target),
                    "kind": f"generated harbor map, ~{target}"})
    n = 1
    while len(token_ids_full(tok, harbor_map(n, 4096))) < 4600:
        n += 1
    out.append({"id": "t4096", "text": harbor_map(n, 4096), "kind": "generated harbor map, > 4096 (truncated)"})
    return out


def cmd_tokenize(args):
    tok = load_tokenizer()
    if args.prompts and Path(args.prompts).exists():
        doc = json.loads(Path(args.prompts).read_text())
        neg = doc.get("negative", {"id": "neg_empty", "text": ""})
        entries = [{"id": neg["id"], "text": neg["text"], "kind": "negative"}]
        entries += [{"id": p["id"], "text": p["text"], "kind": p.get("kind", "")} for p in doc["prompts"]]
        source = f"{args.prompts} (sha256 {file_sha256(args.prompts)})"
    else:
        if args.prompts:
            log(f"{args.prompts} not found, using the temporary set")
        entries = temp_prompts(tok)
        source = "temporary set (te_ref.py temp_prompts)"
    rows = []
    for e in entries:
        ids = token_ids(tok, e["text"])
        full = token_ids_full(tok, e["text"])
        trunc = len(full) > MAX_LEN
        rows.append({
            "id": e["id"], "kind": e["kind"], "L": len(ids), "L_untruncated": len(full), "truncated": trunc,
            "right_truncation_ok": (ids == full[:MAX_LEN]) if trunc else None,
            "tail_tokens": tok.convert_ids_to_tokens(ids[-6:]), "token_sha256": token_sha256(ids),
            "chars": len(e["text"]), "text": e["text"], "ids": ids,
        })
        log(f"{e['id']:>10}  L {len(ids):>5}  untruncated {len(full):>5}  sha {rows[-1]['token_sha256'][:16]}"
            + (f"  right-truncated ok={rows[-1]['right_truncation_ok']}" if trunc else ""))
    empty = chat_text(tok, "")
    doc = {
        "source": source, "max_length": MAX_LEN, "truncation_side": tok.truncation_side,
        "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id, "bos_token": tok.bos_token,
        "template_empty": empty, "template_empty_tokens": tok.convert_ids_to_tokens(token_ids(tok, "")),
        "env": env_info(), "prompts": rows,
    }
    write_json(OUT / "prompts.json", doc)
    log(f"truncation_side={tok.truncation_side} pad={tok.pad_token}({tok.pad_token_id}) bos={tok.bos_token}")
    log(f"wrote {OUT / 'prompts.json'}")


def load_prompts(ids_arg: str | None = None) -> list:
    """ids_arg: None(전부), "a,b,c"(id), "L:10,62,512"(길이가 가장 가까운 프롬프트, 묶음과 무관하게 같은 뜻)."""
    doc = json.loads((OUT / "prompts.json").read_text())
    rows = doc["prompts"]
    if ids_arg and ids_arg.startswith("L:"):
        picked = []
        for t in (int(s) for s in ids_arg[2:].split(",") if s):
            best = min(rows, key=lambda r: abs(r["L"] - t))
            if best not in picked:
                picked.append(best)
        return picked
    if ids_arg:
        want = [s for s in ids_arg.split(",") if s]
        by = {r["id"]: r for r in rows}
        missing = [w for w in want if w not in by]
        if missing:
            raise SystemExit(f"unknown prompt ids {missing}; have {list(by)}")
        rows = [by[w] for w in want]
    return rows


def prompts_doc() -> dict:
    return json.loads((OUT / "prompts.json").read_text())


# --------------------------------------------------------------------------- HF transformers


def load_hf(dtype: torch.dtype):
    from transformers import AutoModel
    t0 = time.time()
    m = AutoModel.from_pretrained(str(TE_DIR), dtype=dtype).eval()
    impl = getattr(m.config, "_attn_implementation", None)
    log(f"HF {type(m).__name__} {dtype} loaded in {time.time() - t0:.1f}s, attn impl {impl}")
    return m


class HFRunner:
    """HF Qwen3_5Model 한 번 통과. want_layers면 임베딩과 층별 출력(마지막 정규화 전)을 훅으로 모은다."""

    def __init__(self, m):
        self.m = m
        self.lm = m.language_model
        self.buf = None
        self.hooks = [self.lm.embed_tokens.register_forward_hook(self._emb)]
        for layer in self.lm.layers:
            self.hooks.append(layer.register_forward_hook(self._layer))

    def _emb(self, mod, args, out):
        if self.buf is not None:
            self.buf.append(out.detach()[0].float().clone())

    def _layer(self, mod, args, out):
        if self.buf is not None:
            o = out[0] if isinstance(out, tuple) else out
            self.buf.append(o.detach()[0].float().clone())

    @torch.inference_mode()
    def run(self, ids: list, want_layers: bool):
        x = torch.tensor([ids], dtype=torch.long)
        self.buf = [] if want_layers else None
        t0 = time.time()
        out = self.m(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
        sec = time.time() - t0
        if want_layers and len(self.buf) != len(self.lm.layers) + 1:
            raise RuntimeError(f"captured {len(self.buf)} tensors, expected {len(self.lm.layers) + 1}")
        layers = torch.stack(self.buf) if want_layers else None
        self.buf = None
        return out.last_hidden_state[0].detach().clone(), layers, sec


def cmd_hf(args):
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    sub = "c32" if args.dtype == "fp32" else "c16cpu"
    rows = load_prompts(args.ids)
    layer_ids = set(r["id"] for r in load_prompts(args.layers)) if args.layers else set()
    m = load_hf(dtype)
    runner = HFRunner(m)
    info = env_info()
    index = []
    for r in rows:
        want = r["id"] in layer_ids
        hid, layers, sec = runner.run(r["ids"], want)
        rec = {"hidden": hid, "ids": torch.tensor(r["ids"]), "token_sha256": r["token_sha256"], "L": r["L"],
               "id": r["id"], "dtype": str(hid.dtype), "seconds": sec, "threads": info["threads"],
               "cpu": info["cpu"], "transformers": info["transformers"], "torch": info["torch"],
               "producer": f"HF transformers Qwen3_5Model {args.dtype} CPU"}
        path = OUT / sub / f"{r['id']}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(rec, path)
        row = {"id": r["id"], "L": r["L"], "token_sha256": r["token_sha256"], "seconds": round(sec, 3),
               "file": str(path), "finite": bool(torch.isfinite(hid).all()),
               "max_abs": float(hid.float().abs().max())}
        if want:
            lp = OUT / f"{sub}_layers" / f"{r['id']}.pt"
            lp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"layers": layers if dtype == torch.float32 else layers.to(dtype), "id": r["id"],
                        "token_sha256": r["token_sha256"],
                        "about": "index 0 = embedding, index i+1 = output of layer i (before the final norm)"}, lp)
            row["layers_file"] = str(lp)
        index.append(row)
        log(f"{r['id']:>10}  L {r['L']:>5}  {sec:8.2f}s  max|h| {row['max_abs']:.4g}  finite {row['finite']}"
            + ("  +layers" if want else ""))
    write_json(OUT / sub / "index.json", {"env": info, "dtype": args.dtype, "rows": index})


# --------------------------------------------------------------------------- 우리 구현


def load_ours(dtype=torch.float32, **kw):
    t0 = time.time()
    model = qt.Qwen35Text.from_pretrained(TE_DIR, dtype=dtype, **kw)
    log(f"ours {dtype} loaded in {time.time() - t0:.1f}s")
    return model


class LayerTap:
    """우리 구현의 embed와 layer_out을 모은다(HF 층별 출력과 같은 자리)."""

    wants = ()

    def __init__(self):
        self.buf = []

    def __call__(self, name, layer, value):
        if name in ("embed", "layer_out"):
            self.buf.append(value.float().clone())

    def stacked(self):
        return torch.stack(self.buf)


def run_ours(model, ids, want_layers: bool, **kw):
    tap = LayerTap() if want_layers else None
    t0 = time.time()
    out = model.forward(torch.tensor(ids), tap=tap, **kw)
    sec = time.time() - t0
    return out, (tap.stacked() if want_layers else None), sec


def layer_rels(ours_layers, ref_layers) -> list:
    return [rel(ours_layers[i], ref_layers[i]) for i in range(ref_layers.shape[0])]


def equiv_rows(model, prompts, ref_fn, tol, label, chunks=(64,), cores=("chunk",), keep=None):
    """우리 구현 대 기준(ref_fn) 한 줄씩. keep(dict)이 있으면 기준과 우리 출력·층별 출력을 남긴다(fp64 심판용)."""
    rows = []
    for r in prompts:
        ref_final, ref_layers = ref_fn(r)
        if keep is not None:
            keep.setdefault(r["id"], {"ours": {}})["ref"] = (ref_final, ref_layers)
        for core in cores:
            for C in (chunks if core == "chunk" else (None,)):
                model.gdn_core = core
                if C is not None:
                    model.chunk = C
                out, layers, sec = run_ours(model, r["ids"], ref_layers is not None)
                if keep is not None:
                    keep[r["id"]]["ours"][f"{core}{C or ''}"] = (out, layers)
                m = compare(out, ref_final)
                lr = layer_rels(layers, ref_layers) if ref_layers is not None else None
                worst_layer = max(range(len(lr)), key=lambda i: lr[i]) if lr else None
                passed = m["finite"] and ok(m["rel"], tol) and (lr is None or all(ok(x, tol) for x in lr))
                row = {"id": r["id"], "L": r["L"], "ref": label, "core": core, "chunk": C, **m,
                       "layers_max_rel": (lr[worst_layer] if lr else None),
                       "layers_worst_index": worst_layer, "layer_rels": lr, "seconds": round(sec, 2),
                       "pass": bool(passed)}
                rows.append(row)
                log(f"{r['id']:>8} L {r['L']:>5} {core:>11} C={C!s:>4}  final {m['rel']:.3e}"
                    f"  excl0 {m['rel_excl0'] if m['rel_excl0'] is None else format(m['rel_excl0'], '.3e')}"
                    f"  layers max {row['layers_max_rel'] if lr is None else format(row['layers_max_rel'], '.3e')}"
                    f" (idx {worst_layer})  {'PASS' if passed else 'FAIL'}  {sec:.1f}s")
    model.gdn_core, model.chunk = "chunk", 64
    return rows


def cache_ref(r):
    rec = torch.load(OUT / "c32" / f"{r['id']}.pt", weights_only=True)
    if rec["token_sha256"] != r["token_sha256"]:
        raise RuntimeError(f"{r['id']}: token hash mismatch between prompts.json and c32")
    lp = OUT / "c32_layers" / f"{r['id']}.pt"
    layers = torch.load(lp, weights_only=True)["layers"] if lp.exists() else None
    return rec["hidden"], layers


def fp64_arbiter(prompts, keep, factor):
    """우리 구현을 fp64로 돌려(심판) 기준(HF FP32)과 우리 FP32가 각각 얼마나 먼지 잰다.

    판정: 우리 FP32의 fp64 대비 오차 ≤ factor × HF FP32의 fp64 대비 오차(최종 출력과 층별 최댓값 모두)."""
    import gc
    gc.collect()
    m64 = load_ours(torch.float64)
    rows = []
    for r in prompts:
        k = keep[r["id"]]
        out64, l64, sec = run_ours(m64, r["ids"], True)
        ref_final, ref_layers = k["ref"]
        hf_lr = layer_rels(ref_layers, l64) if ref_layers is not None else None
        row = {"id": r["id"], "L": r["L"], "fp64_seconds": round(sec, 1),
               "ref32_vs_fp64": rel(ref_final, out64), "ref32_vs_fp64_excl0": rel(ref_final[1:], out64[1:]),
               "ref32_layers_vs_fp64": hf_lr, "ours": {}}
        verdicts = []
        for name, (o, lo) in k["ours"].items():
            o_lr = layer_rels(lo, l64) if lo is not None else None
            e, eh = rel(o, out64), row["ref32_vs_fp64"]
            lmax = max(o_lr) if o_lr else None
            hlmax = max(hf_lr) if hf_lr else None
            good = ok(e, factor * eh) and (o_lr is None or ok(lmax, factor * hlmax))
            verdicts.append(good)
            row["ours"][name] = {"vs_fp64": e, "vs_fp64_excl0": rel(o[1:], out64[1:]), "layers_vs_fp64": o_lr,
                                 "layers_max_vs_fp64": lmax, "ratio_to_ref32": e / eh if eh > 0 else None,
                                 "pass": bool(good)}
            log(f"{r['id']:>8} L {r['L']:>5} fp64 arbiter: HF32 {eh:.3e} (layers max {hlmax if hlmax is None else format(hlmax, '.3e')})"
                f"  ours32 {name} {e:.3e} (layers max {lmax if lmax is None else format(lmax, '.3e')})"
                f"  ratio {e / eh if eh > 0 else float('nan'):.2f}  {'PASS' if good else 'FAIL'}")
        row["pass"] = all(verdicts)
        rows.append(row)
    del m64
    return rows


def cmd_equiv(args):
    prompts = load_prompts(args.ids)
    chunks = tuple(int(c) for c in args.chunks.split(","))
    model = load_ours(torch.float32)
    rows = []
    keep = {} if args.fp64 else None
    hf = None
    if args.ref == "live":
        hf = HFRunner(load_hf(torch.float32))
        live = {}

        def ref_fn(r):
            hid, layers, sec = hf.run(r["ids"], True)
            c = OUT / "c32" / f"{r['id']}.pt"
            same = None
            if c.exists():
                same = bool(torch.equal(torch.load(c, weights_only=True)["hidden"], hid))
            live[r["id"]] = {"hf_seconds": round(sec, 2), "bitwise_equal_to_saved_c32": same}
            return hid, layers
        rows += equiv_rows(model, prompts, ref_fn, args.tol, "hf_fp32_live", chunks, keep=keep)
        fp64_prompts = [r for r in load_prompts(args.fp64_ids)] if args.fp64_ids else []
        if fp64_prompts:
            rows += equiv_rows(model, fp64_prompts, ref_fn, args.tol, "hf_fp32_live", cores=("recurrent64",))
    else:
        live = None
        rows += equiv_rows(model, prompts, cache_ref, args.tol, "c32_cache", chunks, keep=keep)
    passed = all(r["pass"] for r in rows)
    doc = {"env": env_info(), "tol": args.tol, "ref": args.ref, "hf_runs": live, "rows": rows, "pass": passed,
           "n_pass": sum(r["pass"] for r in rows), "n": len(rows)}
    log(f"equiv: {sum(r['pass'] for r in rows)}/{len(rows)} pass (rel L2 <= {args.tol})")
    if args.fp64:
        del model, hf
        arb = fp64_arbiter(prompts, keep, args.fp64_factor)
        doc["fp64_arbiter"] = {"factor": args.fp64_factor, "rows": arb, "pass": all(a["pass"] for a in arb)}
        # 줄마다: 문턱을 넘은 줄은 fp64 심판이 통과시키면 통과
        arb_by = {a["id"]: a for a in arb}
        for row in rows:
            a = arb_by.get(row["id"])
            name = f"{row['core']}{row['chunk'] or ''}"
            row["pass_or_arbiter"] = bool(row["pass"] or (a is not None and name in a["ours"]
                                                          and a["ours"][name]["pass"]))
        doc["pass_or_arbiter"] = all(r["pass_or_arbiter"] for r in rows)
        log(f"fp64 arbiter: {'PASS' if doc['fp64_arbiter']['pass'] else 'FAIL'}; "
            f"rows passing literal or arbiter: {sum(r['pass_or_arbiter'] for r in rows)}/{len(rows)}")
    write_json(OUT / args.out, doc)
    log(f"wrote {OUT / args.out}")
    verdict = doc["pass_or_arbiter"] if (args.gate == "arbiter" and args.fp64) else passed
    if not verdict:
        sys.exit(1)


# --------------------------------------------------------------------------- 채움


def cmd_pad(args):
    doc = prompts_doc()
    pad_id = doc["pad_token_id"]
    prompts = load_prompts(args.ids)
    dtype = {"fp32": torch.float32, "fp64": torch.float64}[args.dtype]
    model = load_ours(dtype)
    rows = []
    for C in (int(c) for c in args.chunks.split(",")):
        model.chunk = C
        for r in prompts:
            ids = r["ids"]
            L = len(ids)
            Lp = -(-L // args.bucket) * args.bucket
            if Lp == L:
                Lp += args.bucket
            base, base_layers, _ = run_ours(model, ids, True)
            npad = Lp - L
            variants = {
                "right_neutral": (ids + [pad_id] * npad, [False] * L + [True] * npad, True, slice(0, L), "same"),
                "right_keep_ab": (ids + [pad_id] * npad, None, True, slice(0, L), "same"),
                "left_neutral": ([pad_id] * npad + ids, [True] * npad + [False] * L, True, slice(npad, Lp), "differ"),
            }
            for name, (pids, mask, neutral, sl, expect) in variants.items():
                out, layers, sec = run_ours(model, pids, True,
                                            pad_mask=None if mask is None else torch.tensor(mask),
                                            neutral_pad=neutral)
                m = compare(out[sl], base)
                lr = [rel(layers[i][sl], base_layers[i]) for i in range(base_layers.shape[0])]
                lmax = max(lr)
                finite_all = bool(torch.isfinite(out).all())
                if expect == "same":
                    passed = finite_all and ok(m["rel"], args.tol) and all(ok(x, args.tol) for x in lr)
                else:
                    passed = finite_all and m["rel"] > args.tol
                rows.append({"id": r["id"], "L": L, "padded_to": Lp, "dtype": args.dtype, "chunk": C, "variant": name,
                             "expect": expect,
                             **m, "layers_max_rel": lmax, "all_tokens_finite": finite_all,
                             "pass": bool(passed)})
                log(f"C={C:>3} {r['id']:>6} L {L:>4} -> {Lp:>4} {name:>14}: valid rel {m['rel']:.3e}"
                    f"  layers max {lmax:.3e}  expect {expect}  {'PASS' if passed else 'FAIL'}")
    passed = all(r["pass"] for r in rows)
    write_json(OUT / f"pad_{args.dtype}.json", {"env": env_info(), "tol": args.tol, "bucket": args.bucket,
                                                "dtype": args.dtype, "pad_token_id": pad_id, "rows": rows,
                                                "pass": passed})
    log(f"pad: {sum(r['pass'] for r in rows)}/{len(rows)} pass")
    if not passed:
        sys.exit(1)


# --------------------------------------------------------------------------- 통계


def _amax_loc(x: torch.Tensor):
    a = x.abs()
    flat = int(a.argmax())
    return float(a.reshape(-1)[flat]), [int(i) for i in torch.unravel_index(torch.tensor(flat), a.shape)]


def _tstats(x: torch.Tensor) -> dict:
    x = x.float()
    mx, loc = _amax_loc(x)
    d = {"max_abs": mx, "max_loc": loc, "rms": float(x.pow(2).mean().sqrt())}
    if x.shape[0] > 1:
        d["max_abs_excl0"] = float(x[1:].abs().max())
        d["rms_excl0"] = float(x[1:].pow(2).mean().sqrt())
        d["tok0_max_abs"] = float(x[0].abs().max())
        d["tok0_rms"] = float(x[0].pow(2).mean().sqrt())
    return d


def chunk_logdecay_min(g: torch.Tensor, C: int) -> float:
    """g [Hv, L] → 청크(0번 토큰부터 C개씩) 안 누적합의 최소값."""
    H, L = g.shape
    n = -(-L // C)
    gp = torch.nn.functional.pad(g, (0, n * C - L))
    return float(gp.reshape(H, n, C).cumsum(-1).min())


class StatTap:
    wants = ("attn_scores",)

    def __init__(self, L):
        self.L = L
        self.layers = {}

    def __call__(self, name, i, v):
        d = self.layers.setdefault(i, {})
        if name in ("layer_out", "mid", "mixer_out", "mlp_out", "embed", "final"):
            d[name] = _tstats(v)
        elif name == "mlp_hidden":
            d["mlp_hidden"] = _tstats(v)
        elif name == "gdn_gates":
            g, beta = v
            g = g.float()
            b = beta.float()
            gt = g.t()
            d["gdn"] = {
                "g_min": float(g.min()), "g_max": float(g.max()), "g_median": float(g.median()),
                "alpha_min": float(torch.exp(g.min())),
                "beta_min": float(b.min()), "beta_max": float(b.max()), "beta_mean": float(b.mean()),
                "chunk64_logdecay_min": chunk_logdecay_min(gt, 64),
                "chunk128_logdecay_min": chunk_logdecay_min(gt, 128),
                "seq_logdecay_min": float(gt.cumsum(-1).min()),
            }
        elif name == "gdn_core_out":
            d["gdn_core_out"] = {"max_abs": float(v.abs().max()), "rms": float(v.pow(2).mean().sqrt())}
        elif name == "attn_scores":
            smax, lse = v["score_max"], v["lse"]
            p0 = torch.exp(v["key0"] - lse)                             # 0번 키에 가는 가중치 [H, L]
            d["attn"] = {
                "score_max": float(smax.max()),                          # 모든 head·query·key의 최대 점수
                "query_max_min": float(smax.min()),                      # query별 최대 점수 중 가장 낮은 것
                "query_max_min_excl0": float(smax[:, 1:].min()) if smax.shape[1] > 1 else None,
                "query_max_median": float(smax.median()),
                "lse_min": float(lse.min()), "lse_max": float(lse.max()),
                "lse_minus_max_max": float((lse - smax).max()),          # log 분모(최대 점수 기준)
                "key0_weight_mean_excl0": float(p0[:, 1:].mean()) if p0.shape[1] > 1 else None,
                "key0_weight_min_excl0": float(p0[:, 1:].min()) if p0.shape[1] > 1 else None,
            }


def cmd_stats(args):
    prompts = load_prompts(args.ids)
    model = load_ours(torch.float32)
    weights = {}
    for i, lw in enumerate(model.layers):
        if lw["type"] == "linear_attention":
            A = torch.exp(lw["a_log"])
            weights[i] = {"A_min": float(A.min()), "A_max": float(A.max()),
                          "dt_bias_min": float(lw["dt_bias"].min()), "dt_bias_max": float(lw["dt_bias"].max())}
    res = []
    for r in prompts:
        tap = StatTap(r["L"])
        t0 = time.time()
        model.forward(torch.tensor(r["ids"]), tap=tap)
        sec = time.time() - t0
        res.append({"id": r["id"], "L": r["L"], "seconds": round(sec, 2),
                    "layers": {str(k): v for k, v in sorted(tap.layers.items())}})
        lay = tap.layers
        types_ = model.cfg.layer_types
        rmax = max(lay[i]["layer_out"]["max_abs"] for i in range(model.cfg.layers))
        mid_max = max(lay[i]["mid"]["max_abs"] for i in range(model.cfg.layers))
        gmin = min(lay[i]["gdn"]["g_min"] for i in range(model.cfg.layers) if types_[i] == "linear_attention")
        c128 = min(lay[i]["gdn"]["chunk128_logdecay_min"] for i in range(model.cfg.layers)
                   if types_[i] == "linear_attention")
        smax = max(lay[i]["attn"]["score_max"] for i in range(model.cfg.layers) if types_[i] == "full_attention")
        log(f"{r['id']:>8} L {r['L']:>5}  resid max {rmax:.4g} (mid {mid_max:.4g})  g min {gmin:.4g}"
            f"  chunk128 logdecay min {c128:.4g}  attn score max {smax:.4g}  {sec:.1f}s")
    write_json(OUT / "stats.json", {"env": env_info(), "gdn_weights": weights,
                                    "layer_types": list(model.cfg.layer_types), "prompts": res})
    log(f"wrote {OUT / 'stats.json'}")


# --------------------------------------------------------------------------- BF16 대 FP32


def cmd_bf16(args):
    prompts = load_prompts(args.ids)
    rows = []
    c16 = {}
    for r in prompts:
        ref = torch.load(OUT / "c32" / f"{r['id']}.pt", weights_only=True)["hidden"]
        hb = torch.load(OUT / "c16cpu" / f"{r['id']}.pt", weights_only=True)
        if hb["token_sha256"] != r["token_sha256"]:
            raise RuntimeError(f"{r['id']}: token hash mismatch")
        c16[r["id"]] = hb["hidden"]
        row = {"id": r["id"], "L": r["L"], "hf_bf16_cpu_vs_c32": compare(hb["hidden"], ref)}
        lp32 = OUT / "c32_layers" / f"{r['id']}.pt"
        lp16 = OUT / "c16cpu_layers" / f"{r['id']}.pt"
        if lp32.exists() and lp16.exists():
            l32 = torch.load(lp32, weights_only=True)["layers"]
            l16 = torch.load(lp16, weights_only=True)["layers"]
            row["hf_bf16_cpu_layer_rels"] = layer_rels(l16.float(), l32)
        rows.append(row)
    if not args.no_ours:
        model = load_ours(torch.bfloat16)
        for res_name, res_dtype in (("res_bf16", torch.bfloat16), ("res_fp32", torch.float32)):
            model.residual_dtype = res_dtype
            for row, r in zip(rows, prompts):
                ref = torch.load(OUT / "c32" / f"{r['id']}.pt", weights_only=True)["hidden"]
                out, layers, sec = run_ours(model, r["ids"], False)
                row[f"ours_bf16_{res_name}_vs_c32"] = compare(out, ref)
                row[f"ours_bf16_{res_name}_vs_hf_bf16_cpu"] = compare(out, c16[r["id"]])
                row[f"ours_bf16_{res_name}_seconds"] = round(sec, 2)
        del model
    for row in rows:
        h = row["hf_bf16_cpu_vs_c32"]
        s = f"{row['id']:>8} L {row['L']:>5}  HF bf16(CPU) vs C32 {h['rel']:.4e} excl0 {h['rel_excl0']}" \
            f" worst tok {h['worst_token_rel']:.3e}@{h['worst_token']}"
        for k in ("res_bf16", "res_fp32"):
            if f"ours_bf16_{k}_vs_c32" in row:
                s += f" | ours {k} {row[f'ours_bf16_{k}_vs_c32']['rel']:.4e}" \
                     f" (vs HF bf16 {row[f'ours_bf16_{k}_vs_hf_bf16_cpu']['rel']:.3e})"
        log(s)
    write_json(OUT / "bf16.json", {"env": env_info(), "rows": rows,
                                   "note": "HF BF16 here is CPU (torch CPU bf16 kernels), not the A10 C16."})


# --------------------------------------------------------------------------- GDN 핵심 단독


class CoreTap:
    """고른 GDN 층의 핵심 입력. prepared: (q, k, v, g, β) [Hv, L, d](우리 정규화·scale·head 펼침 뒤),
    raw: conv 뒤 (q, k, v) [L, H, d]와 (g, β) [L, Hv](HF 핵심 함수의 입력과 같은 자리)."""

    wants = ()

    def __init__(self, layers):
        self.layers = set(layers)
        self.prepared, self.raw = {}, {}

    def __call__(self, name, i, v):
        if i not in self.layers:
            return
        if name == "gdn_core_in":
            self.prepared[i] = tuple(t.clone() for t in v)
        elif name == "gdn_qkv":
            self.raw.setdefault(i, {})["qkv"] = tuple(t.clone() for t in v)
        elif name == "gdn_gates":
            self.raw.setdefault(i, {})["gb"] = tuple(t.clone() for t in v)


def bf16_round(x):
    return x.to(torch.bfloat16).double()


def core_rows(mod, inputs: dict, label: str, tol_factor: float):
    """준비된 핵심 입력(fp32)으로 mod.gdn_chunk(64, 128) 대 같은 입력의 fp64 토큰별 점화식."""
    rows = []
    for i, (q, k, v, g, b) in sorted(inputs.items()):
        truth, _ = qt.gdn_recurrent(q, k, v, g, b)
        base = rel(bf16_round(truth), truth)  # 기준 구현 BF16 모드의 핵심 오차(출력 bf16 반올림 하나)
        for C in (64, 128):
            o, _ = mod.gdn_chunk(q, k, v, g, b, chunk=C)
            e = rel(o, truth)
            passed = bool(torch.isfinite(o).all()) and ok(e, tol_factor * base)
            rows.append({"variant": label, "layer": i, "chunk": C, "rel_vs_fp64": e, "bf16_round_rel": base,
                         "limit": tol_factor * base, "pass": passed})
            log(f"{label:>26} layer {i:>2} C={C:>3}: rel vs fp64 {e:.3e}  (bf16 rounding {base:.3e})"
                f"  {'PASS' if passed else 'FAIL'}")
    return rows


def capture_core_inputs(model, r, layers):
    tap = CoreTap(layers)
    model.forward(torch.tensor(r["ids"]), tap=tap)
    return tap


def cmd_core(args):
    """GDN 핵심 단독. 같은 실제 입력(우리 FP32 통과에서 잡은 conv 뒤 q, k, v와 g, β)으로
    참값 = fp64 정규화 + fp64 토큰별 점화식, 우리 청크 꼴 fp32(C 64, 128), HF `torch_chunk_gated_delta_rule`
    fp32(C 64, 128)을 비교한다. 기준 구현 BF16 모드의 핵심 오차(참값의 bf16 반올림)를 같이 적는다."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hfm
    prompts = load_prompts(args.ids)
    layers = [int(x) for x in args.layers.split(",")]
    model = load_ours(torch.float32)
    bad = [i for i in layers if model.cfg.layer_types[i] != "linear_attention"]
    if bad:
        raise SystemExit(f"layers {bad} are not GDN layers")
    Hv = model.cfg.lin_v_heads
    rows = []
    for r in prompts:
        tap = capture_core_inputs(model, r, layers)
        for i in layers:
            q, k, v = tap.raw[i]["qkv"]
            g, beta = tap.raw[i]["gb"]
            t0 = time.time()
            q64, k64 = qt.gdn_prepare_qk(q.double(), k.double())
            truth, _ = qt.gdn_recurrent(qt.expand_k_heads(q64, Hv).transpose(0, 1),
                                        qt.expand_k_heads(k64, Hv).transpose(0, 1),
                                        v.double().transpose(0, 1), g.double().t(), beta.double().t())
            t_truth = time.time() - t0
            base = rel(bf16_round(truth), truth)
            gmin = float(g.min())
            res = {"id": r["id"], "L": r["L"], "layer": i, "bf16_round_rel": base, "truth_seconds": round(t_truth, 1),
                   "g_min": gmin, "beta_max": float(beta.max())}
            pq, pk, pv, pg, pb = tap.prepared[i]
            # 뒤의 gated RMSNorm은 (head, 토큰)마다 o를 RMS로 나눈다. RMS가 작은 자리는 상대 오차가 커져도
            # 정규화 뒤에 그대로 드러난다. 정규화한 값의 오차와 (head, 토큰)별 최악값을 같이 본다.
            t_rms = truth.pow(2).mean(-1).sqrt()                                  # [Hv, L]
            nt = truth / (t_rms[..., None] ** 2 + 1e-6).sqrt()
            res["o_rms_min"] = float(t_rms.min())
            res["o_rms_median"] = float(t_rms.median())
            res["frac_o_rms_below_1e-3_of_median"] = float((t_rms < 1e-3 * t_rms.median()).double().mean())
            for C in (64, 128):
                o, _ = qt.gdn_chunk(pq, pk, pv, pg, pb, chunk=C)
                res[f"ours_C{C}"] = rel(o, truth)
                od = o.double()
                no = od / (od.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
                tok = (od - truth).norm(dim=-1) / truth.norm(dim=-1).clamp_min(1e-300)
                w = int(tok.argmax())
                res[f"ours_C{C}_normed"] = rel(no, nt)
                res[f"ours_C{C}_worst_head_token_rel"] = float(tok.reshape(-1)[w])
                res[f"ours_C{C}_worst_at_rms"] = float(t_rms.reshape(-1)[w])
                ho, _ = hfm.torch_chunk_gated_delta_rule(q[None].float(), k[None].float(), v[None].float(),
                                                         g=g[None].float(), beta=beta[None].float(), chunk_size=C,
                                                         use_qk_l2norm_in_kernel=True)
                hd = ho[0].transpose(0, 1).double()
                res[f"hf_C{C}"] = rel(hd, truth)
                res[f"hf_C{C}_normed"] = rel(hd / (hd.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt(), nt)
            res["ours_C64_over_hf_C64"] = res["ours_C64"] / res["hf_C64"]
            res["pass"] = bool(ok(res["ours_C64"], 1.5 * base) and ok(res["ours_C128"], 1.5 * base))
            rows.append(res)
            log(f"{r['id']:>8} L {r['L']:>5} layer {i:>2}: vs fp64  ours C64 {res['ours_C64']:.3e} C128 {res['ours_C128']:.3e}"
                f" | HF C64 {res['hf_C64']:.3e} C128 {res['hf_C128']:.3e} | bf16 rounding {base:.3e}"
                f" | g min {gmin:.3g}  {'PASS' if res['pass'] else 'FAIL'}  (truth {t_truth:.0f}s)")
            log(f"{'':>34} after per-head RMS norm: ours C64 {res['ours_C64_normed']:.3e} HF C64 {res['hf_C64_normed']:.3e}"
                f" | worst (head, token) rel {res['ours_C64_worst_head_token_rel']:.3e} at o RMS"
                f" {res['ours_C64_worst_at_rms']:.3e} (median {res['o_rms_median']:.3e}, min {res['o_rms_min']:.3e})")
    write_json(OUT / "core.json", {"env": env_info(), "rows": rows, "pass": all(x["pass"] for x in rows),
                                   "note": "truth = fp64 L2 norm + fp64 token recurrence on the same conv outputs"})


# --------------------------------------------------------------------------- 일부러 틀린 구현

# (이름, 바꿀 소스 조각, 바꿀 내용, 무엇이 틀렸는가). 조각은 qwen35_text.py에 정확히 한 번 있어야 한다.
MUTANTS = [
    ("rope_pairs_interleaved",
     "rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)",
     "rot = torch.stack([-xr[..., 1::2], xr[..., 0::2]], dim=-1).reshape(xr.shape)",
     "부분 RoPE 짝을 (i, i+r/2) 대신 (2i, 2i+1)로"),
    ("rope_direction",
     "rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)",
     "rot = torch.cat([xr[..., half:], -xr[..., :half]], dim=-1)",
     "RoPE 회전 방향 반대"),
    ("rope_all_dims",
     "cos, sin = rope_tables(L, c.rotary_dim, c.rope_theta)",
     "cos, sin = rope_tables(L, c.head_dim, c.rope_theta)",
     "부분 RoPE를 head 전체 RoPE로(짝 i, i+dh/2, 주파수도 dh 기준)"),
    ("gdn_head_share_mod",
     "return x[:, torch.arange(v_heads) // rep]",
     "return x[:, torch.arange(v_heads) % x.shape[1]]",
     "GDN v head h가 k head h mod Hk를 씀(h // 2가 맞다)"),
    ("q_gate_not_interleaved",
     "v = w.view(heads, 2, head_dim, w.shape[-1])",
     "v = w.view(2, heads, head_dim, w.shape[-1]).transpose(0, 1)",
     "q·gate 행을 head마다 교차가 아니라 [q 전부 | gate 전부]로 읽음"),
    ("q_gate_swapped",
     "return v[:, 0].reshape(heads * head_dim, -1).contiguous(), v[:, 1].reshape(heads * head_dim, -1).contiguous()",
     "return v[:, 1].reshape(heads * head_dim, -1).contiguous(), v[:, 0].reshape(heads * head_dim, -1).contiguous()",
     "head 안에서 q와 gate를 뒤바꿈"),
    ("gqa_mod",
     "return torch.arange(heads) // (heads // kv_heads)",
     "return torch.arange(heads) % kv_heads",
     "full attention q head h가 kv head h mod 4를 씀"),
    ("zc_norm_plain_w",
     "return (y * scale).to(out_dtype)",
     "return (y * (scale - 1.0)).to(out_dtype)",
     "0 중심 RMSNorm에서 (1 + w) 대신 w"),
    ("decay_sign",
     "return -torch.exp(a_log.to(a.dtype)) * F.softplus(a + dt_bias.to(a.dtype))",
     "return torch.exp(a_log.to(a.dtype)) * F.softplus(a + dt_bias.to(a.dtype))",
     "GDN log 감쇠 부호 반대"),
    ("conv_taps_reversed",
     "sh = K - 1 - j",
     "sh = j",
     "causal conv 탭 순서 반대"),
    ("beta_const",
     "beta = torch.sigmoid(b)",
     "beta = torch.ones_like(b)",
     "β 상수(1)"),
    ("chunk_mask_open",
     "incl = idx[:, None] >= idx[None, :]",
     "incl = torch.ones(C, C, dtype=torch.bool)",
     "청크 안 causal 마스크를 엶(s ≤ r 조건 없음)"),
    ("chunk_state_no_decay",
     "s_mat = c_dec[:, j, None, None] * s_mat + k_dec[:, j].transpose(-1, -2) @ u_t",
     "s_mat = s_mat + k_dec[:, j].transpose(-1, -2) @ u_t",
     "청크 사이 상태에 e^{Γ_C} 감쇠 빠짐(청크 둘 이상에서만 드러남)"),
    ("gated_norm_one_centered",
     "y = w * y",
     "y = (1.0 + w) * y",
     "GDN gated RMSNorm 가중치를 0 중심으로 읽음"),
    ("l2norm_k_missing",
     "    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + eps)\n",
     "",
     "GDN k의 L2 정규화 빠짐"),
]


def module_from_source(modname: str, src: str):
    """소스 문자열을 새 모듈로 실행한다(디스크의 파일은 건드리지 않는다)."""
    mod = types.ModuleType(modname)
    mod.__file__ = f"<{modname}>"
    sys.modules[modname] = mod  # dataclass가 모듈을 찾는다
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def mutant_module(name: str):
    src = Path(qt.__file__).read_text(encoding="utf-8")
    for n, old, new, _ in MUTANTS:
        if n == name:
            if src.count(old) != 1:
                raise RuntimeError(f"mutant {name}: snippet occurs {src.count(old)} times")
            return module_from_source(f"qwen35_text_mutant_{name}", src.replace(old, new))
    raise KeyError(name)


def cmd_wrong(args):
    prompts = load_prompts(args.ids)
    cfg, state = qt.load_weights(TE_DIR, torch.float32)
    log("weights loaded")
    refs = {r["id"]: cache_ref(r) for r in prompts}
    names = [m[0] for m in MUTANTS] if not args.only else args.only.split(",")
    src0 = Path(qt.__file__).read_text(encoding="utf-8")
    stale = [n for n, old, _, _ in MUTANTS if src0.count(old) != 1]
    if stale:
        raise SystemExit(f"mutant snippets not found exactly once: {stale}")
    missing = [r["id"] for r in prompts if refs[r["id"]][1] is None]
    if missing:
        raise SystemExit(f"no per-layer C32 for {missing}; run hf --dtype fp32 --layers first")
    rows = []
    # 대조군: 고치지 않은 소스를 같은 방법(소스 → 모듈)으로 실행하면 통과해야 한다.
    for name in ["(none)"] + names:
        if name == "(none)":
            mod = module_from_source("qwen35_text_copy", Path(qt.__file__).read_text(encoding="utf-8"))
            what = "고치지 않은 사본(대조군, 통과해야 한다)"
        else:
            mod = mutant_module(name)
            what = next(m[3] for m in MUTANTS if m[0] == name)
        model = mod.Qwen35Text(cfg, state, dtype=torch.float32)
        for r in prompts:
            ref_final, ref_layers = refs[r["id"]]
            t0 = time.time()
            with torch.inference_mode():
                tap = LayerTap()
                out = model.forward(torch.tensor(r["ids"]), tap=tap)
            m = compare(out, ref_final)
            lr = layer_rels(tap.stacked(), ref_layers) if ref_layers is not None else []
            first_bad = next((i for i, x in enumerate(lr) if not ok(x, args.tol)), None)
            caught = not (m["finite"] and ok(m["rel"], args.tol) and all(ok(x, args.tol) for x in lr))
            expect_caught = name != "(none)"
            rows.append({"mutant": name, "what": what, "id": r["id"], "L": r["L"], "final_rel": m["rel"],
                         "finite": m["finite"], "layers_max_rel": max(lr) if lr else None,
                         "first_failing_layer_index": first_bad, "caught": caught, "control": not expect_caught})
            log(f"{name:>24} {r['id']:>6} L {r['L']:>4}: final rel {m['rel']:.3e}  first bad layer idx {first_bad}"
                f"  {'FAIL (caught)' if caught else 'PASS (not caught by this prompt)'}"
                f"  {time.time() - t0:.1f}s")
        del model
    by = {}
    for row in rows:
        by.setdefault(row["mutant"], []).append(row["caught"])
    summary = {k: any(v) for k, v in by.items()}
    all_ok = (not summary["(none)"]) and all(v for k, v in summary.items() if k != "(none)")
    write_json(OUT / "wrong.json", {"env": env_info(), "tol": args.tol, "rows": rows,
                                    "caught_by_any_prompt": summary, "all_as_expected": all_ok})
    log(f"wrong: control passes = {not summary['(none)']}, mutants caught = "
        f"{sum(v for k, v in summary.items() if k != '(none)')}/{len(summary) - 1}")
    # GDN 핵심 단독 변이(청크 꼴만 고친 것)
    core_inputs = None
    core_rows_all = []
    if args.core_id:
        rc = load_prompts(args.core_id)[0]
        mod0 = module_from_source("qwen35_text_copy2", Path(qt.__file__).read_text(encoding="utf-8"))
        model = mod0.Qwen35Text(cfg, state, dtype=torch.float32)
        core_inputs = capture_core_inputs(model, rc, [int(x) for x in args.core_layers.split(",")]).prepared
        del model
        for name in ("chunk_mask_open", "chunk_state_no_decay"):
            mod = mutant_module(name)
            rows_c = core_rows(mod, core_inputs, f"core_{name}", 1.5)
            for x in rows_c:
                x["caught"] = not x["pass"]
            core_rows_all += rows_c
        doc = json.loads((OUT / "wrong.json").read_text())
        doc["core_rows"] = core_rows_all
        doc["core_prompt"] = rc["id"]
        write_json(OUT / "wrong.json", doc)
    if not all_ok:
        sys.exit(1)


# --------------------------------------------------------------------------- env


def cmd_env(args):
    info = env_info()
    for k, v in info.items():
        log(f"{k}: {v}")
    if info["fla"] or info["causal_conv1d"]:
        log("ERROR: fla or causal_conv1d is installed")
        sys.exit(1)
    write_json(OUT / "env.json", info)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("env")
    a = sp.add_parser("tokenize")
    a.add_argument("--prompts", default=None, help="R-T4 moss_prompts.json (없으면 임시 묶음)")
    a = sp.add_parser("hf")
    a.add_argument("--dtype", choices=("fp32", "bf16"), required=True)
    a.add_argument("--ids", default=None)
    a.add_argument("--layers", default=LAYER_IDS)
    a = sp.add_parser("equiv")
    a.add_argument("--ids", default="L:10,62,512,4096")
    a.add_argument("--ref", choices=("live", "cache"), default="live")
    a.add_argument("--chunks", default="64,128")
    a.add_argument("--fp64-ids", default="L:10,62")
    a.add_argument("--tol", type=float, default=1e-5)
    a.add_argument("--out", default="equiv.json")
    a.add_argument("--fp64", action="store_true", help="우리 구현 fp64를 심판으로 함께 돌린다")
    a.add_argument("--fp64-factor", type=float, default=1.5)
    a.add_argument("--gate", choices=("literal", "arbiter"), default="literal",
                   help="종료 코드: literal = 모든 줄 rel <= tol, arbiter = 문턱을 넘은 줄은 fp64 심판 통과로 대신")
    a = sp.add_parser("pad")
    a.add_argument("--ids", default="L:10,62,300")
    a.add_argument("--bucket", type=int, default=128)
    a.add_argument("--chunks", default="64,128")
    a.add_argument("--tol", type=float, default=1e-6)
    a.add_argument("--dtype", choices=("fp32", "fp64"), default="fp32",
                   help="fp64면 반올림 잡음이 사라져 채움의 누출만 남는다")
    a = sp.add_parser("stats")
    a.add_argument("--ids", default=None)
    a = sp.add_parser("bf16")
    a.add_argument("--ids", default=None)
    a.add_argument("--no-ours", action="store_true")
    a = sp.add_parser("core")
    a.add_argument("--ids", default="L:512,4096")
    a.add_argument("--layers", default="0,9,13,28")
    a = sp.add_parser("wrong")
    a.add_argument("--ids", default="L:62,512")
    a.add_argument("--only", default=None)
    a.add_argument("--tol", type=float, default=1e-5)
    a.add_argument("--core-id", default="L:512")
    a.add_argument("--core-layers", default="0,12,28")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"== te_ref {args.cmd}  threads {torch.get_num_threads()}  out {OUT}")
    t0 = time.time()
    {"env": cmd_env, "tokenize": cmd_tokenize, "hf": cmd_hf, "equiv": cmd_equiv, "pad": cmd_pad,
     "stats": cmd_stats, "bf16": cmd_bf16, "core": cmd_core, "wrong": cmd_wrong}[args.cmd](args)
    log(f"== done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
