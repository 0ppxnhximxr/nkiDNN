"""ComfyUI 노드(comfyui/nkidnn_trn2) 검증 드라이버. Trn2 인스턴스에서 실행한다.

떠 있는 ComfyUI 서버(comfyui/run_comfyui_trn2.sh)에 HTTP API(/prompt, /history)로 워크플로를 넣고, 끝나면 SaveLatent가
저장한 latent를 읽어 스크립트 경로(11_generate_trn2.py --runner, 같은 구성)의 최종 latent와 대조한다(바이트 동일 여부와
상대 L2). 결과는 json 한 줄로 출력하고 --jsonl 파일에 덧붙인다. 사슬은 scripts/remote/comfy_chain.sh다.

    python 50_comfy_node_check.py wait-server --server http://127.0.0.1:8188
    python 50_comfy_node_check.py run --case A --output-dir <서버의 --output-directory> \
        --reference ~/nkidnn/out/comfy/script/trn2/anima_comfyref_A_latent.pt --jsonl results.jsonl
    python 50_comfy_node_check.py make-lora --out <loras>/nkidnn_synth_r4.safetensors
    python 50_comfy_node_check.py cpu-ref --lora nkidnn_synth_r4.safetensors --loras-dir <loras> --steps 1 --cfg 1 --out x.pt
    python 50_comfy_node_check.py lora-judge --jsonl results.jsonl ...
    python 50_comfy_node_check.py summarize --jsonl results.jsonl --out summary.json

run의 판정(pass):
  --expect ok (기본)   서버가 성공으로 끝내고 latent가 유한하고, --reference가 있으면 바이트 동일. --require-no-build,
                       --require-no-first-call, --require-no-neff, --require-build이 있으면 그 조건도.
  --expect error       서버가 오류로 끝내고 메시지에 --error-contains 문자열이 모두 있고, 서버가 그 뒤에도 응답한다.
  --expect-mismatch    변이 검사: 오류로 끝나거나(출력이 없다) --reference와 바이트가 다르면 pass(변이가 걸렸다).
cpu-ref는 서버 없이 ComfyUI를 라이브러리로 불러 CPU FP32로 같은 그래프를 돈다(합성 LoRA 판정의 기준).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_WORKFLOW = os.path.join(REPO, "comfyui", "workflows", "anima_trn2.json")


# ---------------------------------------------------------------- HTTP

def _http(server, path, data=None, timeout=60):
    url = server.rstrip("/") + path
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "null")
        except ValueError:
            return e.code, None


def server_alive(server):
    try:
        code, _ = _http(server, "/system_stats", timeout=10)
        return code == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def nk_status(server, since=0, hashes=False):
    """hashes: 실행기가 이 프로세스에서 만든 상태의 sha256도 받는다(장치 텐서를 내려받는다. 샘플링 사이에만 부른다)."""
    try:
        code, st = _http(server, f"/nkidnn/status?since={since}" + ("&hashes=1" if hashes else ""), timeout=180)
        return st if code == 200 else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def compact_hashes(h):
    """state_sha256(장치별 dict 목록) -> 장치별 {캐시 이름: '개수:sha 앞 16자'}."""
    if not isinstance(h, list):
        return h
    return [{k: (f"{v['n']}:{v['sha256'][:16]}" if isinstance(v, dict) else v) for k, v in d.items()} for d in h]


# ---------------------------------------------------------------- tensors

def _torch():
    import torch
    return torch


def sha256_tensor(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(-1).view(_torch().uint8).numpy().tobytes()).hexdigest()


def rel_l2(a, b):
    a, b = a.double(), b.double()
    n = b.norm().item()
    return (a - b).norm().item() / n if n else float("inf")


def load_latent_file(path):
    from safetensors.torch import load_file
    return load_file(path)["latent_tensor"].float()


def load_pt_samples(path):
    return _torch().load(path, map_location="cpu", weights_only=False)["samples"].float()


def count_files(root):
    if not root or not os.path.isdir(root):
        return None
    n = 0
    for _, _, files in os.walk(root):
        n += len(files)
    return n


# ---------------------------------------------------------------- workflow

def _by_class(wf, cls):
    ids = [k for k, v in wf.items() if v.get("class_type") == cls]
    if len(ids) != 1:
        raise SystemExit(f"workflow must have exactly one {cls} node (has {len(ids)})")
    return ids[0]


def load_prompts(args):
    prompt, negative, seed = args.prompt, args.negative, args.seed
    if args.prompt_json:
        with open(args.prompt_json, encoding="utf-8") as f:
            entries = json.load(f)
        e = [x for x in entries if x.get("name") == args.prompt_name] if args.prompt_name else entries[:1]
        if not e:
            raise SystemExit(f"prompt {args.prompt_name} not in {args.prompt_json}")
        prompt = e[0]["prompt"]
        negative = e[0].get("negative", negative)
        if seed is None and "seed" in e[0]:
            seed = int(e[0]["seed"])
    return prompt, negative, seed


def build_workflow(args):
    with open(args.workflow, encoding="utf-8") as f:
        wf = json.load(f)
    if not args.with_image:
        for cls in ("SaveImage", "VAEDecode", "VAELoader"):
            for k in [k for k, v in wf.items() if v.get("class_type") == cls]:
                wf.pop(k)
    ks = _by_class(wf, "KSampler")
    nk = _by_class(wf, "NkidnnTrn2Accelerate")
    lat = _by_class(wf, "EmptyLatentImage")
    save = _by_class(wf, "SaveLatent")
    pos_id = wf[ks]["inputs"]["positive"][0]
    neg_id = wf[ks]["inputs"]["negative"][0]
    prompt, negative, seed = load_prompts(args)
    if prompt is not None:
        wf[pos_id]["inputs"]["text"] = prompt
    if negative is not None:
        wf[neg_id]["inputs"]["text"] = negative
    for k, v in (("width", args.width), ("height", args.height), ("batch_size", args.batch)):
        if v is not None:
            wf[lat]["inputs"][k] = v
    for k, v in (("seed", seed), ("steps", args.steps), ("cfg", args.cfg), ("denoise", args.denoise)):
        if v is not None:
            wf[ks]["inputs"][k] = v
    if args.devices is not None:
        wf[nk]["inputs"]["devices"] = args.devices
    if args.residual is not None:
        wf[nk]["inputs"]["residual"] = args.residual
    wf[save]["inputs"]["filename_prefix"] = f"latents/{args.case}"
    if args.lora:
        wf["900"] = {"class_type": "LoraLoaderModelOnly",
                     "inputs": {"model": wf[nk]["inputs"]["model"], "lora_name": args.lora,
                                "strength_model": args.lora_strength}}
        wf[nk]["inputs"]["model"] = ["900", 0]
    if args.hypertile:
        wf["901"] = {"class_type": "HyperTile",
                     "inputs": {"model": [nk, 0], "tile_size": 256, "swap_size": 2, "max_depth": 0,
                                "scale_depth": False}}
        wf[ks]["inputs"]["model"] = ["901", 0]
    if args.bypass_nkidnn:
        wf[ks]["inputs"]["model"] = wf[nk]["inputs"]["model"]
        wf.pop(nk)
    return wf, save


# ---------------------------------------------------------------- subcommands

def cmd_wait_server(args):
    t_end = time.time() + args.timeout
    while time.time() < t_end:
        if server_alive(args.server):
            code, info = _http(args.server, "/object_info/NkidnnTrn2Accelerate", timeout=30)
            ok = code == 200 and bool(info) and "NkidnnTrn2Accelerate" in info
            print(json.dumps({"server": args.server, "alive": True, "node_registered": ok}))
            return 0 if ok else 3
        time.sleep(2)
    print(json.dumps({"server": args.server, "alive": False}))
    return 2


def _messages_error(hist):
    msgs = (hist.get("status") or {}).get("messages") or []
    for kind, data in msgs:
        if kind == "execution_error":
            return f"{data.get('exception_type')}: {data.get('exception_message')}"
    return None


def cmd_run(args):
    out = {"case": args.case, "stage": args.stage or args.case, "expect": "mismatch" if args.expect_mismatch else args.expect}
    wf, save_id = build_workflow(args)
    st0 = nk_status(args.server, 0) or {}
    calls0 = st0.get("calls_total", 0)
    builds0 = len(st0.get("builds", []))
    first0 = len(st0.get("first_calls", []))
    neff0 = count_files(args.neff_cache)
    t0 = time.time()
    code, resp = _http(args.server, "/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=120)
    if code != 200 or not resp or "prompt_id" not in resp:
        out.update(status="rejected", http=code, error=json.dumps(resp)[:2000], pass_=False)
        return finish(args, out)
    pid = resp["prompt_id"]
    out["prompt_id"] = pid
    hist = None
    while time.time() - t0 < args.timeout:
        code, h = _http(args.server, f"/history/{pid}", timeout=60)
        if code == 200 and h and pid in h and (h[pid].get("status") or {}).get("completed") is not None:
            st = h[pid].get("status") or {}
            if st.get("status_str") in ("success", "error") or st.get("completed"):
                hist = h[pid]
                break
        time.sleep(1.0)
    out["elapsed_s"] = round(time.time() - t0, 2)
    if hist is None:
        out.update(status="timeout", pass_=False)
        return finish(args, out)
    out["status"] = (hist.get("status") or {}).get("status_str")
    out["error"] = _messages_error(hist)
    st1 = nk_status(args.server, calls0, hashes=True) or {}
    out["state_sha256"] = compact_hashes(st1.get("state_sha256"))
    calls = [c for c in st1.get("calls", []) if c["i"] >= calls0]
    ms = [c["ms"] for c in calls]
    out["dit"] = {"calls": len(ms), "first3_ms": ms[:3],
                  "steady_median_ms": sorted(ms[3:])[len(ms[3:]) // 2] if len(ms) > 3 else None,
                  "all_median_ms": sorted(ms)[len(ms) // 2] if ms else None,
                  "x_shapes": sorted({str(c["x"]) for c in calls}),
                  "context_shapes": sorted({str(c["context"]) for c in calls})}
    out["builds_new"] = st1.get("builds", [])[builds0:]
    out["first_calls_new"] = st1.get("first_calls", [])[first0:]
    eng = st1.get("engine") or {}
    out["engine"] = {k: eng.get(k) for k in ("devices", "prefer", "options", "runner", "patches_uuid",
                                              "context_builds", "context_shapes")} if eng else None
    neff1 = count_files(args.neff_cache)
    out["neff_new_files"] = None if neff0 is None or neff1 is None else neff1 - neff0
    out["server_alive_after"] = server_alive(args.server)

    lat = None
    if out["status"] == "success":
        files = ((hist.get("outputs") or {}).get(save_id) or {}).get("latents") or []
        if files:
            f0 = files[0]
            path = os.path.join(args.output_dir, f0.get("subfolder", ""), f0["filename"])
            out["latent_file"] = path
            lat = load_latent_file(path)
            out["shape"] = list(lat.shape)
            out["finite"] = bool(_torch().isfinite(lat).all())
            out["latent_sha256"] = sha256_tensor(lat)
            if args.save:
                os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
                _torch().save({"samples": lat, "case": args.case, "prompt_id": pid}, args.save)
                out["saved"] = args.save
    if args.reference and lat is not None:
        ref = load_pt_samples(args.reference)
        out["reference"] = args.reference
        out["reference_sha256"] = sha256_tensor(ref)
        same_shape = tuple(ref.shape) == tuple(lat.shape)
        out["byte_identical"] = bool(same_shape and _torch().equal(ref, lat))
        out["rel_l2"] = rel_l2(lat, ref) if same_shape else None

    if args.expect_mismatch:
        caught_error = out["status"] == "error"
        caught_diff = out.get("byte_identical") is False
        out["caught_by"] = "error" if caught_error else ("mismatch" if caught_diff else None)
        ok = caught_error or caught_diff
    elif args.expect == "error":
        msg = out.get("error") or ""
        missing = [s for s in args.error_contains if s not in msg]
        out["error_missing"] = missing
        ok = out["status"] == "error" and not missing and out["server_alive_after"]
    else:
        ok = out["status"] == "success" and lat is not None and out.get("finite", False)
        if args.reference:
            ok = ok and out.get("byte_identical", False)
        checks = {}
        if args.require_no_build:
            checks["no_build"] = len(out["builds_new"]) == 0
        if args.require_build:
            checks["build"] = len(out["builds_new"]) >= 1
        if args.require_no_first_call:
            checks["no_first_call"] = len(out["first_calls_new"]) == 0
        if args.require_no_neff:
            checks["no_new_neff"] = out["neff_new_files"] == 0
        out["checks"] = checks
        ok = ok and all(checks.values())
    out["pass_"] = bool(ok)
    return finish(args, out)


def finish(args, out):
    out["pass"] = out.pop("pass_", False)
    out["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = json.dumps(out)
    print(line, flush=True)
    if args.jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.jsonl)), exist_ok=True)
        with open(args.jsonl, "a") as f:
            f.write(line + "\n")
    return 0 if out["pass"] else 1


def _import_nkidnn():
    src = os.path.expanduser(os.environ.get("NKIDNN_SRC", REPO))
    if src not in sys.path:
        sys.path.insert(0, src)


def cmd_make_lora(args):
    """Anima용 합성 rank-r LoRA(ComfyUI 일반 형식: diffusion_model.<층>.lora_up/lora_down/alpha).

    대상은 FFN 층(blocks.*.mlp.layer1/layer2)뿐이다. 어텐션 q·k를 바꾸면 블록별 어텐션 상수(점수 상한에서 정한다)가
    달라져 블록 커널을 새로 컴파일해야 하므로 피한다. 층마다 |ΔW|_F = rel x |W|_F가 되게 맞춘다.
    """
    torch = _torch()
    from safetensors import safe_open
    from safetensors.torch import save_file
    _import_nkidnn()
    from nkidnn.models import cosmos_predict2 as cp2
    ckpt = os.path.expanduser(args.checkpoint)
    with safe_open(ckpt, framework="pt") as f:
        # 체크포인트 키의 접두사("net.")를 뗀 이름 -> 원래 키. ComfyUI의 diffusion_model 아래 이름이 뗀 이름과 같다.
        full = cp2.strip_state_dict_prefix({k: k for k in f.keys()})
        names = sorted(k for k in full if re.fullmatch(args.pattern + r"\.weight", k))
        g = torch.Generator().manual_seed(args.seed)
        lora = {}
        for name in names:
            w = f.get_tensor(full[name]).float()
            up = torch.randn(w.shape[0], args.rank, generator=g)
            down = torch.randn(args.rank, w.shape[1], generator=g) / w.shape[1] ** 0.5
            delta = up @ down
            scale = args.rel * w.norm() / delta.norm()
            up = up * scale
            base = "diffusion_model." + name[: -len(".weight")]
            lora[base + ".lora_up.weight"] = up.to(torch.bfloat16).contiguous()
            lora[base + ".lora_down.weight"] = down.to(torch.bfloat16).contiguous()
            lora[base + ".alpha"] = torch.tensor(float(args.rank))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(lora, args.out)
    info = {"out": args.out, "layers": len(names), "rank": args.rank, "rel": args.rel, "pattern": args.pattern,
            "sha256": hashlib.sha256(open(args.out, "rb").read()).hexdigest()}
    print(json.dumps(info))
    return 0 if names else 1


def cmd_cpu_ref(args):
    """같은 그래프를 서버 없이 CPU FP32로 돈다(ComfyUI 라이브러리, UNETLoader default = CPU에서 FP32)."""
    torch = _torch()
    spec = importlib.util.spec_from_file_location("capture_reference", os.path.join(HERE, "04_capture_reference.py"))
    ref04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref04)
    nodes = ref04.import_comfy()
    import folder_paths
    if args.loras_dir:
        folder_paths.add_model_folder_path("loras", args.loras_dir)
    prompt, negative, seed = load_prompts(args)
    prompt = ref04.PROMPT if prompt is None else prompt
    negative = ref04.NEGATIVE if negative is None else negative
    seed = 42 if seed is None else seed
    t0 = time.time()
    with torch.inference_mode():
        (model,) = nodes.UNETLoader().load_unet(ref04.UNET_NAME, "default")
        dtype = str(model.model.diffusion_model.dtype)
        if args.lora:
            (model,) = nodes.LoraLoaderModelOnly().load_lora_model_only(model, args.lora, args.lora_strength)
        (clip,) = nodes.CLIPLoader().load_clip(ref04.CLIP_NAME, "stable_diffusion")
        (pos,) = nodes.CLIPTextEncode().encode(clip, prompt)
        (neg,) = nodes.CLIPTextEncode().encode(clip, negative)
        (latent,) = nodes.EmptyLatentImage().generate(args.width or 1024, args.height or 1024, args.batch or 1)
        (samples,) = nodes.KSampler().sample(model, seed, args.steps or 1, 1.0 if args.cfg is None else args.cfg,
                                             "euler", "simple", pos, neg, latent, denoise=1.0)
    lat = samples["samples"].detach().float().clone()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"samples": lat, "lora": args.lora, "strength": args.lora_strength, "dit_dtype": dtype}, args.out)
    print(json.dumps({"out": args.out, "dit_dtype": dtype, "shape": list(lat.shape), "sha256": sha256_tensor(lat),
                      "seconds": round(time.time() - t0, 1)}))
    return 0


def _case_lines(jsonl, case):
    rows = []
    with open(jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("case") == case:
                    rows.append(r)
    if not rows:
        raise SystemExit(f"no line for case {case} in {jsonl}")
    return rows[-1]


def cmd_lora_judge(args):
    """합성 LoRA 판정(E). 한 번 통과(1스텝, cfg 1)의 latent로 본다. LoRA가 바꾼 몫을 노드와 CPU FP32에서 각각 구해
    (delta = LoRA 있음 - LoRA 없음) 둘을 대조한다. 두 실행의 bf16 오차는 서로 많이 겹쳐(상관 0.8쯤) delta끼리 빼면
    상쇄되므로, latent 오차(1스텝 x0에서 2% 안팎)보다 작은 LoRA 효과도 가를 수 있다.
      lora_effect      |노드 LoRA - 노드 LoRA 없음| / |노드 LoRA 없음|
      cpu_lora_effect  같은 것을 CPU FP32에서
      delta_err        |노드 delta - CPU delta| / |CPU delta|     LoRA를 무시하면 1, 맞게 반영하면 작다
      err_nolora       |노드 LoRA 없음 - CPU LoRA 없음| / |...|   LoRA 없을 때의 오차 수준
      err_lora         |노드 LoRA - CPU LoRA| / |...|
    pass: delta_err <= 0.5, lora_effect >= 0.5 x cpu_lora_effect, err_lora <= 1.5 x err_nolora, LoRA 실행에서
          실행기를 다시 만들었다(patches 변경). --lora2-case(다른 세기)가 있으면 그 delta도 --cpu-lora2와 같은 기준으로
          보고 실행기를 다시 만들었는지 본다. --expect-fail이면 위 판정이 실패해야 pass다(변이 검사).
    """
    rows = {c: _case_lines(args.jsonl, c) for c in (args.nolora_case, args.lora_case, args.lora2_case) if c}
    t = {c: load_pt_samples(r["saved"]) for c, r in rows.items() if r.get("saved") and r.get("status") == "success"}
    cpu0 = load_pt_samples(args.cpu_nolora)
    cpu1 = load_pt_samples(args.cpu_lora)
    out = {"case": args.case, "stage": args.stage or args.case, "expect": "fail" if args.expect_fail else "ok"}
    n0, n1 = t.get(args.nolora_case), t.get(args.lora_case)
    if n0 is None or n1 is None:
        out.update(pass_=bool(args.expect_fail), error="a node run did not produce a latent",
                   statuses={c: r.get("status") for c, r in rows.items()})
        out["criteria_ok"] = False
        return finish(args, out)
    m = {"lora_effect": rel_l2(n1, n0), "cpu_lora_effect": rel_l2(cpu1, cpu0),
         "delta_err": rel_l2(n1 - n0, cpu1 - cpu0), "err_nolora": rel_l2(n0, cpu0), "err_lora": rel_l2(n1, cpu1)}
    crit = {"lora_applied": m["delta_err"] <= 0.5 and m["lora_effect"] >= 0.5 * m["cpu_lora_effect"],
            "lora_error_level": m["err_lora"] <= 1.5 * m["err_nolora"],
            "lora_run_built_runner": any("patches" in b.get("reason", "") for b in rows[args.lora_case].get("builds_new", []))}
    if args.lora2_case:
        n2 = t.get(args.lora2_case)
        cpu2 = load_pt_samples(args.cpu_lora2) if args.cpu_lora2 else None
        if n2 is not None and cpu2 is not None:
            m["lora2_effect"] = rel_l2(n2, n0)
            m["cpu_lora2_effect"] = rel_l2(cpu2, cpu0)
            m["delta2_err"] = rel_l2(n2 - n0, cpu2 - cpu0)
            m["err_lora2"] = rel_l2(n2, cpu2)
        crit["strength_applied"] = (n2 is not None and cpu2 is not None and m["delta2_err"] <= 0.5
                                    and m["lora2_effect"] >= 0.5 * m["cpu_lora2_effect"])
        crit["strength_rebuilt_runner"] = any("patches" in b.get("reason", "")
                                              for b in rows[args.lora2_case].get("builds_new", []))
    out["metrics"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}
    out["criteria"] = crit
    out["criteria_ok"] = all(crit.values())
    out["pass_"] = (not out["criteria_ok"]) if args.expect_fail else out["criteria_ok"]
    return finish(args, out)


def cmd_summarize(args):
    rows = []
    if os.path.exists(args.jsonl):
        with open(args.jsonl) as f:
            rows = [json.loads(x) for x in f if x.strip()]
    stages = {}
    for r in rows:
        s = stages.setdefault(r.get("stage", r.get("case")), {"pass": True, "cases": []})
        s["pass"] = s["pass"] and bool(r.get("pass"))
        keep = {k: r.get(k) for k in ("case", "pass", "status", "error", "byte_identical", "rel_l2", "elapsed_s",
                                      "dit", "builds_new", "first_calls_new", "neff_new_files", "checks",
                                      "metrics", "criteria", "caught_by", "latent_sha256", "reference_sha256",
                                      "shape", "server_alive_after", "error_missing", "note", "state_sha256",
                                      "gpu", "rows", "failed", "stats", "ratio_skip", "ratio_noskip",
                                      "native_vs_official_max", "vs_official", "text_encoder") if k in r}
        s["cases"].append(keep)
    for name in args.expect_stage or []:
        stages.setdefault(name, {"pass": False, "cases": [], "note": "no result line (stage did not run)"})
    # 기대한 경우(단계:이름)가 줄을 남기지 않았으면 그 단계는 실패다(걸음이 불리지 않았거나 줄을 쓰기 전에 죽었다).
    seen = {r.get("case") for r in rows}
    for spec in getattr(args, "expect_case", None) or []:
        stage, _, case = spec.partition(":")
        if case not in seen:
            s = stages.setdefault(stage, {"pass": False, "cases": []})
            s["pass"] = False
            s["cases"].append({"case": case, "pass": False, "note": "no result line (the case did not run)"})
    # "aux"로 시작하는 단계는 다른 단계의 판정에 쓰는 보조 실행이다(기록만 하고 all_pass에 넣지 않는다).
    judged = {k: v for k, v in stages.items() if not str(k).startswith("aux")}
    summary = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stages": stages,
               "all_pass": bool(judged) and all(s["pass"] for s in judged.values()),
               "logs": args.logs, "jsonl": args.jsonl}
    if args.extra:
        for kv in args.extra:
            k, _, v = kv.partition("=")
            summary.setdefault("extra", {})[k] = v
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"out": args.out, "all_pass": summary["all_pass"],
                      "stages": {k: v["pass"] for k, v in judged.items()}}))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--server", default="http://127.0.0.1:8188")
        sp.add_argument("--jsonl", default=None)
        sp.add_argument("--case", default="case")
        sp.add_argument("--stage", default=None)

    def graph(sp):
        sp.add_argument("--workflow", default=DEFAULT_WORKFLOW)
        sp.add_argument("--prompt", default=None)
        sp.add_argument("--negative", default=None)
        sp.add_argument("--prompt-json", default=None, help="프롬프트 묶음 json(name, prompt, negative, seed)")
        sp.add_argument("--prompt-name", default=None)
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--steps", type=int, default=None)
        sp.add_argument("--cfg", type=float, default=None)
        sp.add_argument("--denoise", type=float, default=None)
        sp.add_argument("--width", type=int, default=None)
        sp.add_argument("--height", type=int, default=None)
        sp.add_argument("--batch", type=int, default=None, help="이미지 수(EmptyLatentImage batch_size)")
        sp.add_argument("--lora", default=None, help="LoraLoaderModelOnly로 걸 LoRA 파일 이름(loras 폴더 기준)")
        sp.add_argument("--lora-strength", type=float, default=1.0)

    sp = sub.add_parser("wait-server")
    sp.add_argument("--server", default="http://127.0.0.1:8188")
    sp.add_argument("--timeout", type=float, default=600)
    sp.set_defaults(fn=cmd_wait_server)

    sp = sub.add_parser("run")
    common(sp)
    graph(sp)
    sp.add_argument("--output-dir", required=True, help="서버의 --output-directory")
    sp.add_argument("--devices", default=None)
    sp.add_argument("--residual", default=None)
    sp.add_argument("--hypertile", action="store_true", help="노드 뒤에 HyperTile(DiT 내부 패치)을 끼운다(F)")
    sp.add_argument("--bypass-nkidnn", action="store_true", help="노드를 빼고 CPU로 돈다(비교용)")
    sp.add_argument("--with-image", action="store_true", help="VAE 복호와 SaveImage를 남긴다(기본은 latent만)")
    sp.add_argument("--reference", default=None, help="스크립트 경로의 latent(.pt, 'samples')")
    sp.add_argument("--save", default=None, help="노드 latent를 .pt로 저장")
    sp.add_argument("--neff-cache", default=os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR"))
    sp.add_argument("--expect", choices=["ok", "error"], default="ok")
    sp.add_argument("--expect-mismatch", action="store_true")
    sp.add_argument("--error-contains", action="append", default=[])
    sp.add_argument("--require-no-build", action="store_true")
    sp.add_argument("--require-build", action="store_true")
    sp.add_argument("--require-no-first-call", action="store_true")
    sp.add_argument("--require-no-neff", action="store_true")
    sp.add_argument("--timeout", type=float, default=3600)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("make-lora")
    sp.add_argument("--checkpoint", default="~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")
    sp.add_argument("--out", required=True)
    sp.add_argument("--rank", type=int, default=4)
    sp.add_argument("--rel", type=float, default=0.12)
    sp.add_argument("--pattern", default=r"blocks\.\d+\.mlp\.layer[12]")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_make_lora)

    sp = sub.add_parser("cpu-ref")
    graph(sp)
    sp.add_argument("--loras-dir", default=None)
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_cpu_ref)

    sp = sub.add_parser("lora-judge")
    common(sp)
    sp.add_argument("--nolora-case", required=True)
    sp.add_argument("--lora-case", required=True)
    sp.add_argument("--lora2-case", default=None)
    sp.add_argument("--cpu-nolora", required=True)
    sp.add_argument("--cpu-lora", required=True)
    sp.add_argument("--cpu-lora2", default=None, help="--lora2-case와 같은 세기의 CPU FP32 기준")
    sp.add_argument("--expect-fail", action="store_true")
    sp.set_defaults(fn=cmd_lora_judge)

    sp = sub.add_parser("summarize")
    sp.add_argument("--jsonl", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--logs", default=None)
    sp.add_argument("--expect-stage", action="append")
    sp.add_argument("--expect-case", action="append", help="'단계:경우 이름'. 그 경우의 줄이 없으면 단계 실패")
    sp.add_argument("--extra", action="append")
    sp.set_defaults(fn=cmd_summarize)

    args = p.parse_args()
    try:
        rc = args.fn(args)
    except Exception as e:  # noqa: BLE001 - 판정 걸음이 죽으면 줄이 없는 것이 아니라 실패 줄이 남아야 한다
        if not (getattr(args, "jsonl", None) and getattr(args, "case", None)):
            raise
        import traceback
        traceback.print_exc()
        rc = finish(args, {"case": args.case, "stage": getattr(args, "stage", None) or args.case, "pass_": False,
                           "error": f"driver crashed: {type(e).__name__}: {e}"})
    sys.exit(rc)


if __name__ == "__main__":
    main()
