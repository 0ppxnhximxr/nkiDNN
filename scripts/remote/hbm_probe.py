"""T-T2: 논리 코어 하나가 쓸 수 있는 HBM(장치 메모리)을 잰다. 인스턴스에서 실행한다.

    # 비파괴: 드라이버·런타임이 알려 주는 값만 읽는다(런타임은 내 코어에서만 시작한다)
    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh 2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/te/remote/hbm_probe.py info
    # 할당 시험: 실패할 때까지 채운다. 칩을 독점하는 성능 잠금 안에서만 부른다(스펙 판정 30)
    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh --perf 2 bash ~/nkidnn/remote/run.sh \
        ~/nkidnn/te/remote/hbm_probe.py alloc --shapes ~/nkidnn/out/te/lm_shapes.json

info: neuron-ls의 장치 메모리, sysfs의 물리 코어별 장치 메모리 사용량(분류별 present/peak), 런타임의
      vNC 메모리 한도(torch.neuron.mem_get_info = nrt_get_vnc_memory_stats의 bytes_limit, 활성 LNC로 환산).
alloc: (1) neuron 텐서를 1 GiB씩 더 잡아 실패할 때까지, 그다음 64 MiB씩 더 잡아 한도를 좁힌다(실패 오류 원문
       기록). (2) 모두 놓고, 텍스트 인코더 언어 모델 가중치와 같은 shape의 bf16 텐서(--shapes, 임베딩 제외)를
       잡은 뒤 같은 방법으로 남는 양을 잰다. 각 단계 전후로 모든 물리 코어의 sysfs 사용량을 남겨 다른 코어의
       메모리가 바뀌지 않았는지 본다. 잡은 메모리는 0으로 채워 실제로 쓰이게 한다.
결과: ~/nkidnn/out/te/hbm_<mode>.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import time
from pathlib import Path

SYS = Path("/sys/devices/virtual/neuron_device/neuron0")
OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))
GIB = 1 << 30
MIB = 1 << 20


def log(*a):
    print(*a, flush=True)


def sysfs_mem() -> dict:
    """물리 코어별 장치 메모리 사용량(분류별 present, peak 바이트)."""
    res = {}
    for core in sorted(SYS.glob("neuron_core*"), key=lambda p: int(p.name[len("neuron_core"):])):
        d = core / "stats" / "memory_usage" / "device_mem"
        row = {}
        for cat in sorted(p for p in d.iterdir() if p.is_dir()):
            vals = {}
            for k in ("present", "peak", "total"):
                f = cat / k
                if f.exists():
                    try:
                        vals[k] = int(f.read_text().strip())
                    except ValueError:
                        vals[k] = f.read_text().strip()
            row[cat.name] = vals
        for k in ("present", "peak", "total"):
            f = d / k
            if f.exists():
                try:
                    row["_" + k] = int(f.read_text().strip())
                except ValueError:
                    row["_" + k] = f.read_text().strip()
        res[core.name] = row
    return res


def sysfs_present_by_core(snap: dict) -> dict:
    return {c: sum(v.get("present", 0) for k, v in row.items() if not k.startswith("_") and isinstance(v, dict))
            for c, row in snap.items()}


def neuron_ls() -> dict:
    try:
        out = subprocess.run(["neuron-ls", "--json-output"], capture_output=True, text=True, timeout=60).stdout
        d = json.loads(out)[0]
        return {"memory_size": d.get("memory_size"), "nc_count": d.get("nc_count"),
                "logical_neuroncore_config": d.get("logical_neuroncore_config"),
                "processes": [{"pid": p.get("pid"), "command": (p.get("command") or "")[:200]}
                              for p in d.get("neuron_processes") or []]}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def runtime_info(torch):
    import torch_neuronx  # noqa: F401
    free, total = torch.neuron.mem_get_info()
    st = torch.neuron.memory_stats()
    keep = {k: v for k, v in st.items() if k.endswith((".current", ".peak")) and ".all." in k}
    return {"mem_get_info_free": free, "mem_get_info_total": total,
            "free_gib": free / GIB, "total_gib": total / GIB, "allocator": keep}


def fill_until_fail(torch, dev, chunk: int, hold: list, cap_bytes: int | None = None) -> tuple[int, str | None]:
    """chunk 바이트씩 bf16 텐서를 잡아 0으로 채운다. 실패하면 (잡은 바이트, 오류 원문)."""
    got = 0
    while cap_bytes is None or got + chunk <= cap_bytes:
        try:
            t = torch.empty(chunk // 2, dtype=torch.bfloat16, device=dev)
            t.zero_()
            torch.neuron.synchronize()
            hold.append(t)
            got += chunk
        except Exception as e:  # noqa: BLE001
            return got, f"{type(e).__name__}: {e}"[:4000]
    return got, None


def measure_free(torch, dev, label: str) -> dict:
    """1 GiB씩, 그다음 64 MiB씩 채워 실패 지점까지. 잡은 것은 놓지 않고 돌려준다(호출한 쪽이 놓는다)."""
    hold: list = []
    t0 = time.time()
    big, err_big = fill_until_fail(torch, dev, GIB, hold)
    small, err_small = fill_until_fail(torch, dev, 64 * MIB, hold)
    sec = time.time() - t0
    info = runtime_info(torch)
    res = {"label": label, "gib_chunks_bytes": big, "mib64_chunks_bytes": small,
           "total_bytes": big + small, "total_gib": (big + small) / GIB,
           "error_at_1gib": err_big, "error_at_64mib": err_small, "seconds": round(sec, 1),
           "runtime_after": info}
    log(f"[{label}] filled {res['total_gib']:.3f} GiB ({big / GIB:.0f} GiB + {small / MIB:.0f} MiB) in {sec:.1f}s;"
        f" runtime free {info['free_gib']:.3f} / total {info['total_gib']:.3f} GiB")
    log(f"[{label}] error at 1 GiB step: {(err_big or '')[:600]}")
    return res, hold


def release(torch, hold: list):
    hold.clear()
    gc.collect()
    torch.neuron.synchronize()
    torch.neuron.empty_cache()


def cmd_info(args):
    import torch
    res = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES"),
           "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "neuron_ls": neuron_ls(),
           "sysfs_before": sysfs_mem()}
    res["runtime"] = runtime_info(torch)
    res["sysfs_after_runtime_init"] = sysfs_mem()
    before = sysfs_present_by_core(res["sysfs_before"])
    after = sysfs_present_by_core(res["sysfs_after_runtime_init"])
    res["present_delta_by_core"] = {c: after[c] - before[c] for c in before}
    r = res["runtime"]
    log(f"neuron-ls memory_size {res['neuron_ls'].get('memory_size')} B"
        f" = {res['neuron_ls'].get('memory_size', 0) / GIB:.2f} GiB, nc_count {res['neuron_ls'].get('nc_count')}")
    log(f"runtime vNC limit (mem_get_info total) {r['mem_get_info_total']} B = {r['total_gib']:.3f} GiB,"
        f" free {r['free_gib']:.3f} GiB")
    log(f"sysfs present delta by physical core after runtime init: {res['present_delta_by_core']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hbm_info.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT / 'hbm_info.json'}")


def cmd_alloc(args):
    import torch
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    res = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES"),
           "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"), "neuron_ls_before": neuron_ls(),
           "sysfs_before": sysfs_mem()}
    res["runtime_start"] = runtime_info(torch)
    log(f"start: runtime total {res['runtime_start']['total_gib']:.3f} GiB, free {res['runtime_start']['free_gib']:.3f}")
    empty, hold = measure_free(torch, dev, "empty")
    res["empty"] = empty
    res["sysfs_at_full_empty"] = sysfs_mem()
    release(torch, hold)
    res["runtime_after_release"] = runtime_info(torch)

    shapes = json.loads(Path(os.path.expanduser(args.shapes)).read_text())
    weights = []
    t0 = time.time()
    nbytes = 0
    for name, (dtype, shape) in sorted(shapes["tensors"].items()):
        t = torch.zeros(*shape, dtype=torch.bfloat16, device=dev)
        weights.append(t)
        nbytes += 2 * math.prod(shape)
    torch.neuron.synchronize()
    res["weights"] = {"tensors": len(weights), "bytes": nbytes, "gib": nbytes / GIB,
                      "seconds": round(time.time() - t0, 1), "runtime_after": runtime_info(torch)}
    log(f"allocated LM weights: {len(weights)} tensors, {nbytes / GIB:.3f} GiB;"
        f" runtime free {res['weights']['runtime_after']['free_gib']:.3f} GiB")
    after_w, hold = measure_free(torch, dev, "after_lm_weights")
    res["after_lm_weights"] = after_w
    res["sysfs_at_full_weights"] = sysfs_mem()
    release(torch, hold)
    weights.clear()
    release(torch, [])
    res["sysfs_after"] = sysfs_mem()
    res["neuron_ls_after"] = neuron_ls()
    before = sysfs_present_by_core(res["sysfs_before"])
    full = sysfs_present_by_core(res["sysfs_at_full_empty"])
    res["present_delta_at_full_by_core"] = {c: full[c] - before[c] for c in before}
    log(f"sysfs present delta at full (empty case) by physical core: "
        f"{ {c: round(v / GIB, 3) for c, v in res['present_delta_at_full_by_core'].items()} } GiB")
    res["summary"] = {
        "usable_empty_gib": empty["total_gib"],
        "lm_weights_gib": nbytes / GIB,
        "usable_after_lm_weights_gib": after_w["total_gib"],
        "runtime_total_gib": res["runtime_start"]["total_gib"],
    }
    log(f"summary: {res['summary']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hbm_alloc.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT / 'hbm_alloc.json'}")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("info")
    a = sp.add_parser("alloc")
    a.add_argument("--shapes", default="~/nkidnn/out/te/lm_shapes.json")
    args = p.parse_args()
    {"info": cmd_info, "alloc": cmd_alloc}[args.cmd](args)


if __name__ == "__main__":
    main()
