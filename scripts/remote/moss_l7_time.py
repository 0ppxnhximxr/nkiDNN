"""L-T7 1(자세히): MOSS 2048² 조건 통과(16512토큰, stages + head 묶음)의 시간을 어디서 잃는지 나눈다. corerun --perf 안에서.

A 이어 돌리기: 칩이 쉰 상태에서 power_probe를 먼저 켜고 조건 통과를 첫 통과(커널 적재 포함)부터 이어서 n번 낸다. 통과마다
  시작·끝 시각을 적어 그 구간의 스로틀(물리 코어 0·1의 평균값/255)과 온도 최대를 맞춘다.
B 단계별(동기화): 조건 통과 하나를 단계 호출마다 동기화하며 호스트 시간으로 나눈다. 어텐션은 head 묶음 논리를 여기서 다시
  짜서(stage_calls.head_group_call과 같은 순서) 뷰 만들기, 묶음 호출(런타임의 v 열 복사 포함), 잇기를 따로 잰다.
C 장치 처리 시간: B에서 잡은 블록 13(빠른 경로, 4묶음)과 블록 40(일반 경로, 6묶음)의 단계 호출 인자로 같은 커널을 동기화
  없이 R번 이어 내고 나눈다(호스트 발행이 장치 실행에 겹친 값 = 커널 하나의 장치 시간에 가깝다). 어텐션 묶음은 v 열
  뷰(연속 아님)와 미리 연속으로 만든 v를 둘 다 재서 런타임 복사 몫을 낸다. 명시적 열 복사와 잇기(torch.cat)도 잰다.
  통과 하나의 장치 합 = 호출 수 × 처리 시간. 이어 낸 통과 시간 - 장치 합 = 커널 사이 틈(전환·호스트 일).
인자: 출력 json, A의 통과 수, C의 반복 수.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.environ["NKIDNN_SRC"], "scripts", "remote"))
import moss_trn2_common as mc  # noqa: E402
import moss_trn2_pass as mp  # noqa: E402

import torch  # noqa: E402

out_path = sys.argv[1]
n_cont = int(sys.argv[2]) if len(sys.argv) > 2 else 12
R = int(sys.argv[3]) if len(sys.argv) > 3 else 10
IMAGE, STEP, PID = "p062_2048x2048_s4003", 25, "p062"
D, F, HID, LAT = 3072, 3072, 8192, 128
PEAK = 157.2e12
PROBE = os.path.expanduser("~/nkidnn/remote/power_probe.py")
PHYS = (0, 1)                       # 논리 코어 3 = 물리 코어 0, 1(die 0)


def sync():
    torch.neuron.synchronize()


def kname(k):
    f = getattr(k, "func", k)
    return getattr(f, "__name__", str(k))


runner, dev = mp.chip_runner("shared", 128)
w = runner.wiring
cap = mc.load_capture(IMAGE)
si = cap["steps"].index(STEP)
x, t = cap["x"][si], cap["timesteps"][si].reshape(1)
HW = int(x.shape[-2]) * int(x.shape[-1])
ctx = mp._contexts(w, PID)["cond"]
N = HW + ctx.bucket.length
res = {"image": IMAGE, "step": STEP, "tokens_computed": N, "cores": os.environ.get("NEURON_RT_VISIBLE_CORES")}

# ---- A: 이어 돌리기(쉰 칩에서 첫 통과부터)
ppath = os.path.splitext(out_path)[0] + "_power.jsonl"
T0 = time.time()
probe = subprocess.Popen(["python3", PROBE, "--t0", str(T0), "--until", str(T0 + 1200), "--period", "0.1", "--out", ppath])
time.sleep(2.0)
marks = []
for i in range(n_cont):
    a = time.time() - T0
    runner.forward_cpu(x, t, ctx)
    b = time.time() - T0
    marks.append((a, b))
mc.log("A done", [round((b - a) * 1e3, 1) for a, b in marks])

# ---- B: 단계별(동기화)
from nkidnn.kernels.attention2 import attention2_fm  # noqa: E402
from nkidnn.kernels.block_gen import check_kernel_args  # noqa: E402
from nkidnn.spec.head_groups import head_group_views, join_head_groups  # noqa: E402

acc = defaultdict(float)
cnt = defaultdict(int)
captured = {}
cur_block = [None]


def timed(tag, fn, *a, **kw):
    sync()
    t0 = time.perf_counter()
    y = fn(*a, **kw)
    sync()
    acc[tag] += time.perf_counter() - t0
    cnt[tag] += 1
    return y


def make_call(heads, groups):
    def call(kern, *a, **kw):
        check_kernel_args(kern, a, kw)
        name = kname(kern)
        blk = cur_block[0]
        if kern is attention2_fm and groups > 1 and tuple(a[0].shape) == tuple(a[1].shape):
            path = "fast" if kw.get("score_max") is not None else "general"
            views = timed(f"views_{path}", head_group_views, a[0], a[1], a[2], heads, groups, batch=1, lnc=w.lnc)
            outs = []
            for gi, (qg, kg, vg) in enumerate(views):
                ga = (qg, kg, vg, heads // groups) + tuple(a[4:])
                if gi == 0 and blk in (13, 40) and f"attn_{path}" not in captured:
                    captured[f"attn_{path}"] = (kern, ga, dict(kw))
                outs.append(timed(f"kernel:attention2_fm_{path}", kern, *ga, **kw))
            y = timed(f"join_{path}", join_head_groups, outs, batch=1)
            if blk in (13, 40) and f"join_{path}" not in captured:
                captured[f"join_{path}"] = outs
            return y
        if blk == 13 and name not in captured:
            captured[name] = (kern, a, dict(kw))
        return timed("kernel:" + name, kern, *a, **kw)
    return call


calls = {}


def stage_call(seg):
    hit = calls.get(id(seg))
    if hit is None:
        heads = next(h.heads for h in seg.spec.halves if getattr(h, "kind", None) == "self")
        hit = calls[id(seg)] = (seg, make_call(heads, int(seg.head_groups)))
    return hit[1]


orig_block, orig_stage_call = runner._block, runner._stage_call


def timed_block(i, *a, **kw):
    cur_block[0] = i
    return timed("block", orig_block, i, *a, **kw)


runner._block, runner._stage_call = timed_block, stage_call
try:
    sync()
    t0 = time.perf_counter()
    runner.forward_cpu(x, t, ctx)
    pass_synced = time.perf_counter() - t0
finally:
    runner._block, runner._stage_call = orig_block, orig_stage_call

# ---- C: 장치 처리 시간(동기화 없이 R번)


def throughput(fn, *a, **kw):
    fn(*a, **kw)
    sync()
    t0 = time.perf_counter()
    for _ in range(R):
        y = fn(*a, **kw)
    sync()
    del y
    return (time.perf_counter() - t0) / R


tp = {}
for name in ("attn_front_fm", "attn_back_fm", "ffn_glu_fm"):
    k, a, kw = captured[name]
    tp[name] = throughput(k, *a, **kw)
for path in ("fast", "general"):
    k, a, kw = captured[f"attn_{path}"]
    tp[f"attention2_fm_{path}_view_v"] = throughput(k, *a, **kw)
    vc = a[2].contiguous()
    tp[f"attention2_fm_{path}_contig_v"] = throughput(k, a[0], a[1], vc, *a[3:], **kw)
    tp[f"v_column_copy_{path}"] = throughput(lambda v: v.contiguous(), a[2])
    tp[f"join_{path}"] = throughput(join_head_groups, captured[f"join_{path}"], batch=1)
probe.terminate()
probe.wait()

# ---- 정리
rows = []
with open(ppath) as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass


def window(a, b):
    part = [r for r in rows if a <= r["t"] <= b]
    thr = [r["throttle"][p][1] for r in part for p in PHYS
           if isinstance(r.get("throttle"), list) and p < len(r["throttle"]) and isinstance(r["throttle"][p], list)]
    tmp = [max(r["temp_c"]) for r in part if r.get("temp_c")]
    return {"throttle_mean": round(statistics.mean(thr), 1) if thr else None,
            "throttle_min": min(thr) if thr else None, "temp_max": max(tmp) if tmp else None}


res["A_continuous"] = [{"pass": i, "ms": round((b - a) * 1e3, 1), **window(a, b)} for i, (a, b) in enumerate(marks)]
res["A_idle_before"] = window(0, marks[0][0])
cont = [r["ms"] for r in res["A_continuous"][1:]]
n_fast, n_gen = 40, 2
G_fast, G_gen = 4, 6
fl = {"attn_front_fm": 6 * N * D * F, "attention2_fm": 4 * D * N * N, "attn_back_fm": 2 * N * D * F,
      "ffn_glu_fm": 2 * N * (D * 2 * HID + HID * D)}
ideal = {k: 42 * v / PEAK * 1e3 for k, v in fl.items()}
dev_sum = {
    "attn_front_fm": 42 * tp["attn_front_fm"] * 1e3,
    "attention_fast_groups": n_fast * G_fast * tp["attention2_fm_fast_view_v"] * 1e3,
    "attention_general_groups": n_gen * G_gen * tp["attention2_fm_general_view_v"] * 1e3,
    "attn_back_fm": 42 * tp["attn_back_fm"] * 1e3,
    "ffn_glu_fm": 42 * tp["ffn_glu_fm"] * 1e3,
    "join": (n_fast * tp["join_fast"] + n_gen * tp["join_general"]) * 1e3,
}
dev_total = sum(dev_sum.values())
pass_ms = statistics.median(cont)
res["C_device_per_call_ms"] = {k: round(v * 1e3, 3) for k, v in tp.items()}
res["C_v_runtime_copy_per_pass_ms"] = round(
    (n_fast * G_fast * (tp["attention2_fm_fast_view_v"] - tp["attention2_fm_fast_contig_v"])
     + n_gen * G_gen * (tp["attention2_fm_general_view_v"] - tp["attention2_fm_general_contig_v"])) * 1e3, 1)
res["C_device_sum_per_pass_ms"] = {k: round(v, 1) for k, v in dev_sum.items()}
res["C_device_total_ms"] = round(dev_total, 1)
res["pass_ms_continuous_median"] = pass_ms
res["pass_ms_continuous_min"] = min(cont)
res["gaps_ms"] = round(pass_ms - dev_total, 1)
res["ideal_ms"] = {k: round(v, 1) for k, v in ideal.items()}
res["ideal_total_ms"] = round(sum(ideal.values()) + 2 * 2 * LAT * D * HW / PEAK * 1e3, 1)
res["B_synced"] = {"pass_ms": round(pass_synced * 1e3, 1),
                   "per_pass_ms": {k: round(v * 1e3, 1) for k, v in acc.items()}, "calls": dict(cnt)}
mc.log(json.dumps({k: res[k] for k in ("A_continuous", "C_device_per_call_ms", "C_device_sum_per_pass_ms",
                                       "C_device_total_ms", "gaps_ms", "C_v_runtime_copy_per_pass_ms")})[:3000])
mc.write_json(out_path, res)
