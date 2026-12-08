"""L-T7 판정 요약: ~/nkidnn/out/moss/l_t7/img/*.json(생성 결과) -> ~/nkidnn/out/moss/l_t7/judge.json.
이미지별 Trn2 대 GPU FP32, GPU BF16 대 FP32, 비율, 유한 여부, 스텝 시간과 해상도별·전체 비율 기하평균."""
import glob
import json
import math
import os

D = os.path.expanduser("~/nkidnn/out/moss/l_t7")
rows = []
for f in sorted(glob.glob(os.path.join(D, "img", "*.json"))):
    r = json.load(open(f))
    rows.append({k: r.get(k) for k in ("image", "L", "bucket", "trn2_vs_fp32", "gpu_bf16_vs_fp32", "ratio",
                                       "trn2_vs_gpu_bf16", "finite", "step_ms_first", "step_ms_median",
                                       "step_ms_last10_mean", "wall_s", "text_path_s", "size_limit_gb",
                                       "loadavg_before")} | {"file": os.path.basename(f),
                                                             "power": r.get("power", {}).get("temp_max") and {
                                                                 k: r["power"].get(k) for k in
                                                                 ("temp_max", "temp_median", "throttle_logical1",
                                                                  "throttle_logical2")}})


def gm(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


out = {"rows": rows, "n": len(rows)}
for res in ("2048x2048", "1456x1456"):
    sel = [r for r in rows if res in (r["image"] or "")]
    out[res] = {"n": len(sel), "ratio_geomean": gm([r["ratio"] for r in sel]),
                "ratios": [round(r["ratio"], 4) for r in sel if r["ratio"] is not None],
                "all_finite": all(r["finite"] for r in sel), "images": [r["image"] for r in sel]}
out["all"] = {"ratio_geomean": gm([r["ratio"] for r in rows]), "all_finite": all(r["finite"] for r in rows)}
with open(os.path.join(D, "judge.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
