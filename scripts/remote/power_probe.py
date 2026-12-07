"""Neuron 드라이버가 sysfs에 내놓는 전력·스로틀·행렬곱 활동 값을 주기적으로 기록한다. 인스턴스에서 실행한다.

    python3 ~/nkidnn/remote/power_probe.py --t0 <epoch> --until <epoch> --out power.jsonl

읽는 값(장치 0):
  stats/hardware/power/utilization       상태, 시각, 그리고 전력 예산 대비 사용률 세 값(%)
  stats/hardware/power/utilization_raw   die별 util_bips
  neuron_core<n>/stats/hardware/ham_throttle/throttle      물리 코어별 스로틀 값(x/255)
  neuron_core<n>/stats/hardware/tensor_engine/pe_cntrs     물리 코어별 행렬곱 활동 카운터
  stats/hardware/temperature             온도 센서 값 두 개
torch나 Neuron 런타임을 쓰지 않으므로 코어를 잡지 않는다.
"""

import argparse
import glob
import json
import re
import time

BASE = "/sys/devices/virtual/neuron_device/neuron0"


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError as err:
        return f"ERR {err}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--until", type=float, required=True)
    p.add_argument("--period", type=float, default=0.25)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cores = sorted(int(re.search(r"neuron_core(\d+)$", d).group(1)) for d in glob.glob(f"{BASE}/neuron_core*"))
    with open(args.out, "w") as f:
        while time.time() < args.until:
            row = {"t": round(time.time() - args.t0, 3)}
            row["power"] = read(f"{BASE}/stats/hardware/power/utilization").strip()
            raw = read(f"{BASE}/stats/hardware/power/utilization_raw").strip().splitlines()[1:]
            row["die_bips"] = [int(line.split(",")[1]) for line in raw if line.count(",") >= 2]
            thr, mm, idle = [], [], []
            for c in cores:
                first = read(f"{BASE}/neuron_core{c}/stats/hardware/ham_throttle/throttle").splitlines()[0]
                m = re.search(r"entries=(\d+) mean=(\d+)/255.*max=(\d+)/255.*min=(\d+)/255", first)
                thr.append([int(v) for v in m.groups()] if m else first[:60])
                lines = read(f"{BASE}/neuron_core{c}/stats/hardware/tensor_engine/pe_cntrs").strip().splitlines()[1:]
                vals = [[int(v) for v in line.split(",")] for line in lines if line.count(",") == 3]
                mm.append(sum(v[1] for v in vals))
                idle.append(sum(v[3] for v in vals))
            temp = read(f"{BASE}/stats/hardware/temperature").split()
            row["temp_c"] = [int(v) for v in temp if v.lstrip("-").isdigit()]   # 칩의 온도 센서 값(섭씨로 읽힌다)
            row["throttle"] = thr      # 코어별 [entries, mean, max, min]
            row["mm_active"] = mm      # 코어별 누적 카운터(행 그룹 합)
            row["idle"] = idle
            f.write(json.dumps(row) + "\n")
            f.flush()
            time.sleep(args.period)


if __name__ == "__main__":
    main()
