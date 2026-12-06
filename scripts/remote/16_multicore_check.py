"""논리 코어 여러 개에 통과를 하나씩 나눠 주는 실행을 시험한다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=1-2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/16_multicore_check.py --cores 2

CFG의 조건·비조건(배치 2)을 배치 1짜리 통과 둘로 쪼개 코어 둘에서 동시에 돌린다. 한 프로세스에서
장치 neuron:0, neuron:1 ... 에 실행기를 하나씩 올리고 세 가지를 잰다: 코어 하나만, 한 스레드에서
차례로 호출, 코어마다 스레드 하나. 여기서 재는 시간은 호스트 시간이다.

측정 결과(Trn2, 1024², 통과 하나 141.6 ms):
  코어 1-2(서로 다른 die): 차례로 164.5 ms, 스레드별 142.7 ms
  코어 0-1(같은 die):      차례로 184 ms,   스레드별 165~188 ms. die 전력 예산을 넘어 스로틀된다.
정식 구현은 nkidnn/models/multicore.py 다.
"""

import argparse
import json
import os
import sys
import threading
import time

import torch
import torch_neuronx
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def rel_l2(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return ((a - b).norm() / b.norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--chain", choices=["none", "half", "block"], default="block")
    p.add_argument("--no-compile-edges", action="store_true")
    p.add_argument("--no-fused-cross", action="store_true")
    args = p.parse_args()

    n = args.cores
    assert torch.neuron.device_count() >= n, f"only {torch.neuron.device_count()} neuron devices visible"
    ref = torch.load(os.path.join(OUT, f"ref_{args.latent}_b2.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    result = {"cores": n, "latent": args.latent, "devices": torch.neuron.device_count(), "chain": args.chain}

    # 코어 i는 샘플 i % 2 를 맡는다(배치 2의 두 샘플을 번갈아).
    runners, inputs = [], []
    with torch.inference_mode():
        for i in range(n):
            dev = f"neuron:{i}"
            s = i % 2
            r = KernelDiT(cp2.build_model(sd, dtype=bf), chain=args.chain,
                          compile_edges=not args.no_compile_edges,
                          fused_cross=not args.no_fused_cross).to(dev)
            x = ref["x"][s:s + 1].to(dev, bf).contiguous()
            t = ref["t"][s:s + 1].to(dev).contiguous()
            kv = r.prepare_context(ref["ctx"][s:s + 1].to(dev, bf).contiguous())
            runners.append(r)
            inputs.append((x, t, kv, s))

        def run_one(i):
            x, t, kv, _ = inputs[i]
            return runners[i](x, t, context_kv=kv)

        def sync_all():
            for i in range(n):
                torch.neuron.synchronize(f"neuron:{i}")

        # 첫 호출: 커널 컴파일(배치 1 shape)
        t0 = time.time()
        outs = [run_one(i) for i in range(n)]
        sync_all()
        result["first_s"] = round(time.time() - t0, 1)

        # (a) 코어 하나만: 배치 1 한 번 통과
        solo = []
        for _ in range(args.iters):
            t0 = time.time()
            run_one(0)
            torch.neuron.synchronize("neuron:0")
            solo.append(round((time.time() - t0) * 1000, 1))
        result["solo_core0_ms"] = sorted(solo)

        # (b) 한 스레드에서 차례로 호출을 내고 한꺼번에 기다린다
        seq = []
        for _ in range(args.iters):
            t0 = time.time()
            outs = [run_one(i) for i in range(n)]
            sync_all()
            seq.append(round((time.time() - t0) * 1000, 1))
        result["all_cores_one_thread_ms"] = sorted(seq)

        # (c) 코어마다 스레드를 하나씩 둔다
        thr = []
        for _ in range(args.iters):
            box = [None] * n

            def work(i):
                with torch.inference_mode():
                    box[i] = run_one(i)
                    torch.neuron.synchronize(f"neuron:{i}")

            t0 = time.time()
            threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            thr.append(round((time.time() - t0) * 1000, 1))
            outs = box
        result["all_cores_threads_ms"] = sorted(thr)

        result["vs_fp32"] = [rel_l2(outs[i], ref["out_fp32"][inputs[i][3]:inputs[i][3] + 1]) for i in range(n)]

    result["fallback_ops"] = sorted(str(op) for op in torch_neuronx.get_fallback_ops())
    print(json.dumps(result, indent=2))
    with open(os.path.join(OUT, f"multicore_{n}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
