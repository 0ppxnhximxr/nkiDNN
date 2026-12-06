"""배치를 논리 코어 여러 개에 나눠 동시에 실행한다.

통과 하나를 여러 코어에 쪼개지 않는다. 통과마다 코어를 하나씩 준다. CFG의 조건·비조건(배치 2)을
코어 둘에 하나씩 주면 스텝 시간이 배치 1 통과 하나의 시간이 된다.

코어를 고를 때는 die를 본다(Trn2에서 측정). 칩에는 die가 둘 있고 전력 예산이 die마다 따로다.
LNC 2 기준 논리 코어 0·1이 한 die, 2·3이 다른 die에 있다. 같은 die의 두 코어를 함께 최대로
돌리면 예산을 넘어 하드웨어가 속도를 약 0.7배로 깎는다. 한 프로세스는 이웃한 코어만 잡을 수
있으므로, 서로 다른 die의 코어 둘을 쓰려면 NEURON_RT_VISIBLE_CORES=1-2 로 띄우고 장치
neuron:0, neuron:1 을 쓴다.

장치마다 스레드를 하나씩 둔다. 호출을 한 스레드에서 차례로 내면 앞 호출이 일부 구간에서
막혀 겹치지 않는다(측정: 차례로 164.5 ms, 스레드별 142.7 ms, 통과 하나 141.6 ms).
"""

from concurrent.futures import ThreadPoolExecutor

import torch


class MultiCoreDiT:
    """같은 실행기를 장치마다 하나씩 올리고, 배치를 장치 수로 나눠 동시에 돌린다.

    make_runner()는 CPU에 있는 실행기를 새로 만들어 돌려준다(장치마다 한 번 부른다). 실행기는
    prepare_context(context)와 __call__(x, timesteps, context_kv=...)를 가져야 한다(예: KernelDiT).
    입력은 CPU 텐서로 받고 출력도 CPU float32로 돌려준다.
    """

    def __init__(self, make_runner, devices, dtype=torch.bfloat16):
        self.devices = list(devices)
        if not self.devices:
            raise ValueError("at least one device is required")
        self.dtype = dtype
        self.runners = [make_runner().to(dev) for dev in self.devices]
        self.pools = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nkidnn-{i}")
                      for i in range(len(self.devices))]

    def _bounds(self, batch):
        """배치를 장치 수로 고르게 나눈 구간 [(장치 번호, 시작, 끝)]. 빈 구간은 뺀다."""
        n = len(self.devices)
        out, start = [], 0
        for i in range(n):
            size = batch // n + (1 if i < batch % n else 0)
            if size:
                out.append((i, start, start + size))
            start += size
        return out

    def _on(self, i, fn, *args):
        def work():
            with torch.inference_mode():
                return fn(*args)
        return self.pools[i].submit(work)

    def prepare_context(self, context):
        """context [B, N, Dc] -> 장치별 context_kv. 프롬프트가 바뀔 때만 다시 부른다."""
        def one(i, a, b):
            dev = self.devices[i]
            kv = self.runners[i].prepare_context(context[a:b].to(dev, self.dtype).contiguous())
            torch.neuron.synchronize(dev)
            return kv
        jobs = [self._on(i, one, i, a, b) for i, a, b in self._bounds(context.shape[0])]
        return [job.result() for job in jobs]

    def __call__(self, x, timesteps, context_kv):
        def one(i, a, b, kv):
            dev = self.devices[i]
            out = self.runners[i](x[a:b].to(dev, self.dtype).contiguous(),
                                  timesteps[a:b].to(dev, torch.float32).contiguous(), context_kv=kv)
            return out.float().cpu()
        bounds = self._bounds(x.shape[0])
        if len(bounds) != len(context_kv):
            raise ValueError("context_kv was prepared for a different batch size")
        jobs = [self._on(i, one, i, a, b, kv) for (i, a, b), kv in zip(bounds, context_kv)]
        return torch.cat([job.result() for job in jobs], dim=0)

    def close(self):
        for pool in self.pools:
            pool.shutdown(wait=True)
