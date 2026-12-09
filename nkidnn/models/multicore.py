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

처음 보는 shape의 호출은 장치별로 차례대로 돌린다. TorchNeuron은 NKI 커널과 연산을 프로세스에서
처음 부를 때 torch.fx 추적을 하는데, 그 추적이 전역 상태를 써서 두 스레드가 동시에 하면
"CURRENT_PATCHER is None in finally block"으로 죽는다(재부팅 뒤 첫 실행에서 실제로 났다).
한 번 돈 shape은 추적이 끝났으므로 그다음부터 동시에 돌린다.

코어마다 지속 속도가 다르다(Trn2에서 측정). 스로틀은 die 전력 한도 말고 온도로도 걸린다. 드라이버의
온도 값이 약 100에 닿으면 혼자 도는 코어도 깎이고, 어느 코어가 닿는지는 호스트와 코어 위치에
따라 다르다(한 호스트에서 통과 141 ms 기준 코어 2는 141, 코어 0은 143~148, 코어 3은 146~151,
코어 1은 150~154 ms). 인스턴스를 껐다 켜면 호스트가 바뀌어 이 값도 바뀐다. 그래서 calibrate()로
장치마다 몇 초씩 돌려 지속 속도를 재고, select()로 die가 다른 가장 빠른 조합만 남길 수 있다.
"""

import collections
import dataclasses
import glob
import hashlib
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

_SYSFS = "/sys/devices/virtual/neuron_device/neuron0"


def _mm_counters():
    """물리 코어별 행렬곱 활동 카운터(누적). 드라이버 sysfs가 없으면 빈 dict."""
    out = {}
    for path in glob.glob(f"{_SYSFS}/neuron_core*/stats/hardware/tensor_engine/pe_cntrs"):
        core = int(re.search(r"neuron_core(\d+)", path).group(1))
        try:
            with open(path) as f:
                rows = [line.split(",") for line in f.read().strip().splitlines()[1:]]
            out[core] = sum(int(r[1]) for r in rows if len(r) == 4)
        except (OSError, ValueError):
            pass
    return out


def _chip_temps():
    try:
        with open(f"{_SYSFS}/stats/hardware/temperature") as f:
            return [int(v) for v in f.read().split() if v.lstrip("-").isdigit()]
    except OSError:
        return []


def _kv_key(kv):
    """처음 보는 호출인지 가리는 데 쓰는 context_kv의 모양(블록별 (k_T, v) 목록이면 k_T의 shape, 텍스트 버킷을 가진
    것(MOSS의 TextContext)이면 버킷 길이와 꼬리: 버킷이 다르면 커널이 다르다)."""
    b = getattr(kv, "bucket", None)
    if b is not None:
        return ("bucket", int(b.length), int(b.tail))
    try:
        return tuple(kv[0][0].shape)
    except (TypeError, IndexError, AttributeError):
        return type(kv).__name__


class ContextCache:
    """프롬프트별 크로스 어텐션 K/V를 기억해 둔다.

    K/V는 프롬프트에만 의존하므로 context가 같으면 다시 만들지 않는다. 샘플러가 조건·비조건을 따로
    부르는 경우(두 context의 길이가 달라 한 배치로 묶지 못할 때)에는 호출마다 context가 번갈아
    바뀌므로 하나만 기억하면 매번 다시 만들게 된다. 그래서 최근 것 몇 개를 둔다.
    """

    def __init__(self, multi, max_entries=8):
        self.multi = multi
        self.max_entries = max_entries
        self._kv = {}
        self.shapes = []        # 지금까지 본 context shape(처음 본 순서)
        self.misses = 0

    def get(self, context):
        key = (tuple(context.shape), float(context.float().sum()), float(context.float().abs().max()))
        if key in self._kv:
            self._kv[key] = self._kv.pop(key)          # 가장 최근으로
            return self._kv[key]
        self.misses += 1
        if list(context.shape) not in self.shapes:
            self.shapes.append(list(context.shape))
        kv = self.multi.prepare_context(context)
        self._kv[key] = kv
        while len(self._kv) > self.max_entries:
            self._kv.pop(next(iter(self._kv)))
        return kv

    def entries(self):
        """기억해 둔 K/V를 (이름, 장치 번호, kv)로 낸다(MultiCoreDiT.state_hashes의 contexts 인자)."""
        for n, (key, kvs) in enumerate(self._kv.items()):
            for (i, _, _), kv in zip(self.multi._bounds(key[0][0]), kvs):
                yield (f"{n}:{key[0]}", i, kv)


def _digest(obj, h):
    """텐서가 든 중첩 구조(목록, dict, dataclass, 속성 가진 객체)의 내용을 해시에 넣는다."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        h.update(f"T{tuple(t.shape)}{t.dtype}".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(obj, dict):
        h.update(f"D{len(obj)}".encode())
        for k in sorted(obj, key=repr):
            h.update(repr(k).encode())
            _digest(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        h.update(f"L{len(obj)}".encode())
        for v in obj:
            _digest(v, h)
    elif obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        h.update(repr(obj).encode())
    elif dataclasses.is_dataclass(obj):
        _digest({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}, h)
    elif hasattr(obj, "__dict__"):
        _digest(dict(vars(obj)), h)
    else:
        h.update(type(obj).__name__.encode())


class MultiCoreDiT:
    """같은 실행기를 장치마다 하나씩 올리고, 배치를 장치 수로 나눠 동시에 돌린다.

    make_runner()는 CPU에 있는 실행기를 새로 만들어 돌려준다(장치마다 한 번 부른다). 실행기는
    prepare_context(context)와 __call__(x, timesteps, context_kv=...)를 가져야 한다(예: KernelDiT). kernel_edges가
    참인 실행기(KernelDiT(kernel_edges=True), 명세 기반 SpecRunner)는 forward_cpu로 부른다.
    입력은 CPU 텐서로 받고 출력도 CPU float32로 돌려준다.

    배치 하나를 장치에 나누는 __call__ 말고, 서로 다른 호출을 장치마다 하나씩 동시에 내는 run_each가 있다(MOSS의
    조건·비조건 통과처럼 길이와 블록 집합이 달라 한 배치로 묶을 수 없을 때).

    check_finite: 출력에 NaN이나 Inf가 있으면 조용히 넘기지 않고 RuntimeError를 낸다. 검사는 CPU에서
        출력 텐서 하나를 훑는 것이라 통과 시간에 비해 무시할 만하다.
    """

    def __init__(self, make_runner, devices, dtype=torch.bfloat16, check_finite=True):
        self.devices = list(devices)
        if not self.devices:
            raise ValueError("at least one device is required")
        self.dtype = dtype
        self.check_finite = check_finite
        self.runners = [make_runner().to(dev) for dev in self.devices]
        self.pools = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nkidnn-{i}")
                      for i in range(len(self.devices))]
        self._warm = set()                 # 이미 한 번 돈 호출의 (종류, shape)
        self._cold_lock = threading.Lock()
        self.prefer = list(range(len(self.devices)))   # 배치가 장치 수보다 작을 때 먼저 쓸 장치 순서
        self.calibration = None

    def _bounds(self, batch):
        """배치를 장치 수로 고르게 나눈 구간 [(장치 번호, 시작, 끝)]. 빈 구간은 뺀다.

        배치가 장치 수로 나누어떨어지지 않으면 prefer 순서의 앞쪽 장치가 하나씩 더 맡는다. 배치 1이면
        prefer[0] 하나만 돈다(보정을 했다면 지속 속도가 가장 빠른 장치다).
        """
        n = len(self.devices)
        sizes = {dev: batch // n for dev in range(n)}
        for dev in self.prefer[:batch % n]:
            sizes[dev] += 1
        out, start = [], 0
        for dev in sorted(range(n), key=self.prefer.index):
            if sizes[dev]:
                out.append((dev, start, start + sizes[dev]))
                start += sizes[dev]
        return out

    def _on(self, i, fn, *args):
        def work():
            with torch.inference_mode():
                return fn(*args)
        return self.pools[i].submit(work)

    def _dispatch(self, key, jobs):
        """jobs [(장치 번호, 함수, 인자들)]를 실행한다. 처음 보는 key면 차례대로, 아니면 동시에."""
        if key in self._warm:
            futures = [self._on(i, fn, *a) for i, fn, a in jobs]
            return [f.result() for f in futures]
        with self._cold_lock:
            results = [self._on(i, fn, *a).result() for i, fn, a in jobs]
            self._warm.add(key)
        return results

    def prepare_context(self, context):
        """context [B, N, Dc] -> 장치별 context_kv. 프롬프트가 바뀔 때만 다시 부른다."""
        def one(i, a, b):
            dev = self.devices[i]
            kv = self.runners[i].prepare_context(context[a:b].to(dev, self.dtype).contiguous())
            torch.neuron.synchronize(dev)
            return kv
        jobs = [(i, one, (i, a, b)) for i, a, b in self._bounds(context.shape[0])]
        return self._dispatch(("context", tuple(context.shape)), jobs)

    def __call__(self, x, timesteps, context_kv):
        def one(i, a, b, kv):
            dev = self.devices[i]
            r = self.runners[i]
            if getattr(r, "kernel_edges", False):
                return r.forward_cpu(x[a:b], timesteps[a:b], kv)       # 패치 자르기·풀기는 CPU, 나머지는 커널
            out = r(x[a:b].to(dev, self.dtype).contiguous(),
                    timesteps[a:b].to(dev, torch.float32).contiguous(), context_kv=kv)
            return out.float().cpu()
        bounds = self._bounds(x.shape[0])
        if len(bounds) != len(context_kv):
            raise ValueError("context_kv was prepared for a different batch size")
        n_ctx = tuple(context_kv[0][0][0].shape)
        jobs = [(i, one, (i, a, b, kv)) for (i, a, b), kv in zip(bounds, context_kv)]
        out = torch.cat(self._dispatch(("forward", tuple(x.shape), n_ctx), jobs), dim=0)
        if self.check_finite and not bool(torch.isfinite(out).all()):
            bad = [j for j in range(out.shape[0]) if not bool(torch.isfinite(out[j]).all())]
            raise RuntimeError(f"non-finite DiT output for batch rows {bad} (timesteps {timesteps.tolist()})")
        return out

    # ---- 서로 다른 호출을 장치마다 하나씩(MOSS CFG: 조건·비조건의 길이와 블록 집합이 다르다)

    def each_devices(self, n):
        """서로 다른 호출 n개를 받을 장치 번호(prefer 순서의 앞쪽 n개). prepare_context_each와 run_each가 같이 쓴다."""
        if n > len(self.devices):
            raise ValueError(f"{n} calls for {len(self.devices)} devices")
        return self.prefer[:n]

    def prepare_context_each(self, contexts):
        """contexts: context [b, N_i, Dc]의 목록. i번째를 each_devices(len)의 i번째 장치에 준비한다 -> kv 목록."""
        devs = self.each_devices(len(contexts))

        def one(i, ctx):
            dev = self.devices[i]
            kv = self.runners[i].prepare_context(ctx.to(dev, self.dtype).contiguous())
            torch.neuron.synchronize(dev)
            return kv
        jobs = [(i, one, (i, c)) for i, c in zip(devs, contexts)]
        return self._dispatch(("context_each", tuple(tuple(c.shape) for c in contexts)), jobs)

    def run_each(self, calls):
        """서로 다른 호출을 장치마다 하나씩 동시에 낸다. calls: [(x, timesteps, context_kv, 옵션 dict)].

        i번째 호출은 each_devices(len(calls))의 i번째 장치에서 돈다(context_kv는 prepare_context_each로 그 장치에
        준비한 것). 옵션은 실행기의 forward_cpu에 그대로 넘긴다(예: skip_blocks). 출력 목록(CPU float32)을 돌려준다.
        """
        devs = self.each_devices(len(calls))

        def one(i, x, t, kv, opts):
            r = self.runners[i]
            if not getattr(r, "kernel_edges", False):
                raise NotImplementedError("run_each needs runners with forward_cpu (kernel_edges)")
            return r.forward_cpu(x, t, kv, **opts) if opts else r.forward_cpu(x, t, kv)
        jobs = [(i, one, (i, x, t, kv, dict(opts or {}))) for i, (x, t, kv, opts) in zip(devs, calls)]
        key = ("each", tuple((tuple(x.shape), _kv_key(kv), tuple(sorted((k, repr(v)) for k, v in (opts or {}).items())))
                             for x, t, kv, opts in calls))
        outs = self._dispatch(key, jobs)
        if self.check_finite:
            for n, out in enumerate(outs):
                if not bool(torch.isfinite(out).all()):
                    raise RuntimeError(f"non-finite DiT output in call {n}")
        return outs

    # ---- 장치를 지정한 호출(상주 서버: 호출마다 어느 장치에서 돌지 호출자가 정한다)

    def prepare_context_on(self, i, context):
        """context를 장치 번호 i에 준비한다 -> kv. 처음 보는 (장치, 모양)이면 다른 처음 호출과 겹치지 않게 차례로 돈다."""
        def one(i, ctx):
            dev = self.devices[i]
            kv = self.runners[i].prepare_context(ctx.to(dev, self.dtype).contiguous())
            torch.neuron.synchronize(dev)
            return kv
        return self._dispatch(("context_on", i, tuple(context.shape)), [(i, one, (i, context))])[0]

    def run_on(self, calls):
        """calls: [(장치 번호, x, timesteps, context_kv, 옵션 dict)]를 실행한다 -> 출력 목록(CPU float32, 준 순서).

        서로 다른 장치의 호출은 동시에, 같은 장치의 호출은 준 순서대로 돈다(context_kv는 prepare_context_on으로 그 장치에
        준비한 것). 처음 보는 (장치, x 모양, kv 모양, 옵션)이 하나라도 있으면 전부 차례대로 돈다(커널의 첫 추적은
        스레드가 겹치면 안 된다). 옵션은 실행기의 forward_cpu에 그대로 넘긴다(예: skip_blocks).
        """
        def one(i, x, t, kv, opts):
            r = self.runners[i]
            if not getattr(r, "kernel_edges", False):
                raise NotImplementedError("run_on needs runners with forward_cpu (kernel_edges)")
            return r.forward_cpu(x, t, kv, **opts) if opts else r.forward_cpu(x, t, kv)
        jobs, keys = [], []
        for i, x, t, kv, opts in calls:
            if not 0 <= i < len(self.devices):
                raise ValueError(f"device index {i} for {len(self.devices)} devices")
            opts = dict(opts or {})
            jobs.append((i, one, (i, x, t, kv, opts)))
            keys.append(("on", i, tuple(x.shape), _kv_key(kv), tuple(sorted((k, repr(v)) for k, v in opts.items()))))
        if all(k in self._warm for k in keys):
            futures = [self._on(i, fn, *a) for i, fn, a in jobs]
            outs = [f.result() for f in futures]
        else:
            with self._cold_lock:
                outs = [self._on(i, fn, *a).result() for i, fn, a in jobs]
                self._warm.update(keys)
        if self.check_finite:
            for n, out in enumerate(outs):
                if not bool(torch.isfinite(out).all()):
                    raise RuntimeError(f"non-finite DiT output in call {n} (device {self.devices[calls[n][0]]})")
        return outs

    # ---- 코어 고르기

    def calibrate(self, x, timesteps, context, seconds=10.0, rest=4.0):
        """장치마다 혼자 seconds 동안 통과를 반복해 지속 속도를 잰다. 장치별 dict 목록을 돌려준다.

        x [1, C, T, H, W], timesteps [1], context [1, N, Dc] (CPU 텐서, 실제 쓸 크기와 같게). 값은 전력에
        영향을 주므로 0이 아닌 실제 같은 입력을 넣는다. 스로틀은 몇 초 뒤에 자리 잡으므로 뒤쪽 절반의
        중앙값을 지속 속도로 본다. 장치 사이에는 rest 초를 쉬어 앞 장치의 열이 빠지게 한다.
          sustained_ms  뒤쪽 절반의 중앙값      first_ms  가장 빨랐던 통과(스로틀 전)
          phys_cores    이 장치가 쓴 물리 코어   die       그 물리 코어가 속한 die(모르면 None)
          temp          끝날 때의 온도 센서 값
        """
        results = []
        n_phys = len(_mm_counters())
        for i, dev in enumerate(self.devices):
            def run(i=i, dev=dev):
                r = self.runners[i]
                xd = x.to(dev, self.dtype).contiguous()
                td = timesteps.to(dev, torch.float32).contiguous()
                kv = r.prepare_context(context.to(dev, self.dtype).contiguous())
                if getattr(r, "kernel_edges", False):
                    def once():
                        r.forward_cpu(x, timesteps, kv)
                else:
                    def once():
                        r(xd, td, context_kv=kv)
                        torch.neuron.synchronize(dev)
                once()                                        # 첫 호출: 커널 적재
                before = _mm_counters()
                times = []
                t_end = time.time() + seconds
                while time.time() < t_end:
                    t0 = time.perf_counter()
                    once()
                    times.append((time.perf_counter() - t0) * 1000)
                after = _mm_counters()
                return times, before, after, _chip_temps()
            with self._cold_lock:
                times, before, after, temps = self._on(i, run).result()
            delta = {c: after[c] - before.get(c, 0) for c in after}
            top = max(delta.values(), default=0)
            phys = sorted(c for c, d in delta.items() if top and d > 0.5 * top)
            dies = {c * 2 // n_phys for c in phys} if n_phys else set()
            tail = times[len(times) // 2:]
            results.append({"device": dev, "sustained_ms": round(statistics.median(tail), 1),
                            "first_ms": round(min(times), 1), "passes": len(times), "phys_cores": phys,
                            "die": dies.pop() if len(dies) == 1 else None, "temp": temps})
            time.sleep(rest)
        self.calibration = results
        self.prefer = sorted(range(len(self.devices)), key=lambda i: results[i]["sustained_ms"])
        return results

    def select(self, count):
        """calibrate() 결과로 가장 빠른 count개 장치만 남긴다. die가 서로 다른 조합을 먼저 찾는다.

        한 스텝의 시간은 가장 느린 장치가 정하므로, 조합의 "가장 느린 장치"가 가장 빠른 것을 고른다.
        같은 die의 두 장치는 전력 한도에 걸리므로 die를 아는 한 피한다.
        """
        import itertools
        cal = self.calibration
        if cal is None:
            raise RuntimeError("call calibrate() before select()")
        if count >= len(self.devices):
            return list(self.devices)
        best = None
        for combo in itertools.combinations(range(len(self.devices)), count):
            dies = [cal[i]["die"] for i in combo]
            clash = len([d for d in dies if d is not None]) - len({d for d in dies if d is not None})
            score = (clash, max(cal[i]["sustained_ms"] for i in combo), sum(cal[i]["sustained_ms"] for i in combo))
            if best is None or score < best[0]:
                best = (score, combo)
        keep = list(best[1])
        for i in range(len(self.devices)):
            if i not in keep:
                self.pools[i].shutdown(wait=True)
        self.devices = [self.devices[i] for i in keep]
        self.runners = [self.runners[i] for i in keep]      # 나머지 실행기는 참조가 사라져 장치 메모리가 풀린다
        self.pools = [self.pools[i] for i in keep]
        self.calibration = [cal[i] for i in keep]
        self.prefer = sorted(range(len(keep)), key=lambda j: self.calibration[j]["sustained_ms"])
        self._warm.clear()
        return list(self.devices)

    def prefetch_timesteps(self, values, batch):
        """샘플링에 쓸 타임스텝 값들을 미리 계산해 둔다(kernel_edges 실행기). batch는 호출 한 번의 배치 크기.

        타임스텝 임베딩과 변조 벡터는 타임스텝에만 의존한다. 스케줄을 미리 알면 샘플링 전에 한꺼번에 만들어
        스텝마다의 계산을 없앤다. 값이 실제 호출과 조금이라도 다르면 그 호출에서 다시 계산할 뿐 결과는 같다.
        """
        def one(i, n):
            r = self.runners[i]
            for v in values:
                r.timestep_modulation(torch.full((n,), float(v), dtype=torch.float32))
            torch.neuron.synchronize(self.devices[i])
        jobs = [(i, one, (i, b - a)) for i, a, b in self._bounds(batch)
                if getattr(self.runners[i], "kernel_edges", False)]
        if jobs:
            self._dispatch(("timesteps", batch), jobs)

    # ---- 프로세스별 상태의 지문

    STATE_CACHES = (("tmod", "_tmod_cache"), ("rope", "_rope_cache"), ("mask", "_mask_cache"))

    def state_hashes(self, contexts=()):
        """통과가 입력 말고 읽는, 프로세스에서 만들어 기억해 두는 상태의 sha256을 장치별로 돌려준다.

        타임스텝 변조 캐시, RoPE 표, 키 마스크(실행기나 그 배선의 _tmod_cache, _rope_cache, _mask_cache)와 contexts로
        준 준비된 context들((이름, 장치 번호, kv)의 열). 같은 입력의 두 실행이 다른 출력을 냈을 때 달랐던 것이 이
        상태인지 커널 실행인지 가르는 데 쓴다. 장치 텐서를 내려받는다(장치마다 그 장치의 스레드에서). 통과 사이에 부른다.
        """
        per_dev = collections.defaultdict(list)
        for name, i, kv in contexts:
            per_dev[i].append((name, kv))

        def one(i):
            r = self.runners[i]
            out = {"device": str(self.devices[i])}
            for label, attr in self.STATE_CACHES:
                for owner in (r, getattr(r, "wiring", None)):
                    cache = getattr(owner, attr, None)
                    if isinstance(cache, dict):
                        h = hashlib.sha256()
                        _digest(cache, h)
                        out[label] = {"n": len(cache), "sha256": h.hexdigest()}
                        break
            h = hashlib.sha256()
            _digest(sorted(per_dev[i], key=lambda e: e[0]), h)
            out["contexts"] = {"n": len(per_dev[i]), "sha256": h.hexdigest()}
            return out
        return [self._on(i, one, i).result() for i in range(len(self.devices))]

    def close(self):
        for pool in self.pools:
            pool.shutdown(wait=True)
