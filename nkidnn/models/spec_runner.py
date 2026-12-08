"""명세 기반 실행기: 모델 배선(wiring)이 주는 텐서로 블록마다 생성기(block_gen_fm)를 부른다. 스펙 6.4.

실행기는 모델을 모른다. 모델에 대한 것은 배선(예: nkidnn/models/specs/anima_wiring.py)이 준다:

    num_blocks, lnc, device, residual_dtype()
    block_spec(i), self_score_max(i), cross_score_max(i)      블록 명세와 어텐션 상수
    prepare_context(context) -> context_kv                      프롬프트당 한 번(크로스 K/V, 텍스트 토큰과 텍스트
                                                                블록 등. 프롬프트 단위 블록은 run_blocks로 돌린다)
    timestep_modulation(timesteps) -> mods                      타임스텝 값으로 기억
    begin_pass(x, timesteps, context_kv) -> Pass                통과 하나의 시작(장치 문맥 안에서 부른다): 잔차
                                                                시퀀스 x_T를 만들고(이미지 토큰, 텍스트 토큰 잇기 등)
                                                                배치, 변조, RoPE 격자, context 길이, 키 마스크를 정한다
    end_pass(x_T, pass_) -> CPU 출력                            통과의 끝(마지막 층, 이미지 토큰 자르기, 패치 풀기 등)
    rope(grid) -> rope_T,  half_tensors(i, h, half_spec, mods, context_kv) -> {자리: 텐서}
    half_function(i, h, half_spec, mods, context_kv, grid) -> (fn, args, kwargs)
                                                                컴파일러 경로(계획기가 커널로 못 보낸 절반): 순수 torch
                                                                함수 fn(x_T, *args, **kwargs) -> x_T. 실행기가
                                                                torch.compile(backend="neuron")로 장치에서 돌린다
    (예전 면, begin_pass/end_pass가 없을 때: patchify_cpu(x) -> (patches_T, grid, crop), embed(patches_T),
     n_ctx(context_kv), final(x_T, mods), unpatchify_cpu(y, batch, grid, crop), compiler_half(...) -> x_T)

블록마다 계획기(nkidnn/spec/planner.py)가 정한 일정(구간의 열)대로 부른다: 구간 하나가 생성기 호출 하나다. 일정은
(샘플당 토큰 수, 배치, context 길이)마다 한 번 만들어 둔다. 폴백(컴파일러 경로, 블록 나누기)은 이유와 함께
summary()에 남는다. 통과는 CPU 텐서를 받아 CPU 텐서를 돌려준다(forward_cpu: MultiCoreDiT가 부르는 꼴). 출력에
NaN·Inf가 있으면 RuntimeError(check_finite).

장벽 검사(기본 켜짐): LNC가 2 이상이면 블록 구간을 처음 부를 때 그 커널 구성(명세, 계획, 텐서 모양·dtype)을 컴파일
시점 코어 장벽 검사기에 한 번 통과시킨다(nkidnn/spec/barrier.py의 ensure_barrier_checked. 코어를 쓰지 않는 컴파일 한 번이고,
통과 기록이 커널 프로그램(추적한 IR)별로 디스크에 남아 다음 프로세스는 건너뛴다). 경쟁(NCC_IXLB034)이면 KernelCompileError로 그 커널을 돌리지 않는다.
끄려면 barrier_check=False 또는 NKIDNN_BARRIER_CHECK=0.

계획 사다리(planner.RUNGS: default -> relaxed -> split -> stages): 블록 구간의 컴파일이 SBUF 할당 실패(NCC_EGCA111,
NCC_IBIR229)로 멈추면 그 (명세, 형상)을 다음 칸으로 내리고 블록을 처음부터 다시 한다. 장벽 검사의 컴파일이 실제
컴파일과 같은 단계를 거치므로 실패는 대개 거기서(코어 없이) 드러나고, 검사를 껐으면 호출에서 드러난다. 내린 칸은
이유와 같이 칸 표(디스크, $NKIDNN_RUNG_DIR 또는 ~/.cache/nkidnn/rungs, 커널 소스 해시별)에 남아 다음 프로세스는 실패하는
컴파일을 다시 하지 않는다. 이미 아는 구성은 measured.known_rungs()가 처음부터 그 칸을 준다. summary()의 rungs에 남는다.

컴파일 크기(planner 규칙 6): 큰 길이에서는 실패하는 컴파일 시도 자체가 호스트 메모리를 다 쓰므로, 계획기가 추정
(measured.COMPILE_SIZE)이 한도를 넘는 블록을 처음부터 stages 칸 + 셀프 어텐션 head 묶음 G로 둔다. 실행기는 그 구간을
run_stages(call=stage_calls.head_group_call)로 부르고(G 1이면 call 없이, 지금과 같은 호출열), 고른 칸·이유·G를
size_events와 칸 표(source size_estimate: 내려가기 기록과 다른 파일, 기록만, 다음 실행도 계획기가 다시 계산한다)에
남긴다. 가장 잘게 나눠도 단계 하나가 한도를 넘으면 계획기가 planner.CompileSizeError를 낸다(일정을 만들 때). size_limit_gb로
한도를 바꿀 수 있다(시험용).
"""

import dataclasses
import hashlib
import json
import os
import threading
import time

import torch
from torch import nn

from nkidnn.kernels.block_gen import block_gen_fm, check_key_mask, run_stages, spec_needs_mask
from nkidnn.spec.barrier import (SBUF_FAILURE_CODES, KernelCompileError, compile_code, ensure_barrier_checked,
                                 kernel_sources_hash)
from nkidnn.spec.callcheck import kcall
from nkidnn.spec.blockspec import AttnHalf
from nkidnn.spec.planner import PlanInput, next_rung, plan_block


@dataclasses.dataclass
class Pass:
    """통과 하나(배선의 begin_pass가 만든다).

    x_T:       장치의 잔차 시퀀스 [D, batch*L] (잔차 dtype). 블록이 이것을 차례로 바꾼다.
    batch:     샘플 수(시퀀스는 샘플마다 연속 L 토큰).
    mods:      변조(배선의 half_tensors, end_pass가 쓴다).
    grid:      RoPE 격자 등(배선의 rope, half_function이 쓴다. 실행기는 내용을 모른다).
    n_ctx:     크로스 어텐션 context 길이(없으면 0). 계획과 일정의 키.
    key_mask:  CPU [batch, L] fp32(1 유효, 0 채움) 또는 None. 실행기가 계약(check_key_mask)을 확인하고 올린다.
    mask_tail: 샘플당 꼬리 key 수(마스크가 0일 수 있는 끝 구간, 0이면 L). 계획의 정적 값.
    blocks:    이 통과가 부를 블록 번호들(None이면 전부). forward_cpu의 skip_blocks가 그중 일부를 더 뺀다.
    state:     배선 몫(end_pass가 쓴다)."""

    x_T: object
    batch: int
    mods: object = None
    grid: object = None
    n_ctx: int = 0
    key_mask: object = None
    mask_tail: int = 0
    blocks: object = None
    state: object = None


_COMPILE_LOCK = threading.Lock()      # torch.compile(backend="neuron")의 첫 호출을 스레드끼리 겹치지 않게

# 실행기가 eager로 부르는 커널(블록 생성기와 stages 칸의 단계 커널). nkidnn.kernels.block_gen의 이름들
RUNNER_KERNELS = ("block_gen_fm", "attn_front_fm", "attention2_fm", "attn_back_fm", "cross_half_fm", "ffn_half_fm",
                  "ffn_glu_fm")


def pin_kernel_signatures(kernels):
    """커널 함수에 서명(__signature__)을 한 번 달아 둔다. NKI 0.8.0의 eager 호출(nki/framework/kernel.py
    wrap_nki_to_torch_hop)은 부를 때마다 inspect.signature(kernel.func)를 새로 만들고, 그 비용이 인자 수에 비례한다
    (block_gen_fm은 인자 56개). inspect.signature는 대상에 __signature__가 있으면 그것을 그대로 돌려주므로, 같은 내용의
    서명을 미리 만들어 두면 그 일이 빠진다. 서명 내용이 같아 추적·IR·torch-neuronx 등록 번호·출력이 그대로다(칩 확인:
    scripts/remote/spec_block_check.py dispatch-chip --signature). 커널 함수 객체에 다는 것이라 같은 프로세스의 다른
    호출자에게도 같이 적용된다. 이미 달린 것, func가 없는 것(시험용 가짜)은 건너뛴다. -> 새로 단 커널 이름들."""
    import inspect
    done = []
    for k in kernels:
        f = getattr(k, "func", None)
        if f is None or "__signature__" in getattr(f, "__dict__", {}):
            continue
        try:
            f.__signature__ = inspect.signature(f)
        except (TypeError, ValueError, AttributeError):
            continue
        done.append(getattr(f, "__name__", "?"))
    return done


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_LOCK = _NoLock()


class _Schedules(dict):
    """일정 표. 키는 (샘플당 토큰, 배치, context 길이, 마스크 꼬리). 마스크 꼬리가 없는 예전 3개짜리 키는 꼬리 0으로
    받는다(SpecRunner._schedules를 직접 읽는 배선이 그대로 돈다)."""

    @staticmethod
    def _k(key):
        key = tuple(int(v) for v in key)
        return key + (0,) if len(key) == 3 else key

    def __getitem__(self, key):
        return super().__getitem__(self._k(key))

    def __setitem__(self, key, value):
        super().__setitem__(self._k(key), value)

    def __delitem__(self, key):
        super().__delitem__(self._k(key))

    def __contains__(self, key):
        return super().__contains__(self._k(key))

    def get(self, key, default=None):
        return super().get(self._k(key), default)


def _exact_scores(r, mask):
    """q_T·k_T(샘플 배치 [B*F, L], head마다 dh행)로 정확한 점수 통계(fp32, CPU): 최대 점수(유효 key·query)와 lse 최소."""
    q, k = r["q"].float().cpu(), r["k"].float().cpu()
    dh = r["head_dim"]
    G = q.shape[0] // dh
    scale = r["scale"]
    smax, lmin = -float("inf"), float("inf")
    for g in range(G):
        b = g // r["heads"]
        qg, kg = q[g * dh:(g + 1) * dh], k[g * dh:(g + 1) * dh]          # [dh, Tq], [dh, Tk]
        s = scale * (qg.t() @ kg)                                         # [Tq, Tk]
        if mask is not None:
            s = s[mask[b] > 0][:, mask[b] > 0]
        smax = max(smax, float(s.max()))
        lmin = min(lmin, float(torch.logsumexp(s.double(), 1).min()))
    return {"max_score": smax, "lse_min_exact": lmin}


class RungTable:
    """칸의 디스크 기록. 키: (칸 표 키, 커널 소스 해시). 값: {"rung", "reason", "source", ...}.

    source "descent": 실행 중 컴파일이 SBUF 할당 실패로 멈춰 내려간 칸. 다음 실행은 실패하는 컴파일 없이 그 칸으로 간다(get).
    source "size_estimate": 계획기가 컴파일 크기 추정으로 고른 칸(stages)과 head 묶음 수. 기록만 하고 get은 돌려주지
    않는다: 추정식(measured.COMPILE_SIZE)은 커널 소스 해시에 들어가지 않으므로, 식이 바뀌면 계획기가 다시 계산해야 한다.

    출처마다 파일이 따로다(descent는 <해시>.json, 그 밖은 <해시>.<출처>.json): 같은 키에 크기 기록이 내려가기 기록을
    덮어쓰면 get이 내려간 칸을 잃는다(리뷰 재현)."""

    SOURCES = ("descent", "size_estimate")

    def __init__(self, root=None):
        self.root = os.path.expanduser(root or os.environ.get("NKIDNN_RUNG_DIR", "~/.cache/nkidnn/rungs"))

    def _path(self, key, source="descent"):
        if source not in self.SOURCES:
            raise ValueError(f"source must be one of {self.SOURCES}, got {source!r}")
        h = hashlib.sha256(repr((tuple(key), kernel_sources_hash())).encode()).hexdigest()
        return os.path.join(self.root, h + (".json" if source == "descent" else f".{source}.json"))

    def read(self, key, source="descent"):
        """그 출처의 기록 전체(dict) 또는 None."""
        try:
            with open(self._path(key, source)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def get(self, key):
        """내려간 칸(descent 기록만) -> (칸, 이유) 또는 None. 예전 판이 descent 파일에 남긴 크기 기록은 무시한다."""
        d = self.read(key, "descent")
        if not d or d.get("source", "descent") != "descent" or "rung" not in d:
            return None
        return d["rung"], d.get("reason", "")

    def put(self, key, rung, reason, source="descent", **extra):
        os.makedirs(self.root, exist_ok=True)
        path = self._path(key, source)
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"rung": rung, "reason": reason, "source": source, "key": list(key), **extra,
                       "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f, indent=1)
        os.replace(tmp, path)


def _sbuf_failure(exc):
    """SBUF 할당 실패로 컴파일이 멈춘 예외면 그 코드, 아니면 None."""
    code = getattr(exc, "code", None) or compile_code(str(exc))
    return code if code in SBUF_FAILURE_CODES else None


class SpecRunner(nn.Module):
    """wiring: 모델 배선(nn.Module). barriers: 계획의 장벽("split" 축이 바뀌는 경계만, "all" 모든 단계 경계).
    check_finite: 출력에 NaN·Inf가 있으면 RuntimeError. barrier_check: 처음 만드는 블록 커널마다 코어 장벽 검사기
    (None이면 NKIDNN_BARRIER_CHECK, 기본 켜짐)."""

    kernel_edges = True          # MultiCoreDiT: forward_cpu 경로를 쓴다

    def __init__(self, wiring, barriers="split", check_finite=True, barrier_check=None, rung_table=None,
                 force_compiler=None, diagnostics=None, diag_blocks=None, size_limit_gb=None):
        super().__init__()
        self.wiring = wiring
        self.barriers = barriers
        self.size_limit_gb = size_limit_gb  # 계획기의 컴파일 크기 한도(None이면 measured.COMPILE_LIMIT_GB)
        self.size_events = []               # 크기 추정으로 stages를 고른 블록: {"block", "key", "from", "program_gb", ...}
        self._size_recorded = set()         # 디스크 표에 크기 기록을 남긴 칸 표 키
        self._stage_calls = {}              # id(구간) -> (구간, run_stages의 call): head 묶음 호출
        self.check_finite = check_finite
        if barrier_check is None:
            barrier_check = os.environ.get("NKIDNN_BARRIER_CHECK", "1") not in ("0", "false", "no", "off")
        self.barrier_check = bool(barrier_check)
        self._barrier_ok = set()            # (일정 키, 블록, 구간) 이미 검사한 것
        self.barrier_checks = []            # 이 프로세스에서 한 검사: {"block", "segment", "key", "cached", "seconds"}
        self._schedules = _Schedules()
        self._rungs = {}                    # 칸 표 키 -> (칸, 이유): 이 프로세스에서 내려간 것
        self.rung_table = rung_table if rung_table is not None else RungTable()
        self.rung_events = []               # 내려간 기록: {"block", "key", "from", "to", "code"}
        self.last_schedule_key = None
        self.last_residual_dtype = None
        self._masks = {}                    # (마스크 바이트 해시, 모양, dtype, mask_tail, 장치) -> 캐시의 장치 사본(검사를
        #                                     마친 것. 호출자에게 주지 않는다)
        self._issued = {}                   # id(device_mask가 준 사본) -> (약한 참조, 캐시 키): 사본이 사라지면 지운다
        self.force_compiler = {int(k): tuple(v) for k, v in (force_compiler or {}).items()}   # 블록 -> 절반들(시험)
        self._compiled = {}                 # 컴파일러 경로 함수 -> torch.compile 결과
        self._compiled_ran = set()          # 한 번 돌린 것(첫 호출은 잠금 안에서: 백엔드 등록이 겹치지 않게)
        self._ran = set()                   # 한 번 돈 커널 (일정 키, 명세, 계획): 첫 호출은 동기화해 실패를 사다리가 잡게
        self._seg_seen = {}                 # id(구간) -> 구간: 첫 호출 일(장벽 검사, 동기화, 인자 이름 검사)을 마친 구간.
        #                                     값으로 구간을 쥐어 id가 다른 객체에 다시 쓰이지 않게 한다(블록마다 계획을
        #                                     해시하지 않는 빠른 길)
        if diagnostics not in (None, False, "kernel", "full"):
            raise ValueError("diagnostics must be None, 'kernel' or 'full'")
        self.diagnostics = diagnostics or None
        # 진단을 기록할 블록(None이면 전부). 나머지 블록은 평소 경로로 돈다: 통과 전체를 돌리며 고른 블록만 본다
        self.diag_blocks = None if diag_blocks is None else frozenset(int(b) for b in diag_blocks)
        self.diag_records = []              # 진단 모드: 블록 안 어텐션의 분모·점수 통계(diag_summary)
        self.block_fn = block_gen_fm        # 검증용으로 바꿔 끼울 수 있다(장벽 변이 등은 패치한 소스 사본으로 한다)
        # eager 호출마다 NKI가 서명을 다시 만드는 비용(block_gen_fm 호출당 약 0.07 ms)을 없앤다(pin_kernel_signatures)
        import nkidnn.kernels.block_gen as _bg
        pin_kernel_signatures(getattr(_bg, n) for n in RUNNER_KERNELS)

    # ---- 프롬프트·타임스텝(배선에 맡긴다)

    def prepare_context(self, context):
        return self.wiring.prepare_context(context)

    def timestep_modulation(self, timesteps):
        return self.wiring.timestep_modulation(timesteps)

    @property
    def num_blocks(self):
        return self.wiring.num_blocks

    # ---- 일정

    def _rung_of(self, spec, inp, self_c=None, cross_c=None):
        """계획기가 칸을 찾을 때: 이 프로세스에서 내려간 것, 디스크 칸 표(둘 다 kernel_key 단위: 명세, 형상, 마스크 꼬리,
        셀프·크로스 상수와 경로), (없으면 계획기가 measured 표)."""
        from nkidnn.spec.planner import kernel_key
        k = kernel_key(spec, inp, self_c, cross_c)
        if k in self._rungs:
            return self._rungs[k]
        return self.rung_table.get(k) if self.rung_table else None

    def schedules(self, tokens, batch, n_ctx, mask_tail=0):
        """블록별 BlockSchedule. (샘플당 토큰 수, 배치, context 길이, 마스크 꼬리)마다 한 번 만든다."""
        key = (int(tokens), int(batch), int(n_ctx), int(mask_tail))
        if key not in self._schedules:
            w = self.wiring
            inp = PlanInput(tokens=key[0], batch=key[1], lnc=w.lnc, n_ctx=key[2], mask_tail=key[3])
            self._schedules[key] = [plan_block(w.block_spec(i), inp, w.self_score_max(i), w.cross_score_max(i),
                                               barriers=self.barriers, rung_of=self._rung_of,
                                               compiler_halves=self.force_compiler.get(i, ()),
                                               size_limit_gb=self.size_limit_gb)
                                    for i in range(w.num_blocks)]
            for i, s in enumerate(self._schedules[key]):
                self._record_size(i, s)
        return self._schedules[key]

    def _record_size(self, i, sched):
        """계획기가 크기 추정으로 stages를 고른 블록을 기록한다(실행 기록 size_events, 디스크 표: source size_estimate,
        고른 칸, 이유, head 묶음 수. 디스크 기록은 칸 표 키마다 한 번)."""
        info = sched.size_info
        if not info.get("by_size"):
            return
        ev = {"block": i, "key": [str(x) for x in sched.key], "from": info.get("rung_before_size"), "to": sched.rung,
              "program_gb": info.get("program_gb"), "limit_gb": info.get("limit_gb"),
              "head_groups": info.get("head_groups"), "attention_call_gb": info.get("attention_call_gb")}
        self.size_events.append(ev)
        if self.rung_table and sched.key not in self._size_recorded:
            reason = next((f[2] for f in sched.fallbacks if f[0] == sched.rung), "size_estimate")
            self.rung_table.put(sched.key, sched.rung, reason, source="size_estimate",
                                head_groups=info.get("head_groups"), program_gb=info.get("program_gb"),
                                limit_gb=info.get("limit_gb"), attention_call_gb=info.get("attention_call_gb"))
            self._size_recorded.add(sched.key)

    def _stage_call(self, seg):
        """stages 구간의 run_stages call: head 묶음이 1이면 None(지금과 같은 호출열), 아니면 head_group_call."""
        g = int(getattr(seg, "head_groups", 1) or 1)
        if g <= 1:
            return None
        hit = self._stage_calls.get(id(seg))
        if hit is None:
            from nkidnn.spec.stage_calls import head_group_call
            heads = next(h.heads for h in seg.spec.halves if type(h) is AttnHalf and h.kind == "self")
            hit = (seg, head_group_call(heads, g, lnc=self.wiring.lnc))
            self._stage_calls[id(seg)] = hit
        return hit[1]

    def _descend(self, sched_key, i, code):
        """블록 i의 (명세, 형상)을 다음 칸으로 내리고 일정을 다시 만든다. 마지막 칸이면 False."""
        sched = self._schedules[sched_key][i]
        nxt = next_rung(sched.rung)
        if nxt is None:
            return False
        reason = f"{sched.rung} failed to compile: {code}"
        self._rungs[sched.key] = (nxt, reason)
        if self.rung_table:
            self.rung_table.put(sched.key, nxt, reason)
        self.rung_events.append({"block": i, "key": [str(x) for x in sched.key], "from": sched.rung, "to": nxt,
                                 "code": code})
        del self._schedules[sched_key]
        self.schedules(*sched_key)
        return True

    def fallbacks(self, key=None):
        """[(블록, 종류, 절반들, 이유)] 지금까지 쓴(또는 key의) 일정의 폴백."""
        key = key or self.last_schedule_key
        if key is None:
            return []
        return [(i, *f) for i, s in enumerate(self._schedules[key]) for f in s.fallbacks]

    # ---- 키 마스크

    def _private_mask(self, mask, mask_tail):
        """CPU 마스크 -> (캐시 키, 캐시의 장치 사본). 같은 내용은 한 번만 검사하고 올린다. 캐시의 사본은 호출자에게 주지
        않는다(호출자의 CPU 텐서와도 저장소를 나누지 않는다: 장치가 CPU여도 복사한다)."""
        import hashlib
        import numpy as np
        t = torch.as_tensor(np.asarray(mask) if not isinstance(mask, torch.Tensor) else mask)
        if t.device.type != "cpu":
            raise ValueError("device_mask takes the CPU mask (it checks the values before upload)")
        t = t.contiguous()
        key = (hashlib.sha256(t.numpy().tobytes()).hexdigest(), tuple(t.shape), str(t.dtype), int(mask_tail),
               str(self.wiring.device))
        hit = self._masks.get(key)
        if hit is None:
            check_key_mask(t, mask_tail)
            hit = t.to(self.wiring.device, copy=True)
            self._masks[key] = hit
        return key, hit

    def device_mask(self, mask, mask_tail):
        """마스크를 만드는 쪽의 계약을 호스트에서 확인하고(check_key_mask: 값 0/1, 꼬리 밖 모두 1, 샘플마다 유효 키
        1개 이상, 꼬리 128타일 이하. 어기면 ValueError) 장치로 올린다. 같은 마스크는 한 번만 확인하고 올린다.
        mask: CPU [B, L] fp32(torch 또는 numpy), mask_tail: 샘플당 꼬리 key 수(0이면 L). -> 장치 텐서.

        돌려주는 텐서는 호출자 몫의 새 사본이다(캐시는 호출자에게 준 적 없는 자기 사본만 갖는다). 그것을 run_blocks에
        넘기면 실행기는 캐시의 사본을 쓴다: 호출자가 받은 텐서를 제자리에서 바꿔도 검사를 건너뛰거나 캐시가 오염되지
        않는다(리뷰 권고)."""
        import weakref
        key, hit = self._private_mask(mask, mask_tail)
        out = hit.clone()
        self._issued[id(out)] = (weakref.ref(out), key)
        weakref.finalize(out, self._issued.pop, id(out), None)
        return out

    def _checked_mask(self, key_mask, mask_tail):
        """run_blocks가 받은 마스크 -> 커널에 넘길 캐시의 사본. device_mask가 같은 mask_tail로 돌려준 텐서면 그 내용의 캐시
        사본(받은 텐서 자체는 쓰지 않는다), 아니면(배선이 직접 만든 CPU·장치 텐서, 다른 mask_tail) CPU로 내려 검사하고
        올린 캐시 사본. 계약을 어기면 ValueError."""
        ent = self._issued.get(id(key_mask))
        if ent is not None and ent[0]() is key_mask and ent[1][3] == int(mask_tail):
            return self._masks[ent[1]]
        m = key_mask.detach().cpu() if isinstance(key_mask, torch.Tensor) else key_mask
        return self._private_mask(m, mask_tail)[1]

    # ---- 통과

    def _segment_kw(self, i, seg, mods, context_kv, grid, key_mask=None):
        """구간 하나(생성기 호출 하나)의 텐서 자리 {h<j>_<자리>: 텐서, rope_T, key_mask}."""
        w = self.wiring
        kw = {}
        if spec_needs_mask(seg.spec):
            if key_mask is None:
                raise ValueError(f"block {i}: the spec has a masked attention half but the pass has no key_mask")
            kw["key_mask"] = key_mask
        for j, h in enumerate(seg.halves):
            half_spec = seg.spec.halves[j]
            for name, t in w.half_tensors(i, h, half_spec, mods, context_kv).items():
                kw[f"h{j}_{name}"] = t
            if type(half_spec) is AttnHalf and half_spec.kind == "self" and half_spec.rope == "split_half":
                kw["rope_T"] = w.rope(grid)
        return kw

    def _check_segment(self, sched_key, i, si, seg, x_T, kw):
        if seg.kind != "kernel":
            return                          # stages: 커널마다 따로 돌아 장벽이 없다
        ck = (sched_key, i, si, seg.plan)
        if ck not in self._barrier_ok:
            r = ensure_barrier_checked(self.block_fn, dict(x_T=x_T, spec=seg.spec, plan=seg.plan, **kw),
                                       lnc=self.wiring.lnc)
            self.barrier_checks.append({"block": i, "segment": si, **r})
            self._barrier_ok.add(ck)

    def check_barriers(self, x_T, batch, mods, context_kv, grid, blocks=None, key_mask=None, mask_tail=0):
        """블록 구간들의 장벽 검사를 미리 한다(처음 부르기 전에, 코어 없이도: 텐서는 모양·dtype만 쓴다. CPU에 둔 배선의
        텐서로 불러도 장치에서 부를 때와 같은 기록 키가 된다). x_T: 블록 입력과 같은 모양·dtype. -> 이번에 한 검사들."""
        if self.wiring.lnc <= 1:
            return []
        key = (int(x_T.shape[1]) // int(batch), int(batch), int(self.wiring.n_ctx(context_kv)), int(mask_tail))
        n0 = len(self.barrier_checks)
        for i in (range(self.wiring.num_blocks) if blocks is None else blocks):
            while True:
                sched = self.schedules(*key)[i]
                try:
                    for si, seg in enumerate(sched.segments):
                        if seg.kind == "kernel":
                            self._check_segment(key, i, si, seg, x_T,
                                                self._segment_kw(i, seg, mods, context_kv, grid, key_mask))
                    break
                except KernelCompileError as e:
                    code = _sbuf_failure(e)
                    if code is None or not self._descend(key, i, code):
                        raise
        return self.barrier_checks[n0:]

    def _compiler_half(self, i, seg, x_T, mods, context_kv, grid):
        """계획기가 커널로 못 보낸 절반을 장치에서 돌린다. 배선이 half_function으로 순수 torch 함수를 주면 실행기가
        torch.compile(backend="neuron")로 컴파일해(함수마다 한 번, 형상이 바뀌면 torch가 다시 컴파일) 부른다. 출력은
        입력 x_T와 같은 모양·dtype이어야 한다. half_function이 없고 compiler_half가 있으면 그것을 그대로 부른다."""
        w = self.wiring
        h = seg.halves[0]
        hf = getattr(w, "half_function", None)
        if hf is None:
            ch = getattr(w, "compiler_half", None)
            if ch is None:
                raise NotImplementedError(f"block {i} half {h}: {seg.reason}; the wiring has no half_function")
            return ch(i, h, x_T, mods, context_kv, grid)
        fn, args, kwargs = hf(i, h, w.block_spec(i).halves[h], mods, context_kv, grid)
        cf = self._compiled.get(fn)
        if cf is None:
            with _COMPILE_LOCK:
                cf = self._compiled.get(fn)
                if cf is None:
                    cf = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
                    self._compiled[fn] = cf
        with _COMPILE_LOCK if fn not in self._compiled_ran else _NO_LOCK:
            y = cf(x_T, *args, **kwargs)
        self._compiled_ran.add(fn)
        if tuple(y.shape) != tuple(x_T.shape) or y.dtype != x_T.dtype:
            raise RuntimeError(f"block {i} half {h}: compiler-path output {tuple(y.shape)} {y.dtype}, "
                               f"expected {tuple(x_T.shape)} {x_T.dtype}")
        return y

    def _block_once(self, i, x_T, sched, mods, context_kv, grid, sched_key, key_mask=None):
        w = self.wiring
        for si, seg in enumerate(sched.segments):
            if seg.kind == "compiler":
                x_T = self._compiler_half(i, seg, x_T, mods, context_kv, grid)
                continue
            kw = self._segment_kw(i, seg, mods, context_kv, grid, key_mask)
            if self.diagnostics and (self.diag_blocks is None or i in self.diag_blocks):
                # 진단 모드: 단계 커널을 따로 부르고 어텐션은 check=True로(속도 보장 없음. 꺼져 있으면 이 길을 안 탄다)
                recs = []
                x_T = run_stages(x_T, seg.spec, seg.plan, diag=recs, call=self._stage_call(seg), **kw)
                self._diag_collect(i, seg, recs, key_mask)
                continue
            seen = id(seg) in self._seg_seen
            if seg.kind == "stages":
                # head 묶음(seg.head_groups > 1)이면 셀프 어텐션을 묶음마다 부르고 잇는다(stage_calls.head_group_call)
                x_T = run_stages(x_T, seg.spec, seg.plan, call=self._stage_call(seg), **kw)
                if not seen:
                    self._first_sync(sched_key, seg)
                continue
            if seen:
                # 이 구간은 이미 장벽 검사·인자 이름 검사·첫 호출 동기화를 마쳤다: 커널만 낸다(호스트 장부 최소)
                x_T = self.block_fn(x_T, seg.spec, seg.plan, **kw)
                continue
            if self.barrier_check and w.lnc > 1:
                self._check_segment(sched_key, i, si, seg, x_T, kw)
            x_T = kcall(self.block_fn, x_T, seg.spec, seg.plan, **kw)
            self._first_sync(sched_key, seg)
        return x_T

    def _first_sync(self, sched_key, seg):
        """커널(일정 키, 명세, 계획)을 처음 부르면 장치를 기다리고 그 구간을 본 것으로 적는다. TorchNeuron은 컴파일
        실패를 나중의 동기화에서 낼 수 있어, 첫 호출을 _block의 try 안에서 끝내야 사다리가 SBUF 할당 실패를 잡는다
        (장벽 검사를 껐을 때: 리뷰 재현). 같은 커널을 쓰는 다른 블록은 기다리지 않는다(통과 하나에서 커널 종류마다
        한 번, 둘째 통과부터 0번)."""
        kind = (sched_key, seg.spec, seg.plan)
        if kind not in self._ran:
            neuron = getattr(torch, "neuron", None)
            if neuron is not None and getattr(self.wiring.device, "type", None) == "neuron":
                neuron.synchronize()
            self._ran.add(kind)
        self._seg_seen[id(seg)] = seg

    def _diag_collect(self, i, seg, recs, key_mask):
        """진단 모드 기록: 어텐션 단계마다 log 분모(최소, 최대, 유효 query만), 빠른 경로면 C'와 lse 최소(= log 분모 최소 +
        C'), diagnostics="full"이면 q·k로 CPU에서 계산한 정확한 최대 점수와 lse 최소(유효 key·query만)."""
        import math
        mask = None if key_mask is None else key_mask.float().cpu()
        for r in recs:
            half = seg.halves[r["half"]]
            den = r["den"].float().cpu()                                     # [G, Tq]
            G, Tq = den.shape
            B = G // r["heads"]
            valid_q = torch.ones(B, Tq, dtype=torch.bool) if mask is None or r["kind"] != "self" else mask > 0
            vq = valid_q.repeat_interleave(r["heads"], 0)                   # [G, Tq]
            ld = torch.log(den[vq].double())
            c = r["score_max"]
            cp = None if c is None else math.ceil(float(c) / math.log(2.0)) * math.log(2.0)
            row = {"block": i, "half": half, "kind": r["kind"], "path": "general" if c is None else "fast",
                   "C": c, "C_prime": cp, "log_den_min": float(ld.min()), "log_den_max": float(ld.max()),
                   "lse_min": None if cp is None else float(ld.min()) + cp}
            if self.diagnostics == "full":
                row.update(_exact_scores(r, mask if r["kind"] == "self" else None))
            self.diag_records.append(row)

    def diag_summary(self):
        """진단 기록을 블록·절반별 표로(블록마다 가장 나쁜 값)."""
        out = {}
        for r in self.diag_records:
            k = (r["block"], r["half"])
            o = out.setdefault(k, dict(r))
            for f, pick in (("log_den_min", min), ("lse_min", min), ("max_score", max), ("lse_min_exact", min)):
                if r.get(f) is not None and o.get(f) is not None:
                    o[f] = pick(o[f], r[f])
            o["log_den_max"] = max(o["log_den_max"], r["log_den_max"])
        return [out[k] for k in sorted(out)]

    def _block(self, i, x_T, sched, mods, context_kv, grid, sched_key=None, key_mask=None):
        """블록 i. 컴파일이 SBUF 할당 실패로 멈추면 다음 칸으로 내려가 블록을 처음부터 다시 한다(입력 x_T는 그대로)."""
        sched_key = sched_key or self.last_schedule_key
        while True:
            try:
                return self._block_once(i, x_T, sched, mods, context_kv, grid, sched_key, key_mask)
            except Exception as e:  # noqa: BLE001 (TorchNeuron은 컴파일 실패를 여러 예외로 낸다)
                code = _sbuf_failure(e)
                if code is None or sched_key not in self._schedules or not self._descend(sched_key, i, code):
                    raise
                sched = self._schedules[sched_key][i]

    def run_blocks(self, x_T, batch, mods, context_kv, grid, blocks=None, skip_blocks=(), key_mask=None,
                   mask_tail=0, n_ctx=None):
        """장치의 잔차 x_T [D, B*L]를 블록들에 차례로 통과시킨다(블록 일정, 사다리, 장벽 검사, 폴백 기록이 붙는다).

        blocks: 블록 번호들(None이면 전부), skip_blocks: 그중 건너뛸 것. key_mask: [B, L] fp32 마스크(명세에 마스크가
        켜진 절반이 있을 때). device_mask가 같은 mask_tail로 돌려준 장치 마스크면 그대로 쓰고, 그 밖의 마스크(CPU, 직접
        만든 장치 텐서)는 여기서 계약을 검사하고 올린다(값 0/1, 꼬리 밖 모두 1, 샘플마다 유효 키 1개 이상. 어기면
        ValueError). mask_tail: 계획의 꼬리 key 수. n_ctx: None이면 wiring.n_ctx(context_kv).
        통과(forward_cpu)와 프롬프트당 한 번 도는 블록(텍스트 블록 등)이 같이 쓴다. -> 블록을 지난 x_T."""
        w = self.wiring
        B = int(batch)
        if key_mask is not None:
            key_mask = self._checked_mask(key_mask, mask_tail)
        n_ctx = (w.n_ctx(context_kv) if hasattr(w, "n_ctx") else 0) if n_ctx is None else int(n_ctx)
        key = (int(x_T.shape[1]) // B, B, int(n_ctx), int(mask_tail))
        self.schedules(*key)
        self.last_schedule_key = key
        skip = set(int(i) for i in skip_blocks)
        for i in (range(w.num_blocks) if blocks is None else blocks):
            if i in skip:
                continue
            x_T = self._block(i, x_T, self._schedules[key][i], mods, context_kv, grid, key, key_mask)
        return x_T

    def begin_pass(self, x, timesteps, context_kv):
        """배선의 begin_pass(없으면 예전 면: patchify_cpu, timestep_modulation, embed, n_ctx). 장치 문맥 안에서 부른다."""
        w = self.wiring
        if hasattr(w, "begin_pass"):
            return w.begin_pass(x, timesteps, context_kv)
        patches_T, grid, crop = w.patchify_cpu(x)
        mods = w.timestep_modulation(timesteps)
        return Pass(x_T=w.embed(patches_T), batch=int(x.shape[0]), mods=mods, grid=grid, n_ctx=w.n_ctx(context_kv),
                    state=(int(x.shape[0]), grid, crop))

    def end_pass(self, x_T, p):
        """배선의 end_pass(없으면 예전 면: final, unpatchify_cpu)."""
        w = self.wiring
        if hasattr(w, "end_pass"):
            return w.end_pass(x_T, p)
        B, grid, crop = p.state
        return w.unpatchify_cpu(w.final(x_T, p.mods), B, grid, crop)

    def forward_cpu(self, x, timesteps, context_kv, skip_blocks=()):
        """통과 하나: begin_pass -> 블록(run_blocks) -> end_pass. 입력과 출력은 CPU 텐서(모양은 배선이 정한다. Anima:
        x [B, C, T, H, W], timesteps [B] -> [B, C_out, T, H, W] float32).

        skip_blocks: 부르지 않을 블록 번호(실행 옵션. 예: MOSS 비조건 통과의 블록 22). 통과마다 길이와 블록 수가 달라도
        된다(일정은 (샘플당 토큰, 배치, context 길이, 마스크 꼬리)마다 따로 만든다)."""
        w = self.wiring
        dev = w.device
        neuron = getattr(torch, "neuron", None)
        if neuron is None or dev.type != "neuron":
            raise RuntimeError("forward_cpu needs the wiring on a neuron device")
        with neuron.device(dev.index or 0):
            p = self.begin_pass(x, timesteps, context_kv)
            km = None if p.key_mask is None else self.device_mask(p.key_mask, p.mask_tail)
            x_T = self.run_blocks(p.x_T, p.batch, p.mods, context_kv, p.grid, blocks=p.blocks,
                                  skip_blocks=skip_blocks, key_mask=km, mask_tail=p.mask_tail, n_ctx=p.n_ctx)
            want = w.residual_dtype()
            if x_T.dtype != want:
                raise RuntimeError(f"residual stream is {x_T.dtype}, expected {want}")
            self.last_residual_dtype = x_T.dtype
            out = self.end_pass(x_T, p)
        if self.check_finite and not bool(torch.isfinite(out).all()):
            raise RuntimeError(f"non-finite DiT output (timesteps {torch.as_tensor(timesteps).tolist()})")
        return out

    def summary(self):
        s = {"barriers": self.barriers, **getattr(self.wiring, "summary", dict)()}
        bc = self.barrier_checks
        s["barrier_check"] = {"enabled": self.barrier_check, "segments": len(bc),
                              "compiled": sum(not c["cached"] for c in bc),
                              "seconds": round(sum(c["seconds"] for c in bc), 1)}
        s["rung_events"] = list(self.rung_events)
        s["size_events"] = list(self.size_events)
        if self.last_schedule_key is not None:
            sch = self._schedules[self.last_schedule_key]
            s["schedule_key"] = list(self.last_schedule_key)
            s["single_kernel_blocks"] = sum(x.single_kernel for x in sch)
            s["rungs"] = sorted({x.rung for x in sch})
            s["head_groups"] = sorted({g.head_groups for x in sch for g in x.segments if g.kind == "stages"})
            s["fallbacks"] = [list(map(str, f)) for f in self.fallbacks()]
            s["notes"] = sorted({n for x in sch for n in x.notes})
        return s
