"""컴파일 시점 코어 장벽 검사(호스트)와 그 통과 기록.

LNC 2에서는 두 물리 코어가 블록 커널을 나눠 실행한다. 한 코어가 쓴 HBM을 다른 코어가 장벽 없이 읽으면 경쟁인데, 칩
출력 대조로는 드러나기도 숨기도 한다(앞 호출이 HBM에 남긴 값이 가린다). 그래서 실행기는 처음 만드는 블록 커널마다
neuronx-cc의 코어 장벽 검사기(kernel.enable_core_barrier_checker)를 켜고 컴파일만 해 본다(barrier_check. 코어를 쓰지
않는다. 경쟁이면 NCC_IXLB034로 멈춘다). 이 컴파일이 블록 하나에 수 분에서 20분이라 통과 기록을 디스크에 남긴다.

기록의 키(K1-T9):

    IR 키   = sha256(형식 판, IR 글의 sha256, 컴파일 조건)
              IR 글: 검사 컴파일에 넘기는 바로 그 추적 결과(NKI MLIR)를 위치 정보(loc) 없이 출력한 글. 명령의 종류·순서·
              피연산자·버퍼 할당·텐서 모양과 dtype이 모두 들어 있다. 주석, 빈 줄, 함수 위치가 바뀌어도 같다.
              컴파일 조건: nki·neuronx-cc 버전, 컴파일 옵션(target, lnc, 검사기 켬 등. 산출물 경로·출력 경로·로그
              옵션만 뺀 전부), 환경 변수(NEURON_CC_FLAGS와 NKI_*. 캐시·로그·산출물 위치를 정하는 NKI_* 몇 개만 뺀다:
              _ENV_IGNORED).
              IR과 조건이 같으면 컴파일러가 받는 것이 같으므로 검사 결과도 같다.
    별칭 키 = sha256(형식 판, 커널 이름, 추적 소스 해시, 정적 인자 repr(명세·계획 등), 텐서 모양·dtype, LNC, 커널
              객체의 컴파일 옵션(compile_conditions(kernel._compile_opts()): .disable_dead_code_elim() 같은 옵션이 다르면
              다르다), 추적 프런트엔드, 파이썬·nki·neuronx-cc 버전, target과 위의 환경 변수) -> IR 키
              추적 소스 해시: nkidnn/kernels/*.py, 커널을 정의한 파일, 이 파일(barrier.py. 추적 중에 _zeros 등이 돈다),
              그리고 그 파일들이 (함수 안에서라도) import하는 nkidnn 모듈(blockspec.py, callcheck.py, 패키지 __init__)의
              내용. 추적이 읽는 코드가 하나라도 바뀌면 별칭이 맞지 않는다(추적으로 IR 기록을 찾으므로 안전한 쪽이다).
              파일 내용은 디스크를 그때 읽지 않고, 패키지를 처음 import할 때 찍은 값(nkidnn.SOURCE_SNAPSHOT: nkidnn 안
              모든 .py의 sha256·mtime·크기)을 쓴다. 범위에 들어온 nkidnn 파일이 스냅숏에 없으면(import 뒤에 생긴 파일)
              오류다. nkidnn 밖의 파일(스크립트에서 정의한 커널)만 처음 쓸 때 읽은 값을 쓴다.
              별칭을 읽고 쓰기 직전에 다시 대조하고, 다르면 SourceChangedError(파일 이름과 함께)를 낸다: (가) 디스크의
              sha256이 스냅숏과 다르다, (나) 로드된 모듈의 pyc 머리에 적힌 소스 mtime·크기가 스냅숏과 다르고 그 pyc가
              스냅숏 뒤에 쓰였다(패키지 import와 그 모듈 import 사이에 디스크가 바뀌었다). 프로세스가 import한 뒤 디스크의
              커널 소스가 바뀌면(공유 소스 트리를 갱신하는 등) 별칭이 "디스크의 소스"를 "메모리의 프로그램"의 통과에 잘못
              잇기 때문이다. 그 프로세스는 다시 띄운다.
              남는 한계(모두 "프로세스가 도는 중에 소스 트리를 갱신하지 않는다"를 어겨야 생긴다):
              - 패키지 import와 모듈 import 사이에 바뀌었다가 같은 초 안에 같은 크기로 돌아온 경우, pyc를 쓰지 못하는
                환경(PYTHONDONTWRITEBYTECODE, 쓸 수 없는 __pycache__, 해시 기반 pyc)에서 그 사이에 바뀌었다가 돌아온
                경우(A-B-A)는 잡지 못한다.
              - 바꾼 판(B)을 원래 mtime 그대로 되돌려 놓고(tar 풀기, cp -p, rsync -a) B의 유효한 pyc가 이미 있으면, 그
                pyc가 다시 쓰이지 않아(머리가 B의 mtime·크기와 맞는다) pyc 대조가 보지 못한다(A-B-A의 한 꼴, 리뷰 재현
                f_abatar).
              - 내용은 같고 mtime만 바뀐 파일(같은 파일을 다시 올림, touch)을 다른 프로세스가 다시 컴파일하면 pyc 머리가
                바뀌어, 먼저 떠 있던 프로세스가 거짓 SourceChangedError를 낸다(멈추는 쪽이고 다시 띄우면 풀린다).
              - 뒤로 미루는 개선: nkidnn 모듈을 import하는 순간의 소스 stat·sha256을 기록하는 import hook을 두면 위의
                한계가 모두 사라진다(pyc에 기대지 않고 import한 그 판을 기록하므로).
              그래서 규칙: 프로세스가 뜨는 동안과 도는 동안 소스 트리를 갱신하지 않는다. 공유 소스를 갱신할 때는 그 트리를
              쓰는 프로세스가 없는지 먼저 본다.

ensure_barrier_checked의 순서: 별칭이 있고 그 IR 키의 기록이 있으면 추적 없이 통과. 아니면 추적만 해서 IR 키를 구하고,
그 기록이 있으면 별칭을 쓰고 통과(커널 파일에 주석만 더한 경우 등). 없으면 그 추적 결과를 그대로 컴파일해 검사하고,
통과하면 기록과 별칭을 쓴다. 실패는 기록하지 않는다(KernelCompileError). 추적 비용은 검사 컴파일의 6~16%다(인스턴스
실측: Anima 1024² 블록 18초, MOSS 결합 블록 4224토큰 35초, 8192토큰 80초. 검사 컴파일은 110~170, 400, 1300초).
추적한 IR 글은 디스크에 남기지 않는다(34~153 MB). 해시만 기록에 적는다.

저장: <기록 폴더>/v2/ir/<IR 키>.json, <기록 폴더>/v2/alias/<별칭 키>.json. 기록 폴더는 record_dir 인자,
$NKIDNN_BARRIER_CHECK_DIR, ~/.cache/nkidnn/barrier_check 순. 파일마다 "format"(판 번호)이 있고 판이 다른 파일은 읽지
않는다. 예전 형식(<기록 폴더>/<폴더 해시 키>.json)은 그 IR을 모르므로 읽지 않는다.

실행 중에 커널이나 모듈 속성(커널 함수, 그 커널이 부르는 하위 커널 등)을 바꿔 끼우는 검증 스크립트는 반드시 임시 기록
폴더(record_dir 인자나 $NKIDNN_BARRIER_CHECK_DIR)를 쓴다. 바꿔 끼운 프로세스는 디스크 소스가 그대로라 소스 해시가 같아
별칭에 적중하고, 기본 기록 폴더의 기록을 오염시키거나 잘못 건너뛴다.

커널 프로그램이 아니라 호스트 코드라 nkidnn/kernels 밖에 둔다(kernels 폴더 파일이 바뀌면 별칭과 NKI 추적 캐시가 모두
무효가 된다). 커널은 이 모듈을 import하지 않는다. nki 0.8.0의 내부 함수를 쓴다(공개 API에 "검사기를 켜고 컴파일만"과
"추적만"이 없다). 버전을 올리면 다시 확인한다.
"""

import ast
import dataclasses
import hashlib
import io
import json
import os
import sys
import threading
import time

RECORD_FORMAT = "nkidnn-barrier-record/2"
ALIAS_FORMAT = "nkidnn-barrier-alias/2"
RECORD_SUBDIR = "v2"

BARRIER_RACE_CODE = "NCC_IXLB034"                  # 코어 장벽 검사기가 찾은 경쟁
SBUF_FAILURE_CODES = ("NCC_EGCA111", "NCC_IBIR229")   # SBUF 할당 실패(계획 사다리가 다음 칸으로 내려가는 실패)

# 컴파일 옵션 가운데 컴파일러가 받는 프로그램·설정과 무관한 것(산출물 위치, 로그). 나머지 필드는 모두 IR 키에 들어간다
# (nki가 필드를 더하면 그 필드도 키에 들어간다).
_OPTS_IGNORED = ("artifacts_dir", "output_path", "verbose", "verbose_neuronx_cc", "print_ir_after_all", "dump_mlir")
# 키에 넣는 환경 변수: NEURON_CC_FLAGS와 NKI_*(nki 0.8.0이 읽는 것: NKI_COMPILE_MODE, NKI_USE_COLZ, NKI_PRECISE_FP,
# NKI_PREFETCH_RING_SIZE, NKI_LNC1_SHARED_HBM 등. 새로 생기는 것도 들어간다). 추적·컴파일 결과와 무관한 캐시·로그·산출물
# 위치 변수만 뺀다(run.sh가 켜는 NKI_ENABLE_TRACE_CACHE 등: 넣으면 켜고 끄는 것만으로 기록이 갈린다).
_ENV_KEYS = ("NEURON_CC_FLAGS",)
_ENV_PREFIX = "NKI_"
_ENV_IGNORED = ("NKI_ENABLE_TRACE_CACHE", "NKI_DISABLE_TRACE_CACHE", "NKI_DISABLE_COMPILE_CACHE", "NKI_COMPILE_CACHE_URL",
                "NKI_VERBOSE_COMPILE", "NKI_TRACEBACK_FILTERING", "NKI_ARTIFACTS_DIR", "NKI_TRACE_CACHE_*",
                "NKI_LOG_KERNEL_CALL*")

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../nkidnn
_KERNELS_DIR = os.path.join(_PKG_DIR, "kernels")


class KernelCompileError(RuntimeError):
    """커널 컴파일 실패. code: 컴파일러 오류 코드(NCC_...) 또는 None."""

    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


def compile_code(msg):
    """컴파일러 메시지에서 오류 코드(NCC_xxxx000)를 찾는다. 없으면 None."""
    import re
    m = re.search(r"NCC_[A-Z]{4}\d{3}", str(msg))
    return m.group(0) if m else None


# ---------------------------------------------------------------- 추적과 검사 컴파일

def _zeros(t):
    import numpy as np
    if not hasattr(t, "shape") or not hasattr(t, "dtype"):
        return t
    dt = _dtype_name(t)
    if dt == "bfloat16":
        import ml_dtypes
        return np.zeros(tuple(t.shape), ml_dtypes.bfloat16)
    return np.zeros(tuple(t.shape), np.dtype(dt))


def _dtype_name(t):
    return str(t.dtype).replace("torch.", "")


def _versions():
    """(파이썬, nki, neuronx-cc) 버전. neuronx-cc가 없는 곳(WSL 시뮬레이터)은 None."""
    import importlib.metadata as md
    try:
        import nki
        nki_v = getattr(nki, "__version__", None) or md.version("nki")
    except Exception:  # noqa: BLE001
        nki_v = None
    try:
        ncc_v = md.version("neuronx-cc")
    except Exception:  # noqa: BLE001
        ncc_v = None
    return ("%d.%d.%d" % sys.version_info[:3], nki_v, ncc_v)


def _key_env():
    """키에 넣는 환경 변수 {이름: 값}(_ENV_KEYS, NKI_*에서 _ENV_IGNORED를 뺀 것)."""
    import fnmatch
    out = {}
    for k, v in os.environ.items():
        if k in _ENV_KEYS or (k.startswith(_ENV_PREFIX) and not any(fnmatch.fnmatchcase(k, p) for p in _ENV_IGNORED)):
            out[k] = v
    return dict(sorted(out.items()))


def compile_conditions(opts):
    """IR 키에 들어가는 컴파일 조건(IR 글 밖에서 검사 결과를 바꿀 수 있는 것): 버전, 컴파일 옵션, 컴파일러 환경."""
    fields = {f.name: getattr(opts, f.name) for f in dataclasses.fields(opts) if f.name not in _OPTS_IGNORED}
    return {"versions": list(_versions()), "opts": repr(sorted(fields.items())),
            "env": _key_env()}


def ir_key(ir_sha, conditions):
    """IR 키 = sha256(형식 판, IR 글의 sha256, 컴파일 조건)."""
    text = json.dumps([RECORD_FORMAT, ir_sha, conditions], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _ir_text(module):
    buf = io.StringIO()
    module.operation.print(file=buf, enable_debug_info=False, use_local_scope=True)
    return buf.getvalue()


def _check(kernel, kwargs, artifacts_dir=None, checker=True, compile_if=None):
    """추적 한 번 -> IR 키 -> (compile_if(IR 키)가 참이면) 그 추적 결과를 컴파일. nki의 compile_kernel_to_nir +
    _compile_bir_to_neff(compile_to_bir)와 같은 단계를 같은 인자로 밟되, 추적 결과(MLIR 모듈)를 컴파일 전에 위치 정보
    없이 출력해 해시를 잡는다. compile_if가 None이면 늘 컴파일한다.
    -> {"ir_key", "ir_sha", "ir_chars", "lnc", "conditions", "compiled", "trace_seconds", "compile_seconds"}.
    추적이나 컴파일이 실패하면 KernelCompileError(code, 메시지 일부)."""
    import shutil
    import tempfile

    from nki._backends.context import nki_ir_context
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.compiler.ncc_driver import compile_mlir_to_bir

    allkw = {k: _zeros(v) for k, v in kwargs.items()}
    kern, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(0), **allkw)
    if checker:
        kern = kern.enable_core_barrier_checker()
    inputs = kern._bind_args((), allkw)
    if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
    tmp = artifacts_dir or tempfile.mkdtemp(prefix="nkidnn_barrier_check_")
    info = {}
    try:
        opts = kern._compile_opts()
        opts = dataclasses.replace(opts, artifacts_dir=tmp, output_path=f"{tmp}/kernel.neff")
        try:
            nir = None
            with nki_ir_context(pipeline_options=opts.nki_opt_pipeline_options) as context:
                t0 = time.perf_counter()
                res = frontend.compile(context, kern, inputs=inputs, target=opts.target, lnc=opts.lnc,
                                       artifacts_dir=opts.artifacts_dir, output_names=None,
                                       enable_device_dump=opts.enable_device_dump, debug=opts.debug,
                                       lower_dma_transpose=opts.lower_dma_transpose)
                trace_s = time.perf_counter() - t0
                text = _ir_text(res.module)
                sha = hashlib.sha256(text.encode()).hexdigest()
                cond = compile_conditions(opts)
                key = ir_key(sha, cond)
                info = {"ir_key": key, "ir_sha": sha, "ir_chars": len(text), "lnc": int(opts.lnc),
                        "conditions": cond, "compiled": False, "trace_seconds": round(trace_s, 1),
                        "compile_seconds": 0.0}
                del text
                if compile_if is not None and not compile_if(key):
                    return info
                t1 = time.perf_counter()
                with open(os.path.join(tmp, "module.mlir"), "w") as f:     # compile_to_bir와 같다
                    res.module.operation.print(file=f, enable_debug_info=True, use_local_scope=True)
                nir = compile_mlir_to_bir(res.module, res.function_name, opts, tmp, enable_cache=False,
                                          has_collectives=res.has_collectives, mac_count=res.mac_count)
                nir.frontend_time = trace_s
            _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
            info.update(compiled=True, compile_seconds=round(time.perf_counter() - t1, 1))
            return info
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            code = compile_code(msg)
            i = msg.find(code) if code else -1
            what = "core barrier check failed" if code == BARRIER_RACE_CODE else "kernel compile failed"
            raise KernelCompileError(f"{what} ({code}): " + (msg[max(0, i - 20):i + 600] if i >= 0 else msg[-800:]),
                                     code) from e
    finally:
        if artifacts_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)


def barrier_check(kernel, kwargs, artifacts_dir=None, checker=True):
    """kernel(**kwargs)를 LNC 코어 장벽 검사기(kernel.enable_core_barrier_checker())를 켜고 컴파일만 한다. 코어를
    쓰지 않는다(neuronx-cc가 있어야 한다: 인스턴스). 검사기는 두 물리 코어의 메모리 접근 쌍을 모두 비교해, 한 코어가
    쓴 곳을 다른 코어가 장벽 없이 읽거나 쓰면 NCC_IXLB034로 컴파일을 멈춘다. 컴파일이 실패하면(검사기든 SBUF 할당
    NCC_EGCA111 등이든) KernelCompileError(code, 컴파일러 메시지 포함). 이 컴파일은 실제 컴파일과 같은 단계를 거치므로
    SBUF가 넘치는 구성도 여기서 드러난다(계획 사다리가 코어 없이 다음 칸을 고르는 데 쓴다).

    kwargs의 텐서(torch 또는 numpy)는 모양과 dtype만 쓴다(0으로 채운 numpy 배열로 바꾼다). 출력 대조와 달리 경쟁이
    실제로 일어났는지와 무관하게 잡는다(칩 출력으로는 앞 호출이 HBM에 남긴 값이 경쟁을 가렸다).
    checker=False면 검사기 없이 컴파일만 한다(artifacts_dir에 kernel.neff를 남겨 시간을 잴 때).
    기록은 하지 않는다(ensure_barrier_checked가 한다). -> _check의 정보(IR 키, 추적·컴파일 시간).
    """
    return _check(kernel, kwargs, artifacts_dir=artifacts_dir, checker=checker)


def trace_ir(kernel, kwargs):
    """검사 컴파일과 같은 길로 추적만 해서 IR 키를 구한다(컴파일하지 않는다. neuronx-cc가 없어도 된다).
    -> _check의 정보(compiled False)."""
    return _check(kernel, kwargs, checker=True, compile_if=lambda key: False)


# ---------------------------------------------------------------- 소스 해시

_SOURCES_HASH = []


def kernel_sources_hash():
    """nkidnn/kernels/*.py 내용의 sha256(생성기가 인라인하는 커널이 모두 여기 있다). 프로세스에서 한 번 읽는다.
    계획 사다리의 칸 표(spec_runner)가 쓴다. 장벽 검사 기록은 이것이 아니라 IR 키를 쓴다."""
    if _SOURCES_HASH:
        return _SOURCES_HASH[0]
    h = hashlib.sha256()
    for name in sorted(os.listdir(_KERNELS_DIR)):
        if name.endswith(".py"):
            h.update(name.encode())
            with open(os.path.join(_KERNELS_DIR, name), "rb") as f:
                h.update(f.read())
    _SOURCES_HASH.append(h.hexdigest())
    return _SOURCES_HASH[0]


def _module_file(modname):
    """nkidnn 모듈 이름 -> 파일(패키지면 __init__.py). nkidnn 밖이거나 없으면 None."""
    parts = modname.split(".")
    if not parts or parts[0] != "nkidnn":
        return None
    base = os.path.join(os.path.dirname(_PKG_DIR), *parts)
    if os.path.isfile(os.path.join(base, "__init__.py")):
        return os.path.join(base, "__init__.py")
    if os.path.isfile(base + ".py"):
        return base + ".py"
    return None


def _module_name(path):
    """nkidnn 안의 파일 -> 모듈 이름(패키지면 패키지 이름). 밖이면 None."""
    rel = os.path.relpath(os.path.abspath(path), os.path.dirname(_PKG_DIR))
    if rel.startswith(".."):
        return None
    parts = rel[:-3].split(os.sep) if rel.endswith(".py") else None
    if not parts or parts[0] != "nkidnn":
        return None
    return ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)


def _imported_modules(path):
    """파일이 import하는 nkidnn 모듈 이름들(함수 안의 import 포함, 상대 import는 nkidnn 안에서만 푼다). 이름이
    모듈인지 그 안의 객체인지 모르는 from-import는 둘 다 후보로 낸다(파일이 있는 것만 남는다)."""
    with open(path, "rb") as f:
        tree = ast.parse(f.read(), filename=path)
    me = _module_name(path)
    pkg = None
    if me is not None:
        pkg = me if os.path.basename(path) == "__init__.py" else me.rpartition(".")[0]
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if pkg is None:
                    continue
                base = pkg.split(".")
                base = base[:len(base) - (node.level - 1)] if node.level > 1 else base
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            out.add(mod)
            for a in node.names:
                out.add(f"{mod}.{a.name}")
    return {m for m in out if m.startswith("nkidnn")}


def _closure_files(roots):
    """roots(파일들)와, 그 파일들이 import하는 nkidnn 모듈 파일, 그 모듈의 상위 패키지 __init__.py를 따라간 전부."""
    seen, todo = set(), [os.path.abspath(p) for p in roots]
    while todo:
        p = todo.pop()
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        mods = _imported_modules(p)
        me = _module_name(p)
        if me is not None:
            mods.add(me)
        for m in mods:
            parts = m.split(".")
            for i in range(1, len(parts) + 1):          # 상위 패키지의 __init__도 import 때 실행된다
                f = _module_file(".".join(parts[:i]))
                if f is not None and f not in seen:
                    todo.append(f)
    return sorted(seen)


_TRACE_SOURCES = {}
_FIRST_SEEN = {}                    # 스냅숏에 없는 파일(정의 파일 등)을 처음 읽었을 때의 sha256


class SourceChangedError(RuntimeError):
    """이 프로세스가 import한 뒤 디스크의 소스가 바뀌었다(별칭을 쓰면 메모리의 프로그램과 다른 소스를 가리킨다)."""


def _file_sha(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _snapshot():
    """(nkidnn.SOURCE_SNAPSHOT {경로: (sha256, int(mtime), 크기)}, nkidnn.SNAPSHOT_TIME)."""
    import nkidnn
    return getattr(nkidnn, "SOURCE_SNAPSHOT", None) or {}, getattr(nkidnn, "SNAPSHOT_TIME", None)


def _rel(path):
    return os.path.relpath(path, os.path.dirname(_PKG_DIR)).replace(os.sep, "/")


def _src_hash(path):
    """이 프로세스가 실행한 소스의 sha256: nkidnn 안의 파일은 패키지 import 때의 스냅숏(없으면 SourceChangedError),
    nkidnn 밖의 파일은 처음 읽은 값."""
    snap, _ = _snapshot()
    if path in snap:
        return snap[path][0]
    if os.path.abspath(path).startswith(_PKG_DIR + os.sep):
        raise SourceChangedError(
            f"{_rel(path)} is among the barrier-check trace sources but not in the import-time snapshot "
            "(nkidnn.SOURCE_SNAPSHOT): it appeared on disk after this process imported nkidnn. Restart the process.")
    if path not in _FIRST_SEEN:
        _FIRST_SEEN[path] = _file_sha(path)
    return _FIRST_SEEN[path]


def _pyc_source_stat(module):
    """로드된 모듈의 pyc 머리에 적힌 소스 (mtime, 크기)와 pyc 파일의 mtime. 시간 기반 pyc가 아니거나 없으면 None."""
    cached = getattr(module, "__cached__", None)
    if not cached:
        return None
    try:
        with open(cached, "rb") as f:
            head = f.read(16)
        pyc_mtime = os.stat(cached).st_mtime
    except OSError:
        return None
    if len(head) < 16 or int.from_bytes(head[4:8], "little") != 0:      # 해시 기반 pyc는 mtime이 없다
        return None
    return (int.from_bytes(head[8:12], "little"), int.from_bytes(head[12:16], "little")), pyc_mtime


def _loaded_differs(path):
    """path의 모듈이 로드돼 있고, 그 pyc가 스냅숏 뒤에 쓰였는데 머리의 소스 mtime·크기가 스냅숏과 다르면 True(패키지
    import와 그 모듈 import 사이에 디스크가 바뀌었다). 알 수 없으면 False."""
    snap, t0 = _snapshot()
    ent = snap.get(path)
    name = _module_name(path)
    mod = sys.modules.get(name) if name else None
    if ent is None or t0 is None or mod is None:
        return False
    if os.path.abspath(getattr(mod, "__file__", None) or "") != path:
        return False
    ps = _pyc_source_stat(mod)
    if ps is None:
        return False
    (mt, sz), pyc_mtime = ps
    return (mt, sz) != (ent[1] & 0xFFFFFFFF, ent[2] & 0xFFFFFFFF) and pyc_mtime >= t0 - 1.0


def check_sources_unchanged(kernel=None):
    """추적 소스(trace_sources_hash의 파일들)가 이 프로세스가 실행한 것과 같은지 본다: 디스크의 sha256이 스냅숏과
    같고, 로드된 모듈이 스냅숏과 다른 판에서 컴파일되지 않았는가(_loaded_differs). 다르면 SourceChangedError(파일
    이름). 별칭을 읽고 쓰기 직전에 부른다."""
    _, rel, files = _trace_sources(kernel)
    changed = [r for r, p in zip(rel, files) if _file_sha(p) != _src_hash(p)]
    if changed:
        raise SourceChangedError(
            "nkidnn sources changed on disk after this process imported them: " + ", ".join(changed)
            + ". The barrier-check alias would tie the new sources to the program loaded in memory; "
            "restart the process (or restore the files).")
    loaded = [r for r, p in zip(rel, files) if _loaded_differs(p)]
    if loaded:
        raise SourceChangedError(
            "nkidnn modules were loaded from a different version than the import-time snapshot (the file changed "
            "between `import nkidnn` and the module import; its .pyc header disagrees with the snapshot): "
            + ", ".join(loaded) + ". Restart the process without updating the source tree while it starts.")


def _defining_file(kernel):
    import inspect
    f = getattr(kernel, "func", kernel)
    try:
        return os.path.abspath(inspect.getsourcefile(f))
    except (TypeError, OSError):
        return None


def _trace_sources(kernel=None):
    """-> (해시, nkidnn 기준 상대 경로 목록, 절대 경로 목록). 프로세스에서 정의 파일마다 한 번 만든다."""
    df = _defining_file(kernel) if kernel is not None else None
    if df in _TRACE_SOURCES:
        return _TRACE_SOURCES[df]
    roots = [os.path.join(_KERNELS_DIR, n) for n in sorted(os.listdir(_KERNELS_DIR)) if n.endswith(".py")]
    roots.append(os.path.abspath(__file__))
    if df is not None:
        roots.append(df)
    files = _closure_files(roots)
    h = hashlib.sha256()
    top = os.path.dirname(_PKG_DIR)
    rel = [os.path.relpath(p, top).replace(os.sep, "/") for p in files]
    for r, p in zip(rel, files):
        h.update(r.encode() + b"\0")
        h.update(str(_src_hash(p)).encode())
    out = (h.hexdigest(), rel, files)
    _TRACE_SOURCES[df] = out
    return out


def trace_sources_hash(kernel=None):
    """추적이 읽는 소스의 sha256: nkidnn/kernels/*.py, kernel을 정의한 파일, 이 파일(barrier.py), 그리고 그 파일들이
    import하는 nkidnn 모듈(상위 패키지 __init__ 포함)의 내용(이 프로세스가 실행한 것: _src_hash)과 nkidnn 안 상대
    경로. -> (해시, 파일 목록)"""
    h, rel, _ = _trace_sources(kernel)
    return h, rel


# ---------------------------------------------------------------- 기록

def alias_key(kernel, kwargs, lnc):
    """별칭 키(추적 없이 구하는 키): 같은 별칭 키면 추적 결과(IR 글)와 컴파일 조건이 같다. 추적이 읽는 것을 모두
    넣는다: 커널 이름, 추적 소스 해시, 텐서 자리의 모양·dtype과 나머지 인자의 repr(명세·계획), LNC, 커널 객체의 컴파일
    옵션(검사기를 켠 _compile_opts: IR 키와 같은 compile_conditions), 추적 프런트엔드, 버전, target과 환경 변수."""
    sig = []
    for k in sorted(kwargs):
        v = kwargs[k]
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            sig.append((k, tuple(int(n) for n in v.shape), _dtype_name(v)))
        else:
            sig.append((k, repr(v)))
    f = getattr(kernel, "func", kernel)
    name = (getattr(f, "__module__", None), getattr(f, "__qualname__", None) or getattr(kernel, "__name__", None),
            type(kernel).__name__)
    fe, cond = _kernel_conditions(kernel, kwargs)
    env = {**_key_env(), "NEURON_PLATFORM_TARGET_OVERRIDE": os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE")}
    text = repr((ALIAS_FORMAT, name, trace_sources_hash(kernel)[0], tuple(sig), int(lnc), fe,
                 json.dumps(cond, sort_keys=True), _versions(), sorted(env.items())))
    return hashlib.sha256(text.encode()).hexdigest()


def _kernel_conditions(kernel, kwargs):
    """검사 컴파일(_check)과 같은 길로 커널 객체를 풀어(추적은 하지 않는다) (프런트엔드 이름, 컴파일 조건)."""
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    allkw = {k: _zeros(v) for k, v in kwargs.items()}
    kern, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(0), **allkw)
    kern = kern.enable_core_barrier_checker()
    return type(frontend).__name__, compile_conditions(kern._compile_opts())


def records_root(path=None):
    """기록 폴더(판 하위 폴더 포함): <path 또는 $NKIDNN_BARRIER_CHECK_DIR 또는 ~/.cache/nkidnn/barrier_check>/v2."""
    base = os.path.expanduser(path or os.environ.get("NKIDNN_BARRIER_CHECK_DIR", "~/.cache/nkidnn/barrier_check"))
    return os.path.join(base, RECORD_SUBDIR)


def _read(path, fmt):
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("format") == fmt else None


def _write(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, path)


def has_record(key, path=None):
    """IR 키의 통과 기록이 있는가(판이 맞고 ok이고 키가 파일 이름과 같은 것만)."""
    rec = _read(os.path.join(records_root(path), "ir", key + ".json"), RECORD_FORMAT)
    return rec is not None and rec.get("ok") is True and rec.get("ir_key") == key


_CHECK_LOCK = threading.Lock()
_CHECKED = {}                       # 별칭 키 -> IR 키(이 프로세스에서 통과를 확인한 것)


def ensure_barrier_checked(kernel, kwargs, lnc=None, record_dir=None):
    """barrier_check를 커널 프로그램(IR 키)마다 한 번만 한다(모듈 설명의 순서). 통과 기록과 별칭은 기록 폴더에 남아
    다음 프로세스도 건너뛴다. 실패는 기록하지 않고 KernelCompileError를 그대로 낸다(그 커널을 돌리지 않는다).
    LNC 1이면 장벽이 없으므로 하지 않는다. lnc는 추적에 쓰는 LNC(NEURON_LOGICAL_NC_CONFIG)와 같아야 한다.
    별칭을 읽고 쓰기 직전에 디스크의 추적 소스가 이 프로세스가 실행한 것과 같은지 보고, 다르면 SourceChangedError.
    실행 중에 커널이나 모듈 속성을 바꿔 끼우는 검증 스크립트는 record_dir(또는 $NKIDNN_BARRIER_CHECK_DIR)로 반드시 임시
    기록 폴더를 준다(소스 해시가 같아 별칭에 적중하므로 기본 기록 폴더를 오염시키거나 잘못 건너뛴다).
    -> {"key"(IR 키), "alias", "cached"(검사 컴파일을 하지 않았으면 True), "via"("memory"|"alias"|"ir"|"compiled"),
        "seconds"(이번에 쓴 시간), "trace_seconds", "compile_seconds"}"""
    path = record_dir
    env_lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
    lnc = env_lnc if lnc is None else int(lnc)
    if lnc <= 1:
        return {"key": None, "cached": True, "seconds": 0.0, "skipped": "lnc 1", "via": "skipped"}
    akey = alias_key(kernel, kwargs, lnc)
    with _CHECK_LOCK:
        if akey in _CHECKED:
            return {"key": _CHECKED[akey], "alias": akey, "cached": True, "via": "memory", "seconds": 0.0}
        rd = records_root(path)
        check_sources_unchanged(kernel)
        al = _read(os.path.join(rd, "alias", akey + ".json"), ALIAS_FORMAT)
        if al is not None and al.get("alias") == akey and has_record(al.get("ir_key", ""), path):
            _CHECKED[akey] = al["ir_key"]
            return {"key": al["ir_key"], "alias": akey, "cached": True, "via": "alias", "seconds": 0.0}
        t0 = time.time()
        info = _check(kernel, kwargs, checker=True, compile_if=lambda key: not has_record(key, path))
        if info["lnc"] != lnc:
            raise ValueError(f"ensure_barrier_checked: lnc {lnc} does not match the compile LNC {info['lnc']} "
                             "(NEURON_LOGICAL_NC_CONFIG)")
        key = info["ir_key"]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        f = getattr(kernel, "func", kernel)
        kname = f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', '?'))}"
        if info["compiled"]:
            spec, plan = kwargs.get("spec"), kwargs.get("plan")
            _write(os.path.join(rd, "ir", key + ".json"), {
                "format": RECORD_FORMAT, "ok": True, "ir_key": key, "ir_sha": info["ir_sha"],
                "ir_chars": info["ir_chars"], "conditions": info["conditions"], "lnc": lnc, "when": now,
                "kernel": kname, "trace_seconds": info["trace_seconds"], "seconds": info["compile_seconds"],
                "spec_key": spec.key() if hasattr(spec, "key") else None, "plan": repr(plan),
                "tensors": {k: [list(v.shape), _dtype_name(v)] for k, v in kwargs.items()
                            if hasattr(v, "shape") and hasattr(v, "dtype")}})
        check_sources_unchanged(kernel)
        _write(os.path.join(rd, "alias", akey + ".json"), {
            "format": ALIAS_FORMAT, "alias": akey, "ir_key": key, "when": now, "kernel": kname,
            "sources": trace_sources_hash(kernel)[0]})
        _CHECKED[akey] = key
        return {"key": key, "alias": akey, "cached": not info["compiled"], "via": "compiled" if info["compiled"] else "ir",
                "seconds": round(time.time() - t0, 1), "trace_seconds": info["trace_seconds"],
                "compile_seconds": info["compile_seconds"]}

