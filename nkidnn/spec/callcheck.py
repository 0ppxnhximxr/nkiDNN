"""커널 호출 인자 검사(호스트): 커널 서명에 없는 인자를 부르기 전에 TypeError로 막는다.

TorchNeuron eager 호출은 커널에 없는 키워드 인자를 오류 없이 버린다(V 리뷰어 칩 재현: 이름을 잘못 쓴 인자가 조용히
빠지고 결과만 틀린다). 실행기·배선은 커널을 kcall로 부르거나 checked_kernel로 감싸 부른다. block_gen_fm은 추적하는
동안 단계 커널을 부를 때 check_kernel_args를 쓴다.

커널 프로그램이 아니라 호스트 코드라 nkidnn/kernels 밖에 둔다(장벽 검사 기록의 별칭과 NKI 추적 캐시는 kernels 폴더
파일의 내용 해시를 쓴다). nki를 import하지 않는다.
"""

_SIG_OK = {}


def check_kernel_args(kernel, args, kwargs):
    """커널 서명에 인자가 맞는지 본다(맞지 않으면 TypeError). TorchNeuron eager 호출은 커널에 없는 키워드 인자를 오류
    없이 버린다(V 리뷰어 칩 재현). 같은 (커널, 위치 인자 수, 키워드 이름들)은 한 번만 본다."""
    key = (id(kernel), len(args), tuple(sorted(kwargs)))
    if key in _SIG_OK:
        return
    import inspect
    f = getattr(kernel, "func", kernel)
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):
        _SIG_OK[key] = True
        return
    try:
        sig.bind(*args, **kwargs)
    except TypeError as e:
        raise TypeError(f"{getattr(f, '__name__', f)}(): {e}") from None
    _SIG_OK[key] = True


def kcall(kernel, *args, **kwargs):
    """check_kernel_args 뒤에 커널을 부른다(실행기·배선이 eager로 부를 때)."""
    check_kernel_args(kernel, args, kwargs)
    return kernel(*args, **kwargs)


def checked_kernel(kernel):
    """kernel을 부르기 전에 check_kernel_args를 하는 함수(모듈의 커널 이름을 이것으로 바꿔 두면 그 모듈의 모든 호출이
    검사를 받는다: KernelDiT). torch.compile이 추적하는 동안에는 검사하지 않는다(그래프에 파이썬 검사가 들어가지
    않게). 출력은 그대로다."""
    try:
        import torch
        is_compiling = torch.compiler.is_compiling
    except Exception:  # noqa: BLE001 (torch 없는 환경)
        def is_compiling():
            return False

    def call(*args, **kwargs):
        if not is_compiling():
            check_kernel_args(kernel, args, kwargs)
        return kernel(*args, **kwargs)
    call.kernel = kernel
    call.__name__ = getattr(kernel, "__name__", "kernel")
    call.__doc__ = getattr(kernel, "__doc__", None)
    return call
