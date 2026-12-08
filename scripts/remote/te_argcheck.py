"""T-T5b: 텍스트 인코더 실행기가 eager로 부르는 커널의 인자 이름 검사를 확인한다. 칩을 쓰지 않는다(호스트).

    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/run.sh ~/nkidnn/te/remote/te_argcheck.py

TorchNeuron eager 호출은 커널에 없는 키워드 인자를 조용히 버린다. 실행기는 모든 eager 커널 호출을
block_gen.checked_kernel로 감싸 부른다(te_runner.eager_kernel, te_runner.checked). 커널마다:
- 맞는 인자(필수 위치 인자 자리만, 값은 None)로는 검사가 통과하는지(커널은 부르지 않는다),
- 없는 키워드 인자(no_such_arg)를 더하면 커널을 부르기 전에 TypeError가 나는지.
결과: TE_OUT/te_argcheck.json
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nkidnn.kernels.block_gen import check_kernel_args  # noqa: E402
from nkidnn.kernels.gdn import gdn_fused_fm  # noqa: E402
from nkidnn.models import te_runner as tr  # noqa: E402

OUT = Path(os.path.expanduser(os.environ.get("TE_OUT", "~/nkidnn/out/te")))


def required_positional(wrapped):
    f = getattr(wrapped.kernel, "func", wrapped.kernel)
    return [p.name for p in inspect.signature(f).parameters.values()
            if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]


def main():
    cases = [(name, tr.eager_kernel(name)) for name in tr.EAGER_KERNELS]
    cases.append(("gdn_fused_fm (runner.gdn_kernel)", tr.checked(gdn_fused_fm)))
    rows = []
    for name, wrapped in cases:
        req = required_positional(wrapped)
        args = [None] * len(req)
        check_kernel_args(wrapped.kernel, tuple(args), {})            # 맞는 이름: 통과해야 한다
        try:
            wrapped(*args, no_such_arg=1)
            outcome, msg = "no error", ""
        except TypeError as e:
            outcome, msg = "TypeError", str(e)
        ok = outcome == "TypeError" and "no_such_arg" in msg
        rows.append({"kernel": name, "required_positional": req, "outcome": outcome, "message": msg[:200], "ok": ok})
        print(f"{name:<36} required {len(req)}: {outcome} {msg[:110]!r} -> {'OK' if ok else 'FAIL'}", flush=True)
    res = {"rows": rows, "all_ok": all(r["ok"] for r in rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "te_argcheck.json").write_text(json.dumps(res, indent=1))
    print("PASS" if res["all_ok"] else "FAIL", flush=True)


if __name__ == "__main__":
    main()
