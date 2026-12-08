"""컴파일만 해서 SBUF 할당이 되는지 본다(칩 실행 없음, 잠금 래퍼 없이 호스트 CPU에서 돈다). 계획 함수 assert의 문턱을 맞출 때 쓴다.

    NKIDNN_SRC=<트리> bash ~/nkidnn/remote/run.sh ~/nkidnn/k1-common/remote/k1_compile_probe.py <구성>... --out <파일>

nki.execute의 경로(추적 -> BIR -> neuronx-cc -> NEFF)를 그대로 타되 마지막 실행 함수만 아무것도 하지 않는 것으로 바꾼다.
구성마다 결과 한 줄: ok(NEFF가 나왔다) / assert(추적 단계 assert, 메시지) / error(컴파일 실패: NCC_ 코드가 있으면 그 줄).
구성 이름은 k1_cases.py(bench 문제는 b:<문제>). 구성의 추정 SBUF(계획 함수 값)는 호출자가 따로 계산해 붙인다.
    mask:<k1_front_mask_check.py의 구성>  키 마스크를 넘기는 attn_front_fm(예: mask:front:D=3072,L=16512,B=1,res=fp32|tail=128|pads=50|rms)
    b:ffn_glu:<문제>                      ffn_glu_fm(scripts/remote/ffn_glu_driver.py를 bench에 끼운다)
--clean: 기록 뒤 산출물 폴더의 큰 중간 파일(ir_dumps, *.colz, nc0*, sg00, log)을 지운다(긴 길이 탐침이 디스크를 채우지 않게).
시간과 최대 RSS는 바깥에서 /usr/bin/time -v로 잰다(구성 하나 = 프로세스 하나로 부른다).
"""

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--art", default=os.path.expanduser("~/nkidnn/out/k1-common/compile_probe"))
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()
    src = os.path.abspath(os.path.expanduser(os.environ["NKIDNN_SRC"]))
    sys.path.insert(0, src)
    sys.path.insert(1, HERE)
    import k1_cases
    import nki
    import nki._standalone.execute  # noqa: F401
    ex = sys.modules["nki._standalone.execute"]      # 패키지가 같은 이름의 함수로 모듈을 가린다
    orig = ex.run_from_bir

    def compile_only(nir, opts, inputs, **kw):
        kw["executor"] = lambda compiled, i, o: None
        return orig(nir, opts, inputs, **kw)
    ex.run_from_bir = compile_only
    def build(name):
        if name.startswith("mask:"):
            import k1_front_mask_check
            p, call, tail, _, in_mask = k1_front_mask_check.build(name[5:])
            call.kw.update(key_mask=in_mask, mask_tail=tail)
            return call.kernel, list(call.args.values()), dict(call.kw), p.lnc
        if name.startswith("b:ffn_glu:"):
            import ffn_glu_check
            ffn_glu_check.setup()
        return k1_cases.build(name)

    for name in a.cases:
        rec = {"case": name, "src": src}
        art = os.path.join(a.art, re.sub(r"[^A-Za-z0-9=._-]", "_", name)[:150])
        os.makedirs(art, exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = art
        t0 = time.time()
        try:
            kern, args, kw, lnc = build(name)
            nki.execute(kern, *args, **kw)
            rec["status"] = "ok" if os.path.exists(os.path.join(art, "kernel.neff")) else "no-neff"
        except AssertionError as e:
            rec.update(status="assert", msg=str(e)[:300])
        except Exception as e:  # noqa: BLE001
            m = str(e)
            i = m.find("NCC_")
            rec.update(status="error", exc=type(e).__name__, msg=(m[i:i + 300] if i >= 0 else m[:300]))
        rec["sec"] = round(time.time() - t0, 1)
        for f in ("module.mlir",):
            p = os.path.join(art, f)
            if os.path.exists(p):
                os.remove(p)
        if a.clean:
            import shutil
            for f in os.listdir(art):
                p = os.path.join(art, f)
                if f in ("ir_dumps", "sg00") or f.startswith("nc0") or f.endswith(".colz") or f.startswith("log-"):
                    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
