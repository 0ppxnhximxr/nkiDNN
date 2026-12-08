"""블록 커널을 칩 없이 컴파일만 한다(호스트 CPU의 neuronx-cc). attention2_fm이 든 블록의 SBUF 할당 실패를 조사하는 도구.

    NKIDNN_SRC=<소스> bash ~/nkidnn/remote/run.sh ~/nkidnn/k2-attn/remote/a2_block_compile.py \
        --tool <scripts/remote/spec_block_check.py> --variant ref|gen --shape anima|anima_odd --B 2 --res bf16 \
        --art <폴더> [--attn fm] [--params '{"1:cross_half_fm": {"n_hn": 1}}'] [--run-out <npz>]

spec_block_check.py(L 트랙)에서 입력·명세·커널 호출 인자를 만드는 함수를 빌려 쓰고(읽기만), nki.execute 대신 같은 경로로
NEFF까지만 만든다(a2_ir_same.compile_only). --params는 생성기 계획(block_gen.simple_plan)의 단계별 일정 인자라 소스를 고치지
않고 바꿔 본다. --run-out을 주면 칩에서 돌려(corerun 안에서) spec_block_check.py run과 같은 npz를 남긴다. 결과 JSON 한 줄:
성공 여부, 걸린 시간, 실패면 오류 요약과 할당기 로그의 "10 biggest memlocs".

조사 결과(2026-12-07, main af9b5cf + K2-T2. Anima 블록, 잔차 bf16, 융합 크로스. 함께 쓴 도구: a2_mlir_live.py):
- 컴파일만: 배치 2(토큰 8192)는 ref(dit_block_fused_fm)·gen(block_gen_fm) 모두 attention2_fm이면 NCC_EGCA111, ref를
  attention_fm으로 하면 성공. 토큰 4160 배치 1도 ref·gen 모두 실패. gen 계획에 크로스 n_hn 1을 주면 두 구성 모두 성공.
  attention2_fm chunk_q 1024는 배치 2만 살리고 토큰 4160은 여전히 실패.
- 프로그램 순서의 살아 있는 구간(a2_mlir_live.py): 봉우리는 a2 블록과 fm 블록 모두 207,272 B(예산 212,984의 97.3 %)이고
  그때 살아 있는 텐서는 전부 크로스 절반의 것이다(cross_half.py 139,688 B + 그 안의 norm.py 67,584 B). n_hn 1이면
  190,888 B. 크로스 절반의 호스트 계획(cross_half_plan(2048, 2048, 128, 512, 1, 512, ...))은 n_hn 2에서 210,192 B,
  n_hn 1에서 193,808 B다(잔차 fp32는 n_hn 2에서 193,808 B라 실패하지 않는다).
  범위: 이 봉우리는 배치 2(토큰 8192)의 이야기다. 토큰 4160 배치 1의 실패는 이 도구로 설명되지 않는다(4160은 추적한
  프로그램에 코어별 분기가 있어 프로그램 순서 근사가 맞지 않는다). 4160에서 확인된 것은 대조뿐이다: attention2_fm을
  줄여도 실패(chunk_q 1024, 적대 리뷰에서는 더 크게 줄여도 실패), 크로스 n_hn 1이면 성공, 잔차 fp32면 성공.
- 칩(gen 계획에 크로스 n_hn 1, --run-out): 두 구성 모두 컴파일·실행되고 ref fm 블록(크로스 기본 계획) 대비 출력 상대 L2가
  1.69e-5(배치 2, 다른 값 비율 7.6e-5), 1.41e-5(토큰 4160, 6.8e-5), 최대 절대 차 4.0이다. 두 어텐션 커널의 차이 수준이다.
원인: 크로스 절반 커널이 SBUF를 혼자 쓴다고 보고 예산의 97~99 %까지 계획한다. 블록 커널은 세 절반을 한 프로그램에
넣으므로 스케줄러가 옮긴 이웃 절반의 명령·DMA 버퍼가 크로스 구간과 겹치는데, 남는 여유가 2~3 %뿐이라 할당이 실패한다.
이웃이 무엇이냐(attention2_fm인가 attention_fm인가, 절반이 셋인가 둘인가)에 따라 겹침이 달라 특정 조합에서만 드러난다.
할당기 로그의 memloc 이름을 텐서로 잇지 못해 겹치는 버퍼의 목록은 추론이다. attention2.py 밖(크로스 절반의 계획 예산,
또는 생성기 계획이 n_hn을 고르는 일)에서 고칠 문제다.
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a2_ir_same import compile_only  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tool", required=True, help="spec_block_check.py 경로(입력·인자 만들기만 빌린다)")
    p.add_argument("--variant", default="ref")
    p.add_argument("--shape", default="anima")
    p.add_argument("--B", type=int, default=2)
    p.add_argument("--res", default="bf16")
    p.add_argument("--attn", default="a2")
    p.add_argument("--params", default=None,
                   help='gen 계열의 단계별 일정 인자(JSON), 예: {"1:cross_half_fm": {"n_hn": 1}}. 소스를 고치지 않고 바꿔 본다')
    p.add_argument("--art", required=True)
    p.add_argument("--run-out", default=None,
                   help="주면 컴파일만 하지 않고 칩에서 돌려(nki.execute, corerun 안에서) 출력을 spec_block_check.py run과 같은 "
                        "npz로 남긴다(spec_block_check.py compare로 대조)")
    args = p.parse_args()
    spec_ = importlib.util.spec_from_file_location("sbc", os.path.expanduser(args.tool))
    sbc = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(sbc)
    ns = argparse.Namespace(shape=args.shape, B=args.B, res=args.res, cross="fused", seed=0, halves="sa,ca,ff")
    inp, spec = sbc.build(ns)
    kern, a, kw, _ = sbc.variant_call(args.variant, inp, spec, sbc.ROLES, args.attn)
    if args.params:
        assert args.variant in ("gen", "gen_all"), "--params needs the generator path"
        from nkidnn.kernels.block_gen import simple_plan
        c = {j: (inp["c_self"] if r == "sa" else inp["c_cross"]) for j, r in enumerate(sbc.ROLES) if r in ("sa", "ca")}
        prm = {(int(k.split(":")[0]), k.split(":")[1]): v for k, v in json.loads(args.params).items()}
        kw = dict(kw, plan=simple_plan(spec, score_max=c, barriers="split" if args.variant == "gen" else "all",
                                       params=prm))
    art = os.path.abspath(os.path.expanduser(args.art))
    os.makedirs(art, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = art
    t0 = time.time()
    info = dict(variant=args.variant, shape=args.shape, B=args.B, res=args.res, attn=args.attn, params=args.params,
                src=os.environ.get("NKIDNN_SRC"), art=art)
    try:
        if args.run_out:
            import hashlib
            import numpy as np
            y, raw = sbc.out_bytes(sbc.call(kern, "chip", a, kw))
            meta = dict(info, mode="chip", dtype=str(y.dtype), out_shape=list(y.shape),
                        sha256=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
                        finite=bool(np.isfinite(y.astype(np.float32)).all()), plan=repr(kw.get("plan")))
            out = os.path.expanduser(args.run_out)
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            np.savez(out, raw=raw, meta=json.dumps(meta))
            info.update(finite=meta["finite"], sha256=meta["sha256"][:16])
        else:
            compile_only(kern, **a, **kw)
        info.update(ok=True)
    except Exception as e:      # 컴파일 실패를 기록한다
        info.update(ok=False, error=str(e)[-400:])
    info["compile_s"] = round(time.time() - t0, 1)
    log = os.path.join(art, "log-neuron-cc.txt")
    if os.path.exists(log):
        txt = open(log, errors="replace").read()
        m = re.search(r"10 biggest memlocs:\n((?:_mem_\S+ \d+\n)+)", txt)
        if m:
            info["biggest"] = m.group(1).split("\n")[:10]
        m = re.findall(r"NCC_\w+", txt)
        info["codes"] = sorted(set(m))
    print(json.dumps(info), flush=True)
    sys.exit(0 if info.get("ok") else 1)


if __name__ == "__main__":
    main()
