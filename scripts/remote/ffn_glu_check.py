"""ffn_glu_fm 정확성 확인과 성능 측정용 NEFF 만들기(K3-T2).

드라이버(scripts/remote/ffn_glu_driver.py)를 nkidnn.bench의 REGISTRY에 끼워 넣고 nkidnn.bench.core.run_problem으로
돌린다. 판정은 nkidnn.bench.judge(fp64 기준, PyTorch BF16 모사를 분모로 한 비율 1.5 이하, 128토큰 타일 최악 2배).

    # 시뮬레이터(WSL)
    OMP_NUM_THREADS=1 NEURON_LOGICAL_NC_CONFIG=2 bash scripts/sim.sh scripts/remote/ffn_glu_check.py run --suite sim
    # 칩(인스턴스, 잠금 래퍼). 잠금 호출 하나가 10분 안에 끝나게 문제 하나씩(--index) 부른다.
    for i in $(seq 0 17); do NKIDNN_SRC=~/nkidnn/k3-glu/src bash ~/nkidnn/remote/corerun.sh 3 \
        bash ~/nkidnn/remote/run.sh ~/nkidnn/k3-glu/remote/ffn_glu_check.py run --suite chip --mode chip \
        --index $i --out ~/nkidnn/out/k3-glu/glu/check.jsonl; done
    # 성능용 NEFF(정확성도 같이 본다) -> <dir>/<이름>/kernel.neff, meta.json(gflop). 구성 하나씩 부른다.
    # 시간은 act_table_probe.py bench <dir>...(nrtpy device)로 잰다.
    ... ffn_glu_check.py neff --dir ~/nkidnn/out/k3-glu/glu/perf <PERF의 이름>

    # 변이 사본(검증의 검증): ffn_glu_check.py mut --dst <폴더> [이름] 뒤 NKIDNN_SRC=<폴더>/<이름>/src 로
    #   ffn_glu_check.py run --expect fail <문제> (bd_nogate_idx, res32_round)
    # 컴파일 시점 코어 장벽 검사(칩 안 씀): ffn_glu_check.py cb --expect ok|race --tag <이름> <문제>...
    #   지금 소스 ok, barrier_late·barrier_early 사본과 wrong=nobarrier는 race(NCC_IXLB034)여야 한다.

묶음의 각 줄: "<기대> <문제>". 기대는 pass, fail(틀린 변형), record(판정과 무관하게 기록만).
칩 모드에서는 act·res마다 첫 문제에서 실제 torch BF16(인스턴스 CPU)을 같이 돌려 모사와 비교한다(|e_모사/e_torch - 1|).
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("NKIDNN_SRC")
sys.path.insert(0, os.path.expanduser(SRC) if SRC else os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

SUITES = {
    # 시뮬레이터: 작은 폭(같은 코드 경로), 경계(부분 블록, 64 단위 아닌 토큰, B 2), 틀린 변형
    "sim": [
        "pass ffn_glu:D=256,H=512,L=600,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=256,H=512,L=600,act=situ,bg=3.0,ga=6.0,ua=15.0",
        "pass ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,res=bf16,out=bf16",
        "pass ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,res=fp32",
        "pass ffn_glu:D=384,H=640,L=333,B=2,act=situ,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=384,H=640,L=333,B=2,act=swiglu,bias=1,norm=layer,res=bf16,out=bf16",
        "pass ffn_glu:D=256,H=512,L=600,act=situ,norm=layer,res=bf16,out=fp32,ga=6.0,ua=15.0",
        "pass ffn_glu:D=256,H=512,L=1100,act=situ,ga=6.0,ua=15.0,tok_block=256,ln_chunk=128",
        "pass ffn_glu:D=256,H=512,L=1100,act=swiglu,mod=0,tok_block=384,ln_chunk=256",
        "pass ffn_glu:D=256,H=512,L=300,act=swiglu,mod=0,res=fp32",
        "pass ffn_glu:D=256,H=512,L=300,act=swiglu,mod=0,res=fp32,split=tokens",
        "pass ffn_glu:D=384,H=768,L=200,B=2,act=situ,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=256,H=512,L=64,act=swiglu,mod=0,res=bf16,out=bf16",
        "fail ffn_glu:D=256,H=512,L=300,act=swiglu,mod=0,res=fp32,wrong=gate",
        "fail ffn_glu:D=256,H=512,L=300,act=swiglu,mod=0,res=fp32,wrong=nobarrier",
        "fail ffn_glu:D=256,H=512,L=600,act=situ,ga=6.0,ua=15.0,wrong=swap",
        "fail ffn_glu:D=256,H=512,L=600,act=situ,ga=6.0,ua=15.0,wrong=beta",
        "fail ffn_glu:D=256,H=512,L=600,act=situ,ga=6.0,ua=15.0,wrong=gate",
        "fail ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,wrong=swap",
        "fail ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,wrong=gate",
        "record ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,wrong=s1p16",
        # MOSS 텍스트 블록 꼴(SiTU, bias, 변조·gate 없음): 토큰 나누기, 은닉 나누기 + bf16 잔차
        "pass ffn_glu:D=384,H=640,L=333,act=situ,mod=0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=256,H=512,L=300,act=situ,mod=0,bias=1,res=bf16,out=bf16,ga=6.0,ua=15.0",
        "fail ffn_glu:D=384,H=640,L=333,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,wrong=bdroll",
        # 일반 SiTU + bias, gate 없음 + b_d(SwiGLU), shift 없음 + 배치 2(토큰 나누기, 은닉 나누기)
        "pass ffn_glu:D=384,H=640,L=333,act=situ,bg=3.0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,bias=1",
        "pass ffn_glu:D=384,H=640,L=333,B=2,act=swiglu,mod=0",
        "pass ffn_glu:D=256,H=512,L=200,B=2,act=swiglu,mod=0",
        # fp32 잔차 보존: 잔차가 갱신항보다 훨씬 큰 입력(inp=big)
        "pass ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,inp=big",
        "pass ffn_glu:D=256,H=512,L=600,act=situ,inp=big",
        "fail ffn_glu:D=256,H=512,L=600,act=swiglu,mod=0,inp=big,wrong=x16",
        "fail ffn_glu:D=256,H=512,L=600,act=situ,inp=big,wrong=x16",
    ],
    # K3-T3 텍스트 블록 꼴(SiTU, bias, 변조·gate 없음, fp32 잔차): 버킷 128·512·4096, 끝을 0으로 채운 토큰 포함.
    # 시뮬레이터는 폭을 줄였다(D 384, H 640).
    "text_sim": [
        "pass ffn_glu:D=384,H=640,L=128,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=66",
        "pass ffn_glu:D=384,H=640,L=512,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=212",
        "pass ffn_glu:D=384,H=640,L=4096,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=2047",
        "pass ffn_glu:D=384,H=640,L=512,act=situ,mod=0,bias=1,res=bf16,out=bf16,ga=6.0,ua=15.0,pad=212",
        "pass ffn_glu:D=384,H=640,L=128,B=2,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=66",
        "fail ffn_glu:D=384,H=640,L=128,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=66,wrong=swap",
        "fail ffn_glu:D=384,H=640,L=512,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=212,wrong=beta",
        "fail ffn_glu:D=384,H=640,L=4096,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=2047,wrong=bdroll",
    ],
    "text_chip": [
        "pass ffn_glu:D=3072,H=8192,L=128,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=66",
        "pass ffn_glu:D=3072,H=8192,L=512,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=212",
        "pass ffn_glu:D=3072,H=8192,L=4096,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=2047",
        "pass ffn_glu:D=3072,H=8192,L=128,act=situ,mod=0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=4096,act=situ,mod=0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=512,act=situ,mod=0,bias=1,res=bf16,out=bf16,ga=6.0,ua=15.0,pad=212",
        "fail ffn_glu:D=3072,H=8192,L=128,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=66,wrong=swap",
        "fail ffn_glu:D=3072,H=8192,L=512,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=212,wrong=beta",
        "fail ffn_glu:D=3072,H=8192,L=4096,act=situ,mod=0,bias=1,ga=6.0,ua=15.0,pad=2047,wrong=bdroll",
    ],
    # 칩: 플랜 K3-T2의 크기(B 1). MOSS(SiTU, 변조, fp32 잔차)와 텍스트 인코더(SwiGLU, (1+w), bf16·fp32 잔차)
    "chip": [
        "pass ffn_glu:D=3072,H=8192,L=4224,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=8192,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=12377,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=20480,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=4224,act=situ,bg=3.0,ga=6.0,ua=15.0",
        "pass ffn_glu:D=4096,H=12288,L=128,act=swiglu,mod=0,res=fp32",
        "pass ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32",
        "pass ffn_glu:D=4096,H=12288,L=4096,act=swiglu,mod=0,res=fp32",
        "pass ffn_glu:D=4096,H=12288,L=128,act=swiglu,mod=0,res=bf16,out=bf16",
        "pass ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=bf16,out=bf16",
        "pass ffn_glu:D=4096,H=12288,L=4096,act=swiglu,mod=0,res=bf16,out=bf16",
        "fail ffn_glu:D=3072,H=8192,L=4224,act=situ,ga=6.0,ua=15.0,wrong=swap",
        "fail ffn_glu:D=3072,H=8192,L=4224,act=situ,ga=6.0,ua=15.0,wrong=beta",
        "fail ffn_glu:D=3072,H=8192,L=4224,act=situ,ga=6.0,ua=15.0,wrong=gate",
        "fail ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32,wrong=swap",
        "fail ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32,wrong=gate",
        "record ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32,wrong=s1p16",
        "record ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=bf16,out=bf16,wrong=s1p16",
        "fail ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32,wrong=nobarrier",
        "pass ffn_glu:D=3072,H=8192,L=600,act=situ,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=4224,act=situ,norm=layer,ga=6.0,ua=15.0",
        # MOSS 텍스트 블록 꼴(리뷰 B1): 토큰 나누기(리뷰어의 문제), 은닉 나누기 fp32·bf16 잔차
        "pass ffn_glu:D=3072,H=8192,L=2000,act=situ,mod=0,bias=1,res=fp32,seed=25",
        "fail ffn_glu:D=3072,H=8192,L=2000,act=situ,mod=0,bias=1,res=fp32,seed=25,wrong=bdroll",
        "pass ffn_glu:D=3072,H=8192,L=512,act=situ,mod=0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=512,act=situ,mod=0,bias=1,res=bf16,out=bf16,ga=6.0,ua=15.0",
        # fp32 잔차 보존(리뷰 R1): 잔차가 갱신항보다 훨씬 큰 입력
        "pass ffn_glu:D=3072,H=8192,L=4224,act=situ,inp=big,seed=26",
        "fail ffn_glu:D=3072,H=8192,L=4224,act=situ,inp=big,seed=26,wrong=x16",
        "pass ffn_glu:D=4096,H=12288,L=4096,act=swiglu,mod=0,res=fp32,inp=big",
        "fail ffn_glu:D=4096,H=12288,L=4096,act=swiglu,mod=0,res=fp32,inp=big,wrong=x16",
        "pass ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32,inp=big",
        "fail ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32,inp=big,wrong=x16",
        # 빠졌던 경로(리뷰 R3): 일반 SiTU + bias, gate 없음 + b_d, shift 없음 + 배치 2, 은닉 나누기 + 배치 2
        "pass ffn_glu:D=3072,H=8192,L=4224,act=situ,bg=3.0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=4096,H=12288,L=600,act=swiglu,mod=0,bias=1",
        "pass ffn_glu:D=4096,H=12288,L=600,B=2,act=swiglu,mod=0",
        "pass ffn_glu:D=3072,H=8192,L=200,B=2,act=situ,ga=6.0,ua=15.0",
    ],
    # K3-T4 긴 길이(코어당 블록이 많아 버퍼 구간을 나누는 길이). 시뮬레이터는 구간을 억지로 잘게(seg_blocks).
    "long_sim": [
        "pass ffn_glu:D=256,H=512,L=2100,act=situ,ga=6.0,ua=15.0,tok_block=128,seg_blocks=2",
        "pass ffn_glu:D=384,H=640,L=750,B=2,act=swiglu,mod=0,bias=1,res=bf16,out=bf16,tok_block=128,seg_blocks=1",
        "pass ffn_glu:D=256,H=512,L=367,B=3,act=situ,norm=layer,res=bf16,out=fp32,ga=6.0,ua=15.0,tok_block=128,"
        "ln_chunk=64,seg_blocks=3",
        "fail ffn_glu:D=256,H=512,L=2100,act=situ,ga=6.0,ua=15.0,tok_block=128,seg_blocks=2,wrong=swap",
    ],
    "long_chip": [
        "pass ffn_glu:D=3072,H=8192,L=11264,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=16512,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=16512,act=situ,res=bf16,out=bf16,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=5632,B=2,act=situ,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=11264,act=situ,norm=layer,ga=6.0,ua=15.0",
        "pass ffn_glu:D=3072,H=8192,L=11264,act=situ,mod=0,bias=1,ga=6.0,ua=15.0",
        "pass ffn_glu:D=4096,H=12288,L=8192,act=swiglu,mod=0,res=fp32",
        "fail ffn_glu:D=3072,H=8192,L=16512,act=situ,ga=6.0,ua=15.0,wrong=swap",
        "fail ffn_glu:D=3072,H=8192,L=11264,act=situ,ga=6.0,ua=15.0,wrong=gate",
    ],
}

# 성능 측정 구성: 이름 -> 문제. SwiGLU 구성은 nkilib mlp SwiGLU 기준선과 같은 크기(D, H, 토큰)다.
PERF = {
    "swiglu_3072_8192_4096": "ffn_glu:D=3072,H=8192,L=4096,act=swiglu,mod=1,res=fp32",
    "situ_3072_8192_4096": "ffn_glu:D=3072,H=8192,L=4096,act=situ,ga=6.0,ua=15.0",
    "swiglu_3072_8192_4224": "ffn_glu:D=3072,H=8192,L=4224,act=swiglu,mod=1,res=fp32",
    "situ_3072_8192_4224": "ffn_glu:D=3072,H=8192,L=4224,act=situ,ga=6.0,ua=15.0",
    "situg_3072_8192_4224": "ffn_glu:D=3072,H=8192,L=4224,act=situ,bg=3.0,ga=6.0,ua=15.0",
    "swiglu_4096_12288_4096": "ffn_glu:D=4096,H=12288,L=4096,act=swiglu,mod=0,res=fp32",
    "swiglu_4096_12288_512": "ffn_glu:D=4096,H=12288,L=512,act=swiglu,mod=0,res=fp32",
    "swiglu_4096_12288_128": "ffn_glu:D=4096,H=12288,L=128,act=swiglu,mod=0,res=fp32",
    "swiglu16_4096_12288_4096": "ffn_glu:D=4096,H=12288,L=4096,act=swiglu,mod=0,res=bf16,out=bf16",
}


# 커널 소스에 한 번만 거는 변이(검증의 검증). 사본 <dst>/<이름>/src/nkidnn에 패치한 ffn_glu.py를 둔다.
# 묶음이 이 변이를 FAIL로 잡아야 한다(barrier_*는 컴파일 시점 장벽 검사기 cb가 잡아야 한다).
MUTS = {
    # gate 없음 + b_d 경로가 모든 출력 타일에 bias 타일 0을 쓴다(리뷰 B1의 재현 변이)
    "bd_nogate_idx": [("operand0=bd_sb[0:P, j:j + 1], op1=nl.add", "operand0=bd_sb[0:P, 0:1], op1=nl.add")],
    # fp32 잔차를 덧셈 직전에 bf16으로 한 번 반올림한다(토큰 나누기와 은닉 나누기 경로 둘 다, 리뷰 R1)
    "res32_round": [
        ("        def evac2(j, accs, tiles=tiles, t0=t0, tb=tb, segs=segs):\n            xr = xres.pop(j)\n",
         "        def evac2(j, accs, tiles=tiles, t0=t0, tb=tb, segs=segs):\n            xr = xres.pop(j)\n"
         "            if x32:   # MUT\n"
         "                _xr16 = nl.ndarray((P, tok_block), dtype=bf16, buffer=nl.sbuf)\n"
         "                nisa.tensor_copy(dst=_xr16[0:P, 0:tb], src=xr[0:P, 0:tb])\n"
         "                xr = _xr16\n"),
        ("                finish(o, lambda n, lo, hi, sm=sm: sm[0:P, lo:hi], xres.pop(o), o_sb, tiles, segs)",
         "                _xr = xres.pop(o)\n"
         "                if x32:   # MUT\n"
         "                    _xr16 = nl.ndarray((P, tok_block), dtype=bf16, buffer=nl.sbuf)\n"
         "                    nisa.tensor_copy(dst=_xr16[0:P, 0:tb], src=_xr[0:P, 0:tb])\n"
         "                    _xr = _xr16\n"
         "                finish(o, lambda n, lo, hi, sm=sm: sm[0:P, lo:hi], _xr, o_sb, tiles, segs)")],
    # 은닉 나누기의 장벽을 한 타일 늦게 / 일찍(리뷰 R2)
    "barrier_late": [("                if i == n_oth and xch_barrier:", "                if i == n_oth + 1 and xch_barrier:")],
    "barrier_early": [("                if i == n_oth and xch_barrier:", "                if i == n_oth - 1 and xch_barrier:")],
}


def make_mut(name, dst):
    """NKIDNN_SRC(없으면 저장소)의 nkidnn 사본을 만들고 ffn_glu.py에 MUTS[name]을 한 번씩 건다 -> 사본 src 경로."""
    import shutil
    base = os.path.expanduser(SRC) if SRC else os.path.dirname(os.path.dirname(HERE))
    out = os.path.join(os.path.expanduser(dst), name, "src")
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(os.path.join(base, "nkidnn"), os.path.join(out, "nkidnn"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    path = os.path.join(out, "nkidnn", "kernels", "ffn_glu.py")
    text = open(path, encoding="utf-8").read()
    for old, new in MUTS[name]:
        n = text.count(old)
        assert n == 1, f"{name}: pattern found {n} times: {old[:80]!r}"
        text = text.replace(old, new)
    open(path, "w", encoding="utf-8").write(text)
    return out


def cmd_mut(a):
    for nm in a.names or list(MUTS):
        print(f"{nm}: {make_mut(nm, a.dst)}")
    return 0


def cmd_cb(a):
    """컴파일 시점 코어 장벽 검사기(kernel.enable_core_barrier_checker)로 컴파일만 한다(NeuronCore를 쓰지 않는다).

    기대 ok: 검사기가 아무것도 보고하지 않는다. race: 컴파일이 실패하고 메시지에 NCC_IXLB034가 있다.
    """
    import dataclasses
    drv = setup()
    import numpy as np
    from nkidnn.bench.drivers._common import apply_wrong
    from nkidnn.bench.problem import parse
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir
    n_ok = 0
    for s in a.problems:
        p = parse(s)
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(p.lnc)
        x = drv.make_inputs(p, np.random.default_rng(p.seed))
        call = apply_wrong(drv, p, x, drv.kernel_call(p, x))
        args = list(call.args.values())
        kern, frontend = _resolve_framework_and_get_kernel_frontend(call.kernel, sys._getframe(0), *args, **call.kw)
        kern = kern.enable_core_barrier_checker()
        inputs = kern._bind_args(tuple(args), dict(call.kw))
        art = os.path.join(os.path.expanduser(a.art), a.tag, p.hash())
        os.makedirs(art, exist_ok=True)
        opts = dataclasses.replace(kern._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
        t0 = time.time()
        try:
            nir = compile_kernel_to_nir(kern, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
            _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs))
            got, msg = "ok", ""
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            got = "race" if "NCC_IXLB034" in msg else "error"
        good = got == a.expect
        n_ok += good
        print(f"{'OK ' if good else 'BAD'} cb[{a.tag}] expect={a.expect} got={got} {time.time() - t0:.0f}s {p.canon()}",
              flush=True)
        if msg:
            print("    " + msg[-600:].replace("\n", "\n    "), flush=True)
    print(f"SUMMARY {n_ok}/{len(a.problems)} as expected")
    return 0 if n_ok == len(a.problems) else 1


def cmd_ir1(a):
    """문제 하나의 커널 IR(추적 프런트엔드 MLIR, 위치 정보 없음)의 sha256을 한 줄로 낸다. 칩·컴파일러를 쓰지 않는다."""
    import hashlib
    import io
    drv = setup()
    import numpy as np
    from nkidnn.bench.drivers._common import apply_wrong
    from nkidnn.bench.problem import parse
    from nki.compiler.frontend import FrontendKind, source_to_mlir
    rec = {"problem": a.problem, "src": SRC}
    t0 = time.time()
    try:
        p = parse(a.problem)
        x = drv.make_inputs(p, np.random.default_rng(p.seed))
        call = apply_wrong(drv, p, x, drv.kernel_call(p, x))
        res = source_to_mlir(call.kernel, *call.args.values(), target="trn2", lnc=p.lnc,
                             frontend=FrontendKind.TRACER, **call.kw)
        buf = io.StringIO()
        res.module.operation.print(file=buf, enable_debug_info=False, use_local_scope=True)
        txt = buf.getvalue()
        rec.update(status="ok", sha=hashlib.sha256(txt.encode()).hexdigest(), chars=len(txt),
                   ops=txt.count(" = nisa."))
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            with open(os.path.join(a.save, p.hash() + ".mlir"), "w") as f:
                f.write(txt)
    except AssertionError as e:
        rec.update(status="assert", msg=str(e)[:400])
    except Exception as e:  # noqa: BLE001
        rec.update(status="error", exc=type(e).__name__, msg=str(e)[:400])
    rec["sec"] = round(time.time() - t0, 1)
    print("GLUIR " + json.dumps(rec, ensure_ascii=False), flush=True)
    return 0


def cmd_ir(a):
    """묶음(과 PERF 구성)의 문제마다 커널 IR 해시를 뽑아 JSONL로 남긴다. 문제마다 자식 프로세스 하나(LNC를 따로 둔다).

    소스 트리는 NKIDNN_SRC로 고른다. 두 트리에서 뽑은 파일을 irdiff로 비교한다(리팩터가 커널을 바꾸지 않았다는 증거).
    """
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    setup()
    from nkidnn.bench.problem import parse
    todo = []
    for name in a.suites:
        lines = list(PERF.values()) if name == "perf" else [s for _, s in parse_suite(name)]
        todo += [s for s in lines if s not in todo]
    todo += [s for s in a.problems if s not in todo]

    def child(s):
        env = dict(os.environ)
        env["NEURON_LOGICAL_NC_CONFIG"] = str(parse(s).lnc)
        env.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        env.setdefault("OMP_NUM_THREADS", "1")
        cmd = [sys.executable, os.path.abspath(__file__), "ir1", s] + (["--save", a.save] if a.save else [])
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired:
            return {"problem": s, "status": "timeout"}
        for ln in p.stdout.splitlines():
            if ln.startswith("GLUIR "):
                return json.loads(ln[6:])
        return {"problem": s, "status": "crash", "rc": p.returncode, "tail": (p.stderr or p.stdout)[-600:]}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        recs = list(ex.map(child, todo))
    with open(a.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tag = r.get("sha", "")[:12] if r["status"] == "ok" else str(r.get("msg", r.get("tail", "")))[:100]
            print(f"[{i + 1}/{len(recs)}] {r['status']:6s} {r.get('sec', '')}s {r['problem']}  {tag}")
    bad = [r for r in recs if r["status"] not in ("ok", "assert")]
    print(f"SUMMARY {len(recs)} problems in {time.time() - t0:.0f}s, {len(bad)} error/timeout/crash -> {a.out}")
    return 1 if bad else 0


def cmd_irdiff(a):
    """두 IR 파일(ir의 출력)을 문제별로 비교한다. 상태와 해시(assert면 메시지)가 같아야 같다."""
    def load(path):
        with open(path, encoding="utf-8") as f:
            return {r["problem"]: r for r in (json.loads(x) for x in f if x.strip())}

    def key(r):
        return ("ok", r["sha"]) if r["status"] == "ok" else (r["status"], r.get("msg"))

    A, B = load(a.a), load(a.b)
    same = diff = 0
    for s in A:
        if s in B:
            if key(A[s]) == key(B[s]):
                same += 1
            else:
                diff += 1
                print(f"DIFF  {s}\n      a: {key(A[s])}\n      b: {key(B[s])}")
    only = sorted(set(A) ^ set(B))
    for s in only:
        print(f"ONLY  {s}  ({'a' if s in A else 'b'})")
    print(f"SUMMARY same {same}, diff {diff}, only-one-side {len(only)}")
    return 0 if diff == 0 and not only else 1


def add_variant(name, base, extra):
    """PERF에 변형 구성을 더한다(탐색용). --variant 이름=기본이름:키=값;키=값"""
    PERF[name] = PERF[base] + "," + extra


def setup():
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import ffn_glu_driver
    from nkidnn.bench.drivers import REGISTRY
    REGISTRY["ffn_glu"] = ffn_glu_driver
    return ffn_glu_driver


def parse_suite(name_or_lines):
    out = []
    for ln in SUITES.get(name_or_lines, name_or_lines if isinstance(name_or_lines, list) else []):
        exp, prob = ln.split(None, 1)
        out.append((exp, prob))
    return out


def torch_check(drv, p, x, rec):
    """실제 torch BF16 분모와 모사 분모의 비율을 기록한다."""
    from nkidnn.bench.judge import rel
    t = drv.ref_torch_bf16(p, x)
    if t is None:
        return
    ref = drv.ref_fp64(p, x)
    emu = drv.ref_bf16_emul(p, x)
    e_emu = rel(emu["out"], ref["out"])
    e_t = rel(t["out"], ref["out"])
    rec["torch_denom"] = {"emul": e_emu, "torch": e_t, "ratio_emul_over_torch": e_emu / e_t if e_t else None,
                          "upd_emul": rel(emu["upd"], ref["upd"]), "upd_torch": rel(t["upd"], ref["upd"])}


def cmd_run(a):
    drv = setup()
    import numpy as np
    from nkidnn.bench import core, results
    from nkidnn.bench.problem import parse
    probs = parse_suite(a.suite) if a.suite else [(a.expect, s) for s in a.problems]
    if a.filter:
        probs = [(e, s) for e, s in probs if a.filter in s]
    if a.index is not None:
        probs = [probs[a.index]]       # 잠금 래퍼 호출 하나가 10분 안에 끝나게 문제 하나씩 부를 때
    n_ok = 0
    torch_done = set()
    for exp, s in probs:
        p = parse(s)
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(p.lnc)
        rec = core.run_problem(p, a.mode, a.out)
        oc = core.outcome(rec)
        rec["expect"] = exp
        key = (p.act, p.res)
        if a.mode == "chip" and p.get("wrong") is None and key not in torch_done and oc in ("pass", "fail"):
            torch_done.add(key)
            torch_check(drv, p, drv.make_inputs(p, np.random.default_rng(p.seed)), rec)
        good = (exp == "record") or (oc == exp)
        n_ok += good
        if a.out:
            results.append(rec, a.out)
        line = core.summary_line(rec)
        extra = ""
        if "torch_denom" in rec:
            extra = f"  torch-denom emul/torch {rec['torch_denom']['ratio_emul_over_torch']:.4f}"
        j = rec.get("judge") or {}
        err = (j.get("outputs") or {}).get("out", {})
        extra += f"  err {err.get('err')} emu {err.get('emu_err')}" if err else ""
        print(f"{'OK ' if good else 'BAD'} expect={exp:6s} {line}{extra}", flush=True)
    print(f"SUMMARY {n_ok}/{len(probs)} as expected")
    return 0 if n_ok == len(probs) else 1


def cmd_neff(a):
    """성능 구성마다 칩에서 한 번 돌려(정확성 판정 포함) NEFF와 meta.json을 남긴다."""
    drv = setup()
    import numpy as np
    from nkidnn.bench import core, judge as J
    from nkidnn.bench.problem import parse
    for v in a.variant or []:
        nm, rest = v.split("=", 1)
        base, extra = rest.split(":", 1)
        add_variant(nm, base, extra.replace(";", ","))
    names = a.names or list(PERF)
    ok = 0
    for name in names:
        p = parse(PERF[name])
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(p.lnc)
        d = os.path.join(os.path.expanduser(a.dir), name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(".neff"):
                os.remove(os.path.join(d, f))
        x = drv.make_inputs(p, np.random.default_rng(p.seed))
        t0 = time.time()
        try:
            outs = drv.run(p, x, "chip", d)
            jd = J.judge(drv.items(p, x, outs, drv.ref_fp64(p, x), drv.ref_bf16_emul(p, x)))
            meta = {"kind": "ffn_glu", "problem": p.canon(), "gflop": round(drv.gflop(p), 3),
                    "verdict": jd["verdict"], "ratio": jd["max_ratio"], "tile_factor": jd["max_tile_factor"],
                    "first_call_s": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            meta = {"kind": "ffn_glu", "problem": p.canon(), "gflop": round(drv.gflop(p), 3), "verdict": None,
                    "error": f"{type(e).__name__}: {str(e)[:1500]}"}
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        ok += meta.get("verdict") == "PASS"
        print(f"{name}: {json.dumps(meta)}", flush=True)
    print(f"SUMMARY {ok}/{len(names)} PASS")
    return 0 if ok == len(names) else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("problems", nargs="*")
    r.add_argument("--suite", choices=sorted(SUITES))
    r.add_argument("--mode", default="sim", choices=("sim", "chip"))
    r.add_argument("--out", default=None)
    r.add_argument("--filter", default=None)
    r.add_argument("--index", type=int, default=None, help="묶음의 i번째 문제만")
    r.add_argument("--expect", default="pass", choices=("pass", "fail", "record"),
                   help="직접 준 문제의 기대(변이 사본으로 돌릴 때 fail)")
    m = sub.add_parser("mut")
    m.add_argument("--dst", required=True)
    m.add_argument("names", nargs="*")
    c = sub.add_parser("cb")
    c.add_argument("problems", nargs="+")
    c.add_argument("--expect", required=True, choices=("ok", "race"))
    c.add_argument("--tag", required=True)
    c.add_argument("--art", default="~/nkidnn/out/k3-glu/glu/cb")
    n = sub.add_parser("neff")
    n.add_argument("--dir", required=True)
    n.add_argument("names", nargs="*")
    n.add_argument("--variant", action="append", help="이름=기본이름:키=값;키=값 (탐색용 변형)")
    i1 = sub.add_parser("ir1")
    i1.add_argument("problem")
    i1.add_argument("--save", default=None)
    i = sub.add_parser("ir")
    i.add_argument("problems", nargs="*")
    i.add_argument("--suite", dest="suites", action="append", default=[],
                   help="묶음 이름(여러 번), perf는 PERF 구성")
    i.add_argument("--out", required=True)
    i.add_argument("-j", "--jobs", type=int, default=4)
    i.add_argument("--timeout", type=int, default=1800)
    i.add_argument("--save", default=None, help="IR 글을 문제마다 <해시>.mlir로 남길 폴더")
    d = sub.add_parser("irdiff")
    d.add_argument("a")
    d.add_argument("b")
    a = ap.parse_args()
    return {"run": cmd_run, "neff": cmd_neff, "mut": cmd_mut, "cb": cmd_cb, "ir1": cmd_ir1, "ir": cmd_ir,
            "irdiff": cmd_irdiff}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
