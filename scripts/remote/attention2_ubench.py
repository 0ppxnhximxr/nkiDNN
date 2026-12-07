"""attention2 설계 전에 엔진별 명령 비용을 칩에서 잰다. 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=2 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/attention2_ubench.py --group te --out <dir>

group 하나가 커널 하나다. 같은 엔진의 case들을 차례로 이어 붙이고(엔진은 순서대로 실행한다), 프로파일에서
명령 수로 case를 나눠 명령 간격(처리량)과 지속 시간을 읽는다(attention2_uprof.py). 값은 쓰레기여도 된다.
case 목록(이름, 엔진, opcode 필터, 명령 수)은 --list로 JSON을 출력해 분석 스크립트가 읽는다.
"""

import argparse
import json
import os
import sys

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
BF16 = ml_dtypes.bfloat16

TE_NS = (1, 8, 32, 64, 128, 129, 136, 256, 512)


def te_cases():
    out = [(f"te_n{n}", 32) for n in TE_NS]
    out += [("te_n512_same", 32), ("te_n129_same", 32), ("te_fp32_n512", 16),
            ("te_n512_mstride2", 32), ("te_n512_mstride32", 32), ("te_n129_acc", 32),
            ("te_short_mix", 16 * 5), ("te_long_mix", 32)]
    return out


ACT_KS = (1, 2, 3, 4, 6)


def act_cases():
    out = [(f"act_exp_k{k}", 12) for k in ACT_KS]
    out += [("act_exp_k3_dst32", 12), ("act_exp_k2_dst2", 12), ("act_exp_k3_biasap", 12), ("act_exp_k3_acc", 12),
            ("act_exp_sbuf_bf16_1024", 12)]
    return out


DVE_NTS = (2, 8, 32)


def dve_cases():
    out = [(f"dve_reduce_nt{nt}", 8) for nt in DVE_NTS]
    out += [(f"dve_reduce_strided_nt{nt}", 8) for nt in (2, 8)]
    out += [("dve_tt_f32acc_bf16", 16), ("dve_tt_bf16", 16), ("dve_tt_bf16_f32out", 16), ("dve_tt_f32", 16),
            ("dve_ts_bf16", 16), ("dve_copy_psum_bf16", 16), ("dve_tt_psum_sbuf_bf16", 16),
            ("dve_recip_psum", 16), ("dve_copy_bf16_tf32", 16), ("dve_ts_psum_bf16", 16)]
    return out


TE2_NS = (1, 32, 64, 96, 120, 127, 128, 129, 130, 136, 144, 192, 256, 384, 512)


def te2_cases():
    # 모든 행렬곱을 bank 4개에 돌아가며 누산해 살아 있게 한다(덮어쓰기만 하면 컴파일러가 앞 명령을 지운다).
    out = [(f"te2_n{n}", 32) for n in TE2_NS]
    out += [("te2_n512_same", 32), ("te2_n129_same", 32), ("te2_fp32_n512", 16), ("te2_n512_mstride2", 32),
            ("te2_n512_mstride32", 32), ("te2_n129_pitch144", 32), ("te2_short_mix", 16 * 5),
            ("te2_long_mix", 16 * 2)]
    return out


GROUPS = {"te": te_cases, "act": act_cases, "dve": dve_cases, "te2": te2_cases}


@nki.jit
def ubench(x, group):
    # x: [128, 4096] bf16. 출력은 결과가 지워지지 않게 하려는 것뿐이다.
    out = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    x_sb = nl.ndarray((P, 4096), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    fin = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=fin, value=0.0)

    if group == "te":
        ps = nl.ndarray((P, 8, 512), dtype=nl.float32, buffer=nl.psum)
        big = nl.ndarray((P, 16384), dtype=nl.bfloat16, buffer=nl.sbuf)
        for i in range(4):
            nisa.tensor_copy(dst=big[0:P, i * 4096:(i + 1) * 4096], src=x_sb, engine=nisa.engine.vector)
        f32 = nl.ndarray((P, 2048), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=f32, src=x_sb[0:P, 0:2048], engine=nisa.engine.vector)
        ones = nl.ndarray((P, 160), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)

        def st(r):
            return x_sb[0:P, (r % 8) * P:(r % 8 + 1) * P]

        def mv(r, n):
            return x_sb[0:P, 1024 + (r % 4) * 512:1024 + (r % 4) * 512 + n]

        for n in TE_NS:
            for r in range(32):
                nisa.nc_matmul(dst=ps[0:P, r % 8, 0:n], stationary=st(r), moving=mv(r, n), accumulate=False)
        for r in range(32):
            nisa.nc_matmul(dst=ps[0:P, r % 8, 0:512], stationary=st(0), moving=mv(r, 512), accumulate=False)
        for r in range(32):
            nisa.nc_matmul(dst=ps[0:P, r % 8, 0:129], stationary=st(0), moving=mv(r, 129), accumulate=False)
        for r in range(16):
            nisa.nc_matmul(dst=ps[0:P, r % 8, 0:512], stationary=f32[0:P, (r % 4) * P:(r % 4 + 1) * P],
                           moving=f32[0:P, 512 + (r % 2) * 512:512 + (r % 2) * 512 + 512], accumulate=False)
        for s in (2, 32):
            for r in range(32):
                nisa.nc_matmul(dst=ps[0:P, r % 8, 0:512], stationary=st(r),
                               moving=big.ap(pattern=[[16384, P], [s, 512]], offset=(r % 4) * 8), accumulate=False)
        # MM2 같은 누산: 같은 bank 하나에 129열을 32번 쌓는다(stationary는 매번 바뀐다).
        for r in range(32):
            nisa.nc_matmul(dst=ps[0:P, 0, 0:129], stationary=st(r), moving=mv(0, 129), accumulate=(r > 0))
        # 짧은 꼴(현 커널): MM1(512) 1번 + MM2(129, bank 4개에 누산) 4번을 16번
        for r in range(16):
            nisa.nc_matmul(dst=ps[0:P, 4 + (r % 4), 0:512], stationary=st(r), moving=mv(r, 512), accumulate=False)
            for i in range(4):
                nisa.nc_matmul(dst=ps[0:P, i, 0:129], stationary=st(r + i + 1), moving=mv(0, 129), accumulate=(r > 0))
        # 긴 꼴: MM1(512) + MM2(512, 한 bank에 누산) 번갈아 16쌍
        for r in range(16):
            nisa.nc_matmul(dst=ps[0:P, 1 + (r % 6), 0:512], stationary=st(r), moving=mv(r, 512), accumulate=False)
            nisa.nc_matmul(dst=ps[0:P, 0, 0:512], stationary=st(r + 3), moving=mv(r + 1, 512), accumulate=(r > 0))
        nisa.tensor_copy(dst=fin, src=ps[0:P, 0, 0:512], engine=nisa.engine.vector)

    elif group == "te2":
        ps = nl.ndarray((P, 8, 512), dtype=nl.float32, buffer=nl.psum)
        big = nl.ndarray((P, 16384), dtype=nl.bfloat16, buffer=nl.sbuf)
        for i in range(4):
            nisa.tensor_copy(dst=big[0:P, i * 4096:(i + 1) * 4096], src=x_sb, engine=nisa.engine.vector)
        f32 = nl.ndarray((P, 2048), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=f32, src=x_sb[0:P, 0:2048], engine=nisa.engine.vector)
        vpad = nl.ndarray((P, 8, 144), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vpad[0:P, 0:8, 0:144], src=x_sb[0:P, 0:1152], engine=nisa.engine.vector)
        sink = nl.ndarray((P, 4, 512), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=sink, value=0.0)

        def st(r):
            return x_sb[0:P, (r % 8) * P:(r % 8 + 1) * P]

        def mv(r, n):
            return x_sb[0:P, 1024 + (r % 4) * 512:1024 + (r % 4) * 512 + n]

        def drain(n, banks=range(4)):
            # 누산해 둬야 앞의 비우기(와 그 앞의 행렬곱)가 지워지지 않는다
            for b in banks:
                nisa.tensor_tensor(dst=sink[0:P, b % 4, 0:n], data1=sink[0:P, b % 4, 0:n], data2=ps[0:P, b, 0:n],
                                   op=nl.add, engine=nisa.engine.vector)

        for n in TE2_NS:
            for r in range(32):
                nisa.nc_matmul(dst=ps[0:P, r % 4, 0:n], stationary=st(r), moving=mv(r, n), accumulate=(r >= 4))
            drain(n)
        for n in (512, 129):
            for r in range(32):
                nisa.nc_matmul(dst=ps[0:P, r % 4, 0:n], stationary=st(0), moving=mv(r, n), accumulate=(r >= 4))
            drain(n)
        for r in range(16):
            nisa.nc_matmul(dst=ps[0:P, r % 4, 0:512], stationary=f32[0:P, (r % 4) * P:(r % 4 + 1) * P],
                           moving=f32[0:P, 512 + (r % 2) * 512:512 + (r % 2) * 512 + 512], accumulate=(r >= 4))
        drain(512)
        for s in (2, 32):
            for r in range(32):
                nisa.nc_matmul(dst=ps[0:P, r % 4, 0:512], stationary=st(r),
                               moving=big.ap(pattern=[[16384, P], [s, 512]], offset=(r % 4) * 8), accumulate=(r >= 4))
            drain(512)
        for r in range(32):
            nisa.nc_matmul(dst=ps[0:P, r % 4, 0:129], stationary=st(r), moving=vpad[0:P, r % 8, 0:129],
                           accumulate=(r >= 4))
        drain(129)
        # 짧은 꼴(현 커널): MM1(512, bank 4-7) 1번 + MM2(129, bank 0-3) 4번을 16번
        for r in range(16):
            nisa.nc_matmul(dst=ps[0:P, 4 + (r % 4), 0:512], stationary=st(r), moving=mv(r, 512), accumulate=(r >= 4))
            for i in range(4):
                nisa.nc_matmul(dst=ps[0:P, i, 0:129], stationary=st(r + i + 1), moving=vpad[0:P, r % 8, 0:129],
                               accumulate=(r > 0))
        drain(129)
        drain(512, banks=range(4, 8))
        # 긴 꼴: MM1(512) + MM2(512, 한 bank에 누산) 번갈아 16쌍
        for r in range(16):
            nisa.nc_matmul(dst=ps[0:P, 1 + (r % 4), 0:512], stationary=st(r), moving=mv(r, 512), accumulate=(r >= 4))
            nisa.nc_matmul(dst=ps[0:P, 0, 0:512], stationary=st(r + 3), moving=mv(r + 1, 512), accumulate=(r > 0))
        drain(512, banks=range(0, 5))
        nisa.tensor_copy(dst=fin, src=sink[0:P, 0, 0:512], engine=nisa.engine.vector)
        for b in range(1, 4):
            nisa.tensor_tensor(dst=fin, data1=fin, data2=sink[0:P, b, 0:512], op=nl.add, engine=nisa.engine.vector)

    elif group == "act":
        ps = nl.ndarray((P, 8, 512), dtype=nl.float32, buffer=nl.psum)
        for b in range(8):
            nisa.nc_matmul(dst=ps[0:P, b, 0:512], stationary=x_sb[0:P, b * P:(b + 1) * P],
                           moving=x_sb[0:P, 1024:1536], accumulate=False)
        res = nl.ndarray((P, 2, 6, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
        res32 = nl.ndarray((P, 512, 32), dtype=nl.bfloat16, buffer=nl.sbuf)
        bias = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=bias, value=-3.0)
        acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        for k in ACT_KS:
            for r in range(12):
                b0 = (r % 2) * 2 if k <= 2 else 0
                nisa.activation(dst=res[0:P, r % 2, 0:k, 0:512], op=nl.exp, data=ps[0:P, b0:b0 + k, 0:512],
                                bias=-3.0, scale=0.0625)
        for r in range(12):
            # dst [P, 3, 512]를 stride 32(64 B)로: res32[p, q, t]
            nisa.activation(dst=res32.ap(pattern=[[512 * 32, P], [1, 3], [32, 512]], offset=(r % 8) * 3),
                            op=nl.exp, data=ps[0:P, 0:3, 0:512], bias=-3.0, scale=0.0625)
        for r in range(12):
            nisa.activation(dst=res32.ap(pattern=[[512 * 32, P], [1, 2], [2, 512]], offset=(r % 2) * 2048),
                            op=nl.exp, data=ps[0:P, 2:4, 0:512], bias=-3.0, scale=0.0625)
        for r in range(12):
            nisa.activation(dst=res[0:P, r % 2, 0:3, 0:512], op=nl.exp, data=ps[0:P, 3:6, 0:512], bias=bias,
                            scale=0.0625)
        for r in range(12):
            nisa.activation(dst=res[0:P, r % 2, 0:3, 0:512], op=nl.exp, data=ps[0:P, 0:3, 0:512], bias=-3.0,
                            scale=0.0625, reduce_op=nl.add, reduce_res=acc,
                            reduce_cmd=nisa.reduce_cmd.reset_reduce)
        for r in range(12):
            nisa.activation(dst=res[0:P, r % 2, 0:2, 0:512], op=nl.exp, data=res[0:P, 1 - r % 2, 0:2, 0:512],
                            bias=-3.0, scale=0.0625)
        nisa.tensor_copy(dst=fin, src=ps[0:P, 0, 0:512], engine=nisa.engine.vector)
        nisa.tensor_copy(dst=fin[0:P, 0:1], src=acc, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=fin[0:P, 1:2], src=res[0:P, 0, 0, 0:1], engine=nisa.engine.vector)
        nisa.tensor_copy(dst=fin[0:P, 2:3], src=res32[0:P, 0, 0:1], engine=nisa.engine.vector)

    elif group == "dve":
        ps = nl.ndarray((P, 8, 512), dtype=nl.float32, buffer=nl.psum)
        for b in range(8):
            nisa.nc_matmul(dst=ps[0:P, b, 0:512], stationary=x_sb[0:P, b * P:(b + 1) * P],
                           moving=x_sb[0:P, 1024:1536], accumulate=False)
        pt = nl.ndarray((P, 512, 32), dtype=nl.bfloat16, buffer=nl.sbuf)       # 32 KiB, 타일 축이 안쪽
        for i in range(4):
            nisa.tensor_copy(dst=pt.ap(pattern=[[512 * 32, P], [1, 4096]], offset=i * 4096), src=x_sb,
                             engine=nisa.engine.vector)
        ptm = pt.ap(pattern=[[512 * 32, P], [1, 16384]], offset=0)
        acc = nl.ndarray((P, 4, 512), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        b16 = nl.ndarray((P, 4, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
        t32 = nl.ndarray((P, 4, 512), dtype=nl.tfloat32, buffer=nl.sbuf)
        for nt in DVE_NTS:
            for r in range(8):
                nisa.tensor_reduce(dst=acc[0:P, r % 4, 0:512], op=nl.add,
                                   data=pt.ap(pattern=[[512 * 32, P], [nt, 512], [1, nt]], offset=0), axis=2)
        for nt in (2, 8):
            for r in range(8):
                # 같은 원소 수, 안쪽 축 간격 512(타일 축이 바깥에 있는 배치)
                nisa.tensor_reduce(dst=acc[0:P, r % 4, 0:512], op=nl.add,
                                   data=pt.ap(pattern=[[512 * 32, P], [1, 512], [512, nt]], offset=0), axis=2)
        for r in range(16):
            nisa.tensor_tensor(dst=acc[0:P, r % 4, 0:512], data1=acc[0:P, r % 4, 0:512],
                               data2=x_sb[0:P, (r % 8) * 512:(r % 8 + 1) * 512], op=nl.add,
                               engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_tensor(dst=b16[0:P, r % 4, 0:512], data1=x_sb[0:P, (r % 8) * 512:(r % 8 + 1) * 512],
                               data2=x_sb[0:P, ((r + 1) % 8) * 512:((r + 1) % 8 + 1) * 512], op=nl.add,
                               engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_tensor(dst=acc[0:P, r % 4, 0:512], data1=x_sb[0:P, (r % 8) * 512:(r % 8 + 1) * 512],
                               data2=x_sb[0:P, ((r + 1) % 8) * 512:((r + 1) % 8 + 1) * 512], op=nl.add,
                               engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_tensor(dst=acc[0:P, r % 4, 0:512], data1=acc[0:P, r % 4, 0:512],
                               data2=acc[0:P, (r + 1) % 4, 0:512], op=nl.add, engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_scalar(dst=b16[0:P, r % 4, 0:512], data=x_sb[0:P, (r % 8) * 512:(r % 8 + 1) * 512],
                               op0=nl.multiply, operand0=0.5, engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_copy(dst=b16[0:P, r % 4, 0:512], src=ps[0:P, r % 8, 0:512], engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_tensor(dst=b16[0:P, r % 4, 0:512], data1=ps[0:P, r % 8, 0:512],
                               data2=acc[0:P, r % 4, 0:512], op=nl.multiply, engine=nisa.engine.vector)
        for r in range(16):
            nisa.reciprocal(dst=acc[0:P, r % 4, 0:512], data=ps[0:P, r % 8, 0:512])
        for r in range(16):
            nisa.tensor_copy(dst=t32[0:P, r % 4, 0:512], src=acc[0:P, r % 4, 0:512], engine=nisa.engine.vector)
        for r in range(16):
            nisa.tensor_scalar(dst=b16[0:P, r % 4, 0:512], data=ps[0:P, r % 8, 0:512],
                               op0=nl.multiply, operand0=0.5, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=fin, src=acc[0:P, 0, 0:512], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=fin, data1=fin, data2=b16[0:P, 0, 0:512], op=nl.add, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=fin[0:P, 0:16], src=t32[0:P, 0, 0:16], engine=nisa.engine.vector)
        _ = ptm
    nisa.dma_copy(dst=out, src=fin)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, choices=sorted(GROUPS))
    p.add_argument("--out", default=None)
    p.add_argument("--list", action="store_true", help="case 목록(이름, 명령 수)을 JSON으로 출력하고 끝낸다")
    args = p.parse_args()
    if args.list:
        print(json.dumps(GROUPS[args.group]()))
        return 0
    os.makedirs(args.out, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = args.out
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((P, 4096)) * 0.1).astype(np.float32).astype(BF16)
    y = nki.execute(ubench, x, group=args.group)
    print("ok", args.group, np.asarray(y).shape)
    with open(os.path.join(args.out, "cases.json"), "w") as f:
        json.dump(GROUPS[args.group](), f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
