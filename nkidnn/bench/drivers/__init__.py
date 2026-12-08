"""연산별 드라이버. 인터페이스는 _common.py의 설명을 본다. nki는 커널을 부를 때만 import한다."""

from nkidnn.bench.drivers import attn, back, cross, ffn, ffn_glu, front, gemm

REGISTRY = {"gemm": gemm, "ffn": ffn, "front": front, "back": back, "attn": attn, "cross": cross, "ffn_glu": ffn_glu}
