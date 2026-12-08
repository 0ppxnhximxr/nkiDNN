"""LNC 코어별 토큰 분할. 토큰 축을 코어끼리 나누는 커널이 모두 이 함수로 경계를 정한다.

LNC 2에서는 두 물리 코어가 같은 프로그램을 나눠 실행한다. 토큰 축으로 일을 나누는 커널(attn_front_fm, attn_back_fm,
cross_half_fm, ffn_half_fm, ffn_half_fp8_fm)은 코어마다 이 함수가 돌려주는 연속 구간을 맡는다. 블록 생성기는 이웃한
절반 커널이 같은 경계를 쓴다는 전제로 코어 장벽 위치를 정하므로, 경계를 바꾸려면 이 파일만 고친다.

nki를 import하지 않는 순수 파이썬이다. 커널 안(추적 중)에서는 n_cores = nl.num_programs(), core = nl.program_id(0)을
넘기고, 호스트(블록 생성기의 계획, 미리 보기)에서는 n_cores = LNC를 넘겨 같은 경계를 얻는다.

    t_lo, n_tok = core_token_range(T, nl.num_programs(), nl.program_id(0))
"""

TOKEN_ALIGN = 64   # 코어 경계의 정렬 단위(토큰). moving 타일이 너무 잘게 쪼개지지 않게 한다.


def _cdiv(a, b):
    return (a + b - 1) // b


def core_token_ranges(n_tokens, n_cores, align=TOKEN_ALIGN):
    """토큰 [0, n_tokens)를 n_cores개 코어에 나눈 구간 목록 [(시작, 길이)] (코어 순서).

    계약:
    - 코어당 몫 per = ceil(ceil(n_tokens / n_cores) / align) * align. 코어 c의 구간은
      [min(n_tokens, c * per), min(n_tokens, c * per + per)).
    - 정렬 단위: 모든 시작은 align의 배수이거나 n_tokens다. 마지막으로 토큰을 받는 코어 앞의 코어는 정확히 per개(align의
      배수)를 받는다.
    - 나머지: 앞 코어부터 per개씩 채우고 마지막으로 토큰을 받는 코어가 나머지(1 이상 per 이하)를 받는다. 그 뒤의 코어는
      길이 0이다(시작은 n_tokens). 예: n_tokens 1100, 코어 2 -> per 576, [(0, 576), (576, 524)].
      n_tokens 4096 -> [(0, 2048), (2048, 2048)]. n_tokens 65 -> per 64, [(0, 64), (64, 1)].
    - 토큰이 적을 때: n_tokens <= align이면 코어 0이 전부 받고 나머지 코어는 길이 0이다(n_tokens 0이면 모두 길이 0).
      이 함수는 토큰 블록(tok_block)을 모른다. n_tokens가 토큰 블록 하나 이하여도 align보다 길면 코어마다 나눈다
      (n_tokens 512, 코어 2 -> 256씩). 토큰이 적을 때 토큰이 아닌 축(은닉 타일 등)을 나누려는 커널은 이 함수를 부르기
      전에 스스로 정한다. 길이 0인 코어는 블록이 없다(호출자가 빈 구간을 처리한다).
    - 불변식: 인자만의 순수 함수다. 같은 (n_tokens, n_cores, align)이면 어느 커널에서 부르든, 커널 안이든 호스트든 같은
      경계가 나온다. 구간들은 겹치지 않고 코어 순서로 이어져 [0, n_tokens)를 정확히 덮는다.
    """
    n_tokens, n_cores, align = int(n_tokens), int(n_cores), int(align)
    assert n_tokens >= 0 and n_cores >= 1 and align >= 1, (n_tokens, n_cores, align)
    per = _cdiv(_cdiv(n_tokens, n_cores), align) * align
    out = []
    for c in range(n_cores):
        lo = min(n_tokens, c * per)
        hi = min(n_tokens, lo + per)
        out.append((lo, hi - lo))
    return out


def core_token_range(n_tokens, n_cores, core, align=TOKEN_ALIGN):
    """core_token_ranges의 코어 core 몫 (시작, 길이). 커널 안에서 core = nl.program_id(0)으로 부른다."""
    core = int(core)
    assert 0 <= core < int(n_cores), (core, n_cores)
    return core_token_ranges(n_tokens, n_cores, align)[core]
