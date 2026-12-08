"""LNC 코어별 토큰 분할. 토큰 축을 코어끼리 나누는 커널이 모두 이 함수로 경계를 정한다.

LNC 2에서는 두 물리 코어가 같은 프로그램을 나눠 실행한다. 토큰 축으로 일을 나누는 커널(attn_front_fm, attn_back_fm,
cross_half_fm, ffn_half_fm, ffn_half_fp8_fm)은 코어마다 이 함수가 돌려주는 연속 구간을 맡는다. 블록 생성기는 이웃한
절반 커널이 같은 경계를 쓴다는 전제로 코어 장벽 위치를 정하므로, 경계를 바꾸려면 이 파일만 고친다.

nki를 import하지 않는 순수 파이썬이다. 커널 안(추적 중)에서는 n_cores = nl.num_programs(), core = nl.program_id(0)을
넘기고, 호스트(블록 생성기의 계획, 미리 보기)에서는 n_cores = LNC를 넘겨 같은 경계를 얻는다.

    t_lo, n_tok = core_token_range(T, nl.num_programs(), nl.program_id(0))

head 묶음(호스트 도우미, K1-T8): 긴 시퀀스에서 attention2_fm을 head 묶음마다 따로 부를 때(컴파일 메모리가 head 수에
비례한다) head_group_views가 앞단 출력을 묶음 뷰로 나누고 join_head_groups가 묶음 출력을 뒷단 입력으로 잇는다. 커널은
그대로다(q·k의 행 뷰는 복사가 없고 커널이 뷰를 그대로 받는다).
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


# ---------------------------------------------------------------------------
# head 묶음(호스트): 긴 시퀀스에서 어텐션을 head 묶음마다 따로 부를 때 앞단 출력을 나누고 어텐션 출력을 잇는다.
# ---------------------------------------------------------------------------

def head_group_bounds(n_heads, groups, lnc=2):
    """head [0, n_heads)를 groups개 묶음으로 나눈 [(첫 head, head 수)]. n_heads % groups == 0, LNC 2면 묶음당 head 짝수
    (attention2_fm이 head를 두 물리 코어에 나눈다)."""
    n_heads, groups = int(n_heads), int(groups)
    assert groups >= 1 and n_heads % groups == 0, f"groups {groups} must divide n_heads {n_heads}"
    hg = n_heads // groups
    if int(lnc) == 2:
        assert hg % 2 == 0, f"heads per group must be even under LNC 2 (got {hg})"
    return [(g * hg, hg) for g in range(groups)]


def _is_torch(t):
    return type(t).__module__.startswith("torch")


def head_group_views(q_T, k_T, v, n_heads, groups, batch=1, lnc=2):
    """attn_front_fm의 셀프 출력(layout="sample", v_layout="token")을 head 묶음으로 나눈다 -> [(q_g, k_g, v_g)] (묶음 순서).

    배치(attn_front_fm, attention2_fm의 계약. F = n_heads * dh, 묶음 g는 head [g*Hg, (g+1)*Hg), Fg = F / groups):
      q_T, k_T: 특징 우선 [B*F, L]. 행 b*F + h*dh + d. 묶음은 샘플마다 행 구간 [b*F + g*Fg, b*F + (g+1)*Fg)이다.
                B == 1이면 q_T[g*Fg:(g+1)*Fg] 행 뷰(복사 없음, 연속, 저장 위치만 다르다)다. B > 1이면 샘플마다 떨어진 행이라
                [B*Fg, L]로 모으면서 복사한다(B == 1로 부르는 것이 기본이다. MOSS의 조건·비조건 통과는 따로 부른다).
      v:        토큰 우선 [L, B*F]. 열 b*F + h*dh + d. 묶음은 열 구간이다. B == 1이면 v[:, g*Fg:(g+1)*Fg] 열 뷰(연속이
                아니다)다. B > 1이면 복사해 [L, B*Fg]로 모은다. 연속이 아닌 열 뷰를 커널에 그대로 넘겨도 결과는 같다(칩 확인,
                k1_slice_probe.py). 런타임이 넘기기 전에 복사하는지는 k1_head_groups_check.py의 시간 비교로 본다.
      RoPE:     split-half(특징 i와 i + dh/2가 짝)라 짝이 head 안에 있다. attn_front_fm의 짝 배치 타일(attn_qk_row_order)은
                커널 안의 배치이고 출력은 원래 head 행 순서로 쓰이므로, head 경계에서 자르면 짝이 끊기지 않는다.
      q·k 정규화(head별 RMSNorm)와 key 마스크(채운 토큰의 k·v는 0)는 앞단에서 이미 끝났다. 묶음마다 attention2_fm을
      heads = B*Hg로, key_mask·mask_tail은 그대로(샘플마다 [B, L]) 부른다.
    numpy 배열과 torch 텐서를 모두 받는다(같은 종류로 돌려준다).
    """
    B = int(batch)
    bounds = head_group_bounds(n_heads, groups, lnc)
    BF, L = q_T.shape
    assert tuple(k_T.shape) == (BF, L) and BF % B == 0, "q_T, k_T must be [B*F, L]"
    F = BF // B
    assert F % int(n_heads) == 0, "F must be n_heads * head_dim"
    assert tuple(v.shape) == (L, B * F), "v must be token-major [L, B*F]"
    Fg = F // int(groups)
    out = []
    for g, _ in enumerate(bounds):
        f0, f1 = g * Fg, (g + 1) * Fg
        if B == 1:
            out.append((q_T[f0:f1], k_T[f0:f1], v[:, f0:f1]))
            continue
        if _is_torch(q_T):
            qg = q_T.view(B, F, L)[:, f0:f1].reshape(B * Fg, L)
            kg = k_T.view(B, F, L)[:, f0:f1].reshape(B * Fg, L)
            vg = v.view(L, B, F)[:, :, f0:f1].reshape(L, B * Fg)
        else:
            qg = q_T.reshape(B, F, L)[:, f0:f1].reshape(B * Fg, L)
            kg = k_T.reshape(B, F, L)[:, f0:f1].reshape(B * Fg, L)
            vg = v.reshape(L, B, F)[:, :, f0:f1].reshape(L, B * Fg)
        out.append((qg, kg, vg))
    return out


def join_head_groups(outs, batch=1):
    """묶음마다 부른 attention2_fm 출력 [o_g [B*Fg, L]](묶음 순서) -> attn_back_fm이 받는 o_T [B*F, L].

    B == 1이면 행 방향 이어 붙이기(torch.cat / np.concatenate) 한 번이다(복사). B > 1이면 샘플마다 묶음을 이어 붙인다.
    """
    B = int(batch)
    G = len(outs)
    BFg, L = outs[0].shape
    assert all(tuple(o.shape) == (BFg, L) for o in outs) and BFg % B == 0, "head-group outputs must share [B*Fg, L]"
    Fg = BFg // B
    if _is_torch(outs[0]):
        import torch
        if B == 1:
            return torch.cat(list(outs), 0)
        return torch.cat([o.view(B, Fg, L) for o in outs], 1).reshape(B * G * Fg, L)
    import numpy as np
    if B == 1:
        return np.concatenate(list(outs), 0)
    return np.concatenate([o.reshape(B, Fg, L) for o in outs], 1).reshape(B * G * Fg, L)
