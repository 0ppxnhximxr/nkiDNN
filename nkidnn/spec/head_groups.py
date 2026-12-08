"""head 묶음(호스트 도우미, K1-T8): 긴 시퀀스에서 attention2_fm을 head 묶음마다 따로 부를 때 앞단 출력을 나누고 묶음 출력을 잇는다.

컴파일 메모리가 head 수에 비례해서(2048²에서 head 24를 한 번에 컴파일하지 못한다) 어텐션을 head 묶음마다 부른다. 커널은
그대로다: head_group_views가 앞단(attn_front_fm) 출력을 묶음 뷰로 나누고, 묶음마다 attention2_fm을 부른 뒤
join_head_groups가 묶음 출력을 뒷단(attn_back_fm) 입력으로 잇는다. q·k의 행 뷰는 복사가 없고 커널이 뷰를 그대로 받는다.

커널이 import하지 않는 호스트 코드라 nkidnn/kernels 밖에 둔다(장벽 검사 기록과 NKI 추적 캐시는 kernels 폴더 파일의 내용
해시를 키로 쓴다). numpy와 torch만 쓰고 nki를 import하지 않는다.

    bounds = head_group_bounds(H, G, lnc)
    for (qg, kg, vg) in head_group_views(q_T, k_T, v, H, G, batch=B, lnc=lnc):
        os_.append(attention2_fm(qg, kg, vg, B * H // G, key_mask=mask, mask_tail=tail))
    o_T = join_head_groups(os_, batch=B)
"""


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
                k1_slice_probe.py). 런타임이 넘기기 전에 속에서 복사한다(칩: attention2_fm 호출이 연속 v보다 N 4224에서
                0.058 ms, 8192에서 0.083 ms 길다. k1_head_groups_check.py --time).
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
