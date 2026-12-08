"""stages 칸(block_gen.run_stages)의 커널 호출 방식. run_stages의 call 인자로 넘긴다.

head_group_call(n_heads, groups, lnc): 셀프 어텐션(attention2_fm)을 head 묶음 groups개로 나눠 부르고 잇는다. 큰 길이에서
attention2_fm 한 호출의 컴파일 메모리가 코어당 head 수에 비례해 커지기 때문이다(계획기 규칙 6, planner.choose_head_groups).
앞단 출력(q_T, k_T [B*F, L] 특징 우선, v [L, B*F] 토큰 우선)을 head_groups.head_group_views로 묶음마다 나누고, 묶음마다
attention2_fm(q_g, k_g, v_g, B*H/G, 같은 키워드)를 부르고, head_groups.join_head_groups로 이어 뒷단에 넘긴다. head마다
독립인 계산이라 결과는 한 번에 부른 것과 같다(바이트 동일은 칩과 시뮬레이터에서 확인한다: spec_block_check sim-gate,
hg-check).

뷰 도우미는 K1의 nkidnn/spec/head_groups.py다(nkidnn/kernels 밖: kernels/*.py의 내용은 실행기의 장벽 검사 기록과 칸 표의
키(kernel_sources_hash)에 들어가므로, 호스트 코드를 그 폴더에 두면 기록이 모두 무효가 된다). 이 파일도 같은 이유로
nkidnn/spec에 두고, block_gen.py도 고치지 않는다(run_stages는 call 인자로 이미 호출 방식을 받는다). 묶음 1이면 실행기는
call을 넘기지 않는다(지금과 호출열이 같다).

nki·torch를 import하지 않는다(커널과 도우미는 부를 때 찾는다). numpy(시뮬레이터)와 torch(칩) 텐서를 모두 받는다.
"""


def _attention2():
    from nkidnn.kernels.attention2 import attention2_fm
    return attention2_fm


def head_group_call(n_heads, groups, lnc=2, inner=None, join_order=None):
    """run_stages의 call: attention2_fm의 셀프 호출(q_T와 k_T의 모양이 같은 것)을 head 묶음으로 나눠 부른다. 다른 커널과
    크로스 호출(key 길이가 다르다)은 그대로 부른다.

    n_heads: 셀프 어텐션의 head 수 H(샘플당). groups: 묶음 수 G(H의 약수, LNC 2면 묶음당 head 짝수:
    head_groups.head_group_bounds). inner: 실제로 부르는 방법 inner(커널, *인자, **키워드)(None이면 커널을 바로 부른다.
    시뮬레이터는 lambda k, *a, **kw: nki.simulate(k)(*a, **kw)). join_order: 틀린 변형 시험용(묶음 출력을 이 순서로 잇는다.
    바르면 None). 묶음 호출마다 block_gen.check_kernel_args로 키워드 이름을 커널 서명과 대조한다. 출력이 튜플이면
    (check=True 진단의 (o_T, den, ...)) 자리마다 잇는다."""
    from nkidnn.kernels.block_gen import check_kernel_args
    n_heads, groups = int(n_heads), int(groups)
    att = _attention2()

    def run(kern, *a, **kw):
        check_kernel_args(kern, a, kw)
        return kern(*a, **kw) if inner is None else inner(kern, *a, **kw)

    def call(kern, *a, **kw):
        if groups == 1 or kern is not att or len(a) < 4:
            return run(kern, *a, **kw)
        q_T, k_T, v, heads = a[0], a[1], a[2], int(a[3])
        if tuple(q_T.shape) != tuple(k_T.shape):
            return run(kern, *a, **kw)              # 크로스(프롬프트 K/V): 길이가 달라 묶지 않는다
        if heads % n_heads:
            raise ValueError(f"attention2_fm heads {heads} is not a multiple of the spec's {n_heads} heads")
        from nkidnn.spec.head_groups import head_group_views, join_head_groups
        B = heads // n_heads
        views = head_group_views(q_T, k_T, v, n_heads, groups, batch=B, lnc=lnc)
        outs = [run(kern, qg, kg, vg, B * (n_heads // groups), *a[4:], **kw) for qg, kg, vg in views]
        if join_order is not None:
            outs = [outs[int(g)] for g in join_order]
        if isinstance(outs[0], (tuple, list)):
            return tuple(join_head_groups([r[j] for r in outs], batch=B) for j in range(len(outs[0])))
        return join_head_groups(outs, batch=B)

    call.head_groups = groups
    return call
