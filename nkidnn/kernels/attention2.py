"""특징 우선(feature-major) 어텐션, 2판. attention_fm(attention.py)과 같은 입력·출력·의미를 갖는 대체 커널.

    o_T[h*dh + d, q] = sum_k softmax_k(scale * q_h[:, q] . k_h[:, k]) v_h[k, d]

입출력 배치(HBM, bf16)는 attention_fm과 같다: q_T [G*dh, Tq], k_T [G*dh, Tk], v [Tk, G*dh](v_layout="token") 또는
[G*dh, Tk]("feature"), o_T [G*dh, Tq]. G = 배치 x head. dh <= 128, Tq, Tk >= 1 아무 값, LNC 1·2. 빠른 경로(score_max=C,
C'는 ln2 배수로 올린 값), 일반 경로(score_max=None, query별 최대값), check=True(분모 내보내기)도 attention_fm과 같다.
빠른 경로의 C는 점수 상한일 필요가 없다: 창 [-60, U] 안이면 된다(모듈 끝 "빠른 경로의 약속").

계산(unit = head 하나 x query 512개, key 타일 128개씩, 슬롯 = key 타일 하나)
    MM1  S^T[k, q] = K^T Q       stationary = K 타일 [dh, 128 key], moving = Q [dh, 512 query] -> PSUM fp32 bank 하나
    exp  P^T = exp(scale*S^T - C') Scalar Engine이 PSUM에서 읽어 bf16 SBUF(p_ring)로. key 타일 2개(bank 2개)씩 한 명령.
                                 key가 길면 타일마다 마지막 gp_cols(20)개 query 열은 GpSimd가 맡는다(VectorE가 fp32로 꺼낸다).
    MM2  O_aug[q, :] += P^T[k, q]^T [V | 1][k, :]  stationary = P^T [128 key, 128 query], moving = [V|1] [128 key, dh+1]
                                 마지막 열이 분모 sum_k P다(attention_fm과 같은 짧은 꼴).
    끝   O_aug -> (fp32, key 블록끼리 더한다) -> 분모 역수 곱 -> bf16 [query, dh] -> 전치 -> o_T [dh, query]

Tensor Engine 하한과 98%가 안 되는 이유(명령 비용은 attention2_ubench.py로 이 칩에서 잰 값)
    행렬곱 발행 간격은 moving 열 N에 대해 N >= 128이면 약 N + 4..8 사이클(512열 215 ns, 129열 57 ns, 128열 55 ns),
    N이 작으면 최소 약 65 사이클이다. 슬롯 하나(key 128 x query 512)는 MM1 1개 + MM2 4개 = 516 + 4 x 137 = 1064 사이클
    = 443 ns이고, 이상값 1024 사이클(426.7 ns)의 96.2%다. 파이프라인 안에서 잰 정상 상태가 정확히 이 값이다(442.5 ns/슬롯).
    차이는 [V|1]의 129번째 열(분모)과 129열 행렬곱의 명령당 고정 비용이다. 분모 없이 128열이면 98%를 넘지만 분모를 얻을
    다른 길이 이 칩에 없다:
      - 긴 꼴(V가 stationary [128 key, dh], P^T가 512열 moving)은 행렬곱만 99.2%지만 dh = 128이면 [V | 1]이 129열이라
        stationary(최대 128열)에 안 들어간다. 분모를 1 행렬곱으로 따로 구하면 key 타일마다 512열 행렬곱이 하나 더 든다.
      - key 타일끼리 P^T를 먼저 더해 두는 일(partition당 key 타일마다 512 원소)은 VectorE fp32가 원소당 1.17 ns,
        tensor_reduce도 원소당 약 1 사이클(성능 모드 없음)이라 Tensor Engine의 슬롯 시간(430 ns)보다 길다. bf16 2배 모드로
        더하면 반올림 오차가 뾰족한 query에서 0.1-0.25%다. GpSimd는 원소당 3.7 ns, DMA 누산은 대역폭이 모자란다.
      - 1열 moving 행렬곱(stationary = P^T)은 최소 65 사이클이라 query 128개마다 하나씩이면 key 타일당 260 사이클이다.
      - nki 0.8.0은 tfloat32 행렬곱을 검증기에서 거부한다(float32r). fp32 행렬곱은 bf16의 두 배 시간이다.
      - query 우선 배치(S, 분모는 Scalar Engine 누산기로 공짜)는 MM2에 P 전치가 필요하다. Tensor Engine 전치는 MM2만큼,
        DMA 전치는 128 KiB에 약 2 us라 둘 다 슬롯 시간을 넘는다.
    그래서 짧은 꼴을 유지하고, Tensor Engine을 그 하한(443 ns/슬롯)에 붙여 두는 것이 이 커널의 목표다. Scalar Engine exp는
    51 ns + 0.833 ns/원소(2 타일 1024 원소면 904 ns > 886 ns)라 혼자서는 Tensor Engine보다 느리다 -> 일부를 GpSimd로.

두 가지 배치(key 길이로 고른다)
  긴 key(min(kblock, key 타일 수) >= 8): MM2를 query 부분 타일 우선으로 돈다. unit마다 key 블록(kblock: 빠른 경로 16,
    일반 경로 32 타일. 블록이 unit 하나면 O_aug를 PSUM에서 바로 정규화한다)에 대해
    i=0의 모든 key 타일, i=1의 모든 key 타일, ... O_aug 누산 그룹이 bank 안에서 번갈아 열리지 않고 차례로 열리므로(NCC_ISCH713
    조건) O_aug bank 2개면 되고, 남은 6 bank가 점수 버퍼 3벌(exp 그룹 2타일)이 된다. 3벌이면 Tensor Engine이 exp 그룹 둘만큼
    앞서 갈 수 있다(2벌 x 3타일보다 빨랐다: 0.936 대 1.110 ms). MM2는 MM1보다 약 3/4 블록 늦게 돌고, 블록이 끝날 때마다 O_aug를
    fp32 SBUF로 비우고 더한다(o_raw). unit의 마지막 그룹 뒤에 역수 한 명령 + 곱 한 명령(역수를 dh 축으로 stride 0으로 늘려
    읽는다) -> o_n bf16 -> DMA 전치(unit마다 [128, 4, 128] 한 번) -> 출력 묶음 -> HBM.
  짧은 key(크로스 어텐션 등): unit이 짧아 VectorE와 DMA 전치가 묶는다. 같은 unit의 연속 O_aug 그룹 2개를 bank 하나에
    차례로 쌓아(oaug_pack=2, bank 3개) VectorE 복사 한 번이 둘을 비우고, 출력 전치는 Tensor Engine(nc_transpose, bf16 PSUM)
    으로 한 뒤 VectorE가 꺼낸다(PSUM bf16 읽기). 전치는 정규화가 끝날 즈음까지 tr_defer(8) 슬롯 미뤄 낸다(2면 0.220,
    3이면 0.191, 6 이상이면 0.154 ms). GpSimd 몫은 끈다(꺼내는 VectorE 복사가 묶는 엔진을 더 무겁게 한다).
    일반 경로도 GpSimd 몫을 끈다: Tensor Engine(오프셋 행렬곱)이 묶고 VectorE는 query별 최대값으로 바쁘다.

PSUM 계획(partition당 2 KiB bank 8개, 주소를 직접 정한다)
    긴 key, 빠른 경로: bank 0-1 O_aug(그룹 c -> bank c % 2), bank 2-7 점수 3벌 x 2 bank
    긴 key, 일반 경로: bank 0-1 O_aug, bank 2-5 점수 2벌 x 2 bank, bank 6-7 query별 최대값 계산(q-major 점수)
    짧은 key, 빠른 경로: bank 0-2 O_aug 묶음(그룹 2개씩), bank 3-6 점수 2벌 x 2 bank, bank 7 출력 전치(bf16)
    짧은 key, 일반 경로: bank 0-2 O_aug 묶음, bank 3-4 점수 2벌 x 1 bank, bank 5-6 최대값 계산, bank 7 출력 전치
    마지막 unit은 점수 bank 0에서 Tensor Engine으로 전치한다(꼬리 단축: 8 -> 5 us).
SBUF 계획(partition당, dh = 128, Tk = 4096): K 8 KiB x 2벌, [V|1] 10 KiB x 2벌(행 간격 160 원소), Q·출력 묶음(query 2048개)
    4 KiB x 2벌씩, P^T 링(계획이 센 동시 생존 exp 그룹 수 x 2 KiB, 약 40 KiB), o_raw/o_n 약 6 KiB.
    a2_sbuf_bytes가 세고 커널이 assert로 막는다(넘치면 컴파일러가 NCC_INLA001로 죽는다).

엔진별 일
    Tensor  MM1, MM2(+ 짧은 key의 출력 전치, 마지막 unit 전치, 일반 경로의 최대값·오프셋 행렬곱)
    Scalar  exp만. 첫 head의 V 적재 DMA는 Scalar Engine DGE 큐로(그때는 exp가 없다)
    Vector  GpSimd 몫 점수 꺼내기, O_aug 비우기/더하기, 역수·곱, (짧은 key) 전치 결과 꺼내기, 일반 경로 최대값
    GpSimd  exp 일부(gp_batch=2 그룹씩: GpSimd 명령은 약 400 ns 고정 비용 + 원소당 약 14 ns)
    DMA     Sync 큐: K/V/Q 적재(head·묶음 단위로 미리), 출력 저장. 전치 큐: 긴 key의 출력 전치

스케줄(attention2_pipeline, A2Plan): 모든 엔진의 명령을 하나의 프로그램 순서로 낸다(no_reorder). 슬롯 s마다
[적재 훅, 미룬 일] -> MM1(s) -> (exp 그룹 g가 s에서 끝나면) exp(g), 그룹 g - copy_lag의 GpSimd 몫(꺼내기, 2그룹마다 GpSimd exp)
-> 이 슬롯에 배정된 MM2들 -> 닫힌 O_aug 묶음 비우기(-> unit 정규화 -> 출력 전치). A2Plan이 MM2 스트림(unit, 블록, i, t)을
슬롯당 최대 4개씩, 그 key 타일의 exp가 끝났을 슬롯(그룹 끝 + exp_lag, GpSimd 열을 읽는 i는 GpSimd 묶음 끝 + gp_lag) 뒤에
놓는다. 엔진 큐는 순서대로 실행되므로 각 명령은 입력이 준비될 즈음의 자리에 둬야 뒤의 일을 막지 않는다. 전역 프로그램 순서가
생산자 뒤에 소비자를 두므로 엔진 사이 교착은 없다.

설계에서 배운 것(이 칩에서 확인)
  - 컴파일러는 같은 PSUM bank를 읽는 VectorE 명령과 ScalarE 명령을 차례로 묶는다. GpSimd 몫 꺼내기를 exp와 같은 자리에
    두면 exp가 VectorE 세마포어를 평균 0.4 us 기다렸다(1.128 ms). 한 그룹 늦게(copy_lag=1) 낸다.
  - copy_lag은 점수 버퍼 수 - 1 이하여야 한다. 넘으면 다음 MM1이 덮어쓴 점수를 꺼낸다(copy_lag=2, 버퍼 2벌에서 칩 출력 오차
    24%. 검사가 잡았다). A2Shape가 assert로 막는다.
  - moving 시작 주소가 64 B 배수가 아니면 행렬곱이 두 배 느리다(129열 57 -> 108 ns). [V|1] 행 간격을 160 원소로 둔다.
    moving을 stride 2/32로 읽으면 2배/4배 느리다. Scalar Engine 출력을 stride 32로 쓰면 7% 느리다.
  - GpSimd exp는 PSUM을 못 읽고 명령당 고정 비용이 크다. 24열 이상이면 GpSimd가 묶는다(1.087 ms). 20열, 2그룹 묶음이 좋다.
  - 첫 head의 V(행 256 B)를 K·Q와 같은 Sync 큐에 두면 첫 MM1이 그 뒤에서 기다린다.
  - 미룬 일(later)이 읽는 버퍼를 그 뒤에 나오는 일이 다시 쓰면 안 된다. 프로그램 순서가 곧 의미라서, 미룬 전치가 다음
    unit의 정규화(같은 o_n 칸)보다 뒤에 나가면 덮어쓴 값을 전치한다(크로스 어텐션 칩 출력 오차 17%, 시뮬레이터에서는
    Tk=300 일반 경로에서 60%로 재현). o_n 칸을 쓰기 전에 그 칸의 미룬 전치를 먼저 낸다(claim_on). 시간만 재는 실행은
    출력을 검사하지 않으므로, 스케줄을 바꾸면 칩 검증(29_attention2_check.py)을 다시 돌린다.
  - 같은 unit의 연속 O_aug 그룹 둘을 한 PSUM bank의 다른 칸에 차례로 쌓는 것(oaug_pack=2)은 칩에서 맞다(차례로 열고 닫으면
    NCC_ISCH713도 없다).
  - 칩 전체 전력 스로틀은 다른 코어의 작업에도 걸린다(50% 한도가 25-70% 시간). 잴 때는 /dev/neuron0을 쥔 다른 프로세스가
    없을 때까지 기다린 뒤 90초 쉰다(scripts/remote/attention2_quiet.sh).

긴 구간이 통째로 느려지는 현상(attention_fm의 seg_steps 원인 조사)
    한 구간(같은 버퍼 할당을 쓰는 범위)이 길면 커널 전체가 처음부터 5배 이상 느리다. attention_fm 느린 판의 프로파일에서
    Tensor Engine이 자기 세마포어(S[5] Tensor)를 기다리는 명령이 20744개(반복마다 약 4개) 있었고 정상 판에는 없다. 그런
    대기마다 행렬곱 완료 지연(약 0.3 us)이 드러난다. 명령 수는 구간 길이에 정비례로 늘었고(컴파일러 패스별 명령 수 비가
    정확히 1.5) 추가 명령은 없다. 즉 컴파일러가 의존성을 세마포어로 바꾸는 방식이 달라진다.
    컴파일 로그(alloc_semaphores 입력의 "Max writers / Max Readers", 버퍼 할당 하나의 최대 쓰기·읽기 명령 수)로 보면
      빠름: attention_fm head 8개(W 5184, R 20736), 이 커널 구간 3개(W 7776, R 15552), FFN T=18432(W 1152, R 18432)
      느림: attention_fm head 12개(W 7776, R 31104), 16개(W 10368, R 41472), 이 커널 한 구간 head 8/10/12/16개
            (W 10368-20736, R 20736-41472)
    이 커널 head 32개 4096^2 한 구간(W 8192, R 16384, 합 32768)은 빠르다(1.840 ms, 구간 둘로 나누면 1.855 ms).
    모든 점이 "R + 2W > 32768이면 느리다"와 맞는다(추론이다. 컴파일러 문서로 확인하지 못했다). 구간마다 버퍼를 새로
    할당하면 수가 줄어 제 속도가 난다. 장벽은 필요 없다: 9216^2, head 16개에서 구간 3개로 장벽 있음 4.687 ms, 없음 4.687 ms,
    한 구간 26.47 ms. 그래서 seg_tiles(코어당 key 타일 슬롯)로 구간을 나누되 장벽은 기본으로 두지 않는다(seg_barrier=False).
    이 커널은 슬롯당 p_ring 읽기 4, O_aug bank 쓰기 2라 R + 2W = 8 x 슬롯 -> 구간당 4096 슬롯 이하(seg_tiles 기본값).
    구간을 하나 더 두면 첫 적재가 다시 드러나 약 15 us가 든다.

측정(2026-12-07, Trn2, 논리 코어 1개 = 물리 코어 2개, bf16, nrtpy device 모드 20회 최소값, 다른 프로세스가 칩을 쓰지 않을
때까지 기다린 뒤 90초 쉬고, scripts/remote/attention2_time.sh. 같은 조건에서 attention_fm과 나란히 쟀다. 스로틀 50% 한도
시간 비율 0.1-5%. 피크 157.2 TFLOPS)
    셀프 4096^2, head 16   0.9345 ms  93.6%  (attention_fm 0.9747 ms 89.7%)  MFU 93.0, TE 97.3%, ACT 97.3%, GpSimd 83.8%
    셀프 4096^2, head 32   1.8403 ms  95.0%  (1.9282 ms 90.7%)                MFU 94.8, TE 98.6%, ACT 98.5%, GpSimd 95.8%
    셀프 9216^2, head 16   4.6864 ms  94.4%  (4.8293 ms 91.7%)                MFU 94.3, TE 98.4%, ACT 99.0%, GpSimd 97.4%
    크로스 4096x512, 16    0.1546 ms  70.7%  (0.1776 ms 61.5%)
    크로스 4096x512, 32    0.2838 ms  77.0%  (0.3278 ms 66.7%)
    일반 경로 4096^2, 16   1.8889 ms         (1.9042 ms)  key 블록 32. 16이면 1.9243 ms(VectorE가 최대값과 비우기로 묶임)
    LNC 1(물리 코어 하나, 피크 78.6): 셀프 4096^2 head 16 1.8376 ms 95.2% (1.9238 ms 90.9%),
                                      크로스 head 16 0.2794 ms (0.3275 ms)
    head 16, 4096^2 셀프의 타임라인(프로파일): 런타임 시작부 11.7 us -> 첫 MM1 15.9-17.5 us(첫 head의 K/V 적재를 기다림)
    -> 처음 32 슬롯 약 650 ns/슬롯 -> 정상 상태 442.5 ns/슬롯(Tensor Engine 하한) -> 마지막 MM1 뒤 MM2 잔여 약 5 us
    -> 출력 약 5 us. 하한 대비 손실은 시작부·첫 적재·꼬리가 거의 전부다.

키 마스크(key_mask, mask_tail. key_mask=None이면 마스크 이전과 같은 명령열)
    텍스트를 버킷 길이로 채우고 채운 키를 뺀다. 채운 키는 시퀀스 끝 [Tk - mask_tail, Tk)에만 있으므로 그 구간에 걸치는
    key 타일(꼬리 타일, 첫 타일 t0 = (Tk - mask_tail) // 128)만 처리한다. 텍스트 시작이 타일 경계가 아니어도 된다.
    계약(누가 무엇을 하나):
      - 호출자(k·v를 만드는 쪽, 어텐션 앞단): 마스크가 0인 키의 k_T 열과 v 행을 정확히 0으로 둔다. 앞단은 출력을 비울 때
        토큰별 마스크를 곱하면 된다(k는 특징 우선이라 key 축이 free: 펼친 행 곱, v는 토큰 우선이라 partition별 곱).
      - 이 커널: 꼬리 타일의 [V|1]에서 1 열을 m(0/1)으로 둔다. 채운 키는 점수 0, exp(scale x 0 - C') = 2^-k(빠른 경로)이고
        그 행의 [V|m]이 0이라 분자와 분모에서 함께 빠진다. 일반 경로는 아래 둘을 더 한다.
      - 마스크 값은 실행 중 입력이라 유효 길이가 바뀌어도 다시 컴파일하지 않는다. mask_tail은 컴파일 시점 값이다.
      - 마스크 값은 0과 1만 쓴다. 그 밖의 값은 정의되지 않는다(분모 열에 그대로 들어가 부분 가중 키가 된다).
      - 꼬리 [Tk - mask_tail, Tk) 밖의 마스크는 읽지 않는다(그 키는 유효로 본다). 마스크를 만드는 쪽이
        mask[:, :Tk - mask_tail]이 모두 1임을 보장한다(꼬리 밖의 0은 무시된다).
      - 계약이 깨지면(채운 k·v가 0이 아니면) 그 키의 P x V가 분자에 들어가 결과가 틀린다(채운 k가 크면 exp가 넘친다).
        탐침(a2_mask_probe.py)의 틀린 변형 kv가 이것을 잡는다.
    준비(구간마다 한 번, 파이프라인 앞): 마스크를 [꼬리 타일, 128 key] 행으로 촘촘히 싣고(꼬리 밖은 1) Tensor Engine으로
    전치해 key가 partition인 열을 만든다. DMA는 소프트웨어 DGE 큐로 내서 첫 K/Q 적재 앞에 서지 않게 한다. 분모 열은 K/V
    버퍼마다 있고 V 적재가 건드리지 않으므로 버퍼의 샘플이 바뀔 때만 다시 쓴다(B=1이면 버퍼마다 파이프라인 앞에서 한 번,
    head마다 드는 일은 없다).
    일반 경로: (1) query별 최대값을 구하는 q-major 점수 묶음 중 꼬리에 걸치는 것에 ones^T x [(m-1)*BIG] rank-1 행렬곱을
    누산해 채운 키를 뺀다(채운 키의 점수 0이 실제 키보다 높아도 최대값이 유효 키에서 나온다). (2) 꼬리 타일의 오프셋
    행렬곱 stationary를 -1 대신 -m으로 둬 채운 키에는 오프셋을 빼지 않는다(채운 키는 exp(0) = 1). 그대로 빼면 실제 최대
    점수가 -88보다 낮은 query에서 exp(-scale x m_q)가 넘쳐 inf x 0 = NaN이었다(실제 최대 점수 -100 적대 입력, 시뮬레이터).
    요구: 샘플마다 유효 키가 하나 이상. 채운 query 행의 출력은 유한한 값이고 버린다.
    고른 경위(K2-T1, 칩 head 24, nrtpy device, 조용한 칩, 마스크 없음 대비): 두 후보를 쟀다. (가) 꼬리 타일을 exp 묶음에서
        떼어 타일마다 bias (m-1)*BIG - C'는 N 8192(버킷 4096)에서 +370 %(MFU 20 %, 스로틀 한도 0.5 구간 67 %, 원인
        미규명), N 4608에서 +3.96 %였다. (나) 이 커널이 head마다 꼬리 K x m, V x m, 분모 열 = m을 VectorE로 고치는 방식은
        N 4224 +0.05 %, N 4608 +0.11 %, N 8192 +2.32 %, 전부 꼬리인 N 512 +13.9 %였다. (나)를 고르고(K2-T1), K·V를 0으로
        두는 일을 만드는 쪽으로 옮겨 head마다 드는 일을 없앴다(K2-T2).
    비용(K2-T2, 같은 조건, 마스크 없음 대비): 빠른 경로 N 4224 -0.06 %, N 4608 -0.07 %, N 8192 -0.02 %, N 512 -0.50 %,
        N 128 +1.0 %(0.6 us). 같은 측정에서 K2-T1 판은 N 4224 +0.06 %, N 8192 +2.33 %, N 512 +13.4 %였다. 일반 경로는
        N 4224 +0.70 %, N 8192 +11.7 %(K2-T1 판 +13.0 %). 최대값 구간의 rank-1 행렬곱이 꼬리 타일 수만큼 Tensor Engine
        명령을 더하기 때문으로 본다(추정. N 8192는 key의 절반이 꼬리).

exp 오프셋을 실행 중 입력으로(score_bias, K2-T3. 기본은 꺼짐)
    빠른 경로의 exp(scale x s - C')에서 -C'를 HBM [1] fp32 입력으로 받아 [P,1] SBUF 타일로 싣고 Scalar Engine exp와
    GpSimd exp의 bias로 쓴다(cross_half_fm의 score_bias와 같은 방식). C'가 같으면 컴파일 시점 상수 판과 출력이 비트까지
    같다(칩: Anima 크기 head 16·4096^2에서 8·ln2의 1~10배 상수 열 개 전부, check=True의 분모 포함, MOSS 크기 head 24·
    N 4224에서 마스크 있음·없음 각 상수 셋).
    시간(nrtpy device, 조용한 칩, 3회 최소값의 중앙값): head 16·4096^2 0.9352 -> 1.0233 ms(+9.4 %), head 24·N 4224
    1.6199 -> 1.7459 ms(+7.8 %), 같은 크기 마스크 있음 1.6188 -> 1.7448 ms(+7.8 %). 프로파일에서 명령 수는 같고 Scalar
    Engine exp 한 명령이 947.7 -> 1056.8 ns다(GpSimd exp는 두 판 모두 타일 bias라 1507 ns로 같다). Scalar Engine만 묶는
    명령 단위 측정(a2_bias_ubench.py, 일반 창): 상수 bias 1063.9 ns, SBUF fp32 타일 1154.2 ns, PSUM fp32 타일 1124.4 ns,
    SBUF bf16 타일 1154.5 ns. 타일 bias를 읽는 비용이 명령마다 60~90 ns 붙고, activation에는 실행 중 레지스터 값을
    bias로 줄 방법이 없다(문서: bias는 컴파일 시점 상수 또는 [N,1] 타일). 이 커널의 빠른 경로는 Scalar Engine exp가
    Tensor Engine과 함께 묶는 엔진이라 그 비용이 그대로 시간이 된다. 그래서 "시간이 늘지 않는다"는 판정 8의 조건을 이
    방식으로는 맞출 수 없어 기본을 컴파일 시점 상수로 두고, 실행 중 오프셋은 컴파일 개수가 더 중요한 곳에서 고르는
    선택지로 남긴다(선택은 주 세션 판정).
    블록 커널 수(K2-T3 완료 기준): Anima 통과(해상도·배치 크기 하나)에 컴파일 시점 상수(기본)면 셀프 상수 종류(CLAUDE.md
    기록 8종) + 일반 경로(블록 25) 1 = 9개, score_bias를 켜면 빠른 경로 1 + 일반 경로 1 = 2개다(크로스 상수는
    dit_block_fused_fm에서 이미 실행 중 입력이다). 8종은 이 태스크에서 다시 세지 않았다.

빠른 경로의 약속(K2-T7. 예전 약속 "C >= 점수 상한"은 위쪽 조건의 충분조건이었다)
    softmax는 이동에 불변이라 exp(scale*s - C')의 C'는 넘침과 밑넘침만 없으면 무엇이든 같은 계산이다. 조건은 둘이다.
    아래: 모든 query에서 log 분모 = log sum_k exp(scale*s - C') >= -60. 칩 밑넘침은 P = e^x가 bf16에서 0이 되는 곳
        (x 약 -87, 모든 키가 같은 점수면 log 분모로 약 -87 + ln Tk)이고, -60은 거기까지 27의 여유다.
    위: 모든 점수에서 scale*s - C' <= U = min(ln bf16 최대, ln fp32 최대 - ln Tk - ln max(1, |v|max))
        (a2_window_limit). P = e^U를 bf16에 싣고(88.72), 분모 sum_k P <= Tk e^U와 분자 sum_k P v <= Tk e^U |v|max를 fp32
        PSUM에 쌓는다(88.72). Tk 20480, |v|max 301이면 U = 73.1이다.
    감시: check=True의 den으로 아래쪽을, check_over=True의 over로 위쪽을 잰다(a2_check_window). 실측으로 C'를 정한다
        (MOSS: scripts/remote/moss_score_range.py, 칩 확인: scripts/remote/a2_window_probe.py).
    커널 안에 "C >= 상한"을 가정한 clamp나 assert는 없다(C'를 올림하는 것뿐). 호스트 쪽의 attention.choose_score_max
    (창 59, C = 상한)와 attention.check_denominators(high=70)는 예전 약속을 따른다(위쪽 초과가 크면 log 분모가 70을 넘을 수
    있다).

길이가 512·16의 배수가 아닐 때(K2-T8: MOSS 1024^2 = 4096 이미지 토큰 + 텍스트 버킷)
    query: unit 수(cdiv(Tq, 512))는 그대로 두고 query 128개 묶음을 unit에 고르게 나눈다(q_balance). 4224는 예전 8 x 512 +
        128에서 6 x 512 + 3 x 384. 128열 꼬리 unit은 GpSimd 몫이 없고 exp 명령이 작아 Scalar Engine이 묶었다. 512보다 좁은
        unit의 GpSimd 몫은 너비에 비례한다(384열 15, 256열 10).
    key: 나머지가 작으면(0 < key 타일 수 % 목표 < 목표/2) 블록 수를 몫으로 두고 고르게 키운다(33타일 17 + 16). 나머지가
        크면 예전 그대로다(40타일은 16+16+8이 20+20보다 0.9% 빨랐다).
    칩(head 24, 논리 코어 1, nrtpy device, 피크 대비): 4224 86.1 -> 91.8%, 4224 + 키 마스크 86.2 -> 91.8%, 4352 87.5 ->
        91.9%, 4608 92.2 -> 93.3%, 일반 경로 4224 43.0 -> 45.5%. 4096, 5120, 6144, 8192와 Anima 꼴은 명령열이 그대로다.
    남은 차이(4096^2는 94.4%): 384열 unit의 슬롯이 약 370~390 ns로 Tensor Engine 하한(335 ns)보다 길다(512열 unit은 443 ns로
        하한). 세 엔진(Tensor, Scalar, GpSimd)이 모두 98% 안팎으로 바쁘고, 좁은 unit의 GpSimd 몫(9~15열)과 GpSimd 열을 읽는
        MM2의 지연(+2 슬롯)을 바꾼 변형 다섯은 차이가 없었다(±0.05%). 명령당 고정 비용(Scalar Engine exp 약 51 ns, GpSimd
        exp 약 400 ns)이 unit 너비와 함께 줄지 않는 것이 원인으로 보인다(추론, 프로파일에서 384열 exp [369 x 2]의 길이가
        790 ns = 슬롯당 395 ns).

긴 시퀀스(K2-T6: MOSS 2048^2 = 16384 이미지 토큰 + 텍스트 128~4096)
    SBUF: 코어당 key 타일 슬롯이 seg_tiles(4096)를 넘으면 head 구간으로 나누므로 N 16384 이상, head 24에서는 구간마다
    코어당 head 하나다. 예전 기본(K/V 두 벌)은 두 번째 벌을 쓰지 않으면서 N 20480에서 K/V만 184 KB였다(빠른 경로
    237 KB > 213 KB). 이제 벌 수를 코어가 구간에서 도는 head 수로 자른다(K/V 92 KB, 빠른 경로 145 KB, 일반 경로 172 KB).
    일반 경로 + 키 마스크 4096은 마스크 버퍼(약 50 KB)까지 더해 223 KB라 Q·출력 묶음(chunk_q)을 512로 줄인다(210 KB).
    컴파일 메모리: 이 커널은 명령을 모두 펼쳐 내므로 명령 수가 코어당 슬롯 수에 비례하고, neuronx-cc(walrus_driver)의
    메모리도 그렇다(호스트 측정, 최대 RSS, 컴파일 시간): N 20480에서 head 4개 16 GB·3.5분(일반 경로 + 마스크 22 GB·
    4.7분), head 8개 33 GB·15분, head 24개는 84 GB를 넘어 인스턴스(124 GB, 다른 작업과 같이 쓴다)에서 끝내지 못했다
    (24분에 멈춤). head 24, N 8192는 19 GB·5.6분이다. 그래서 N 16384 이상은 head를 나눠 부른다(호출당 head 8개 이하).
    head를 묶음으로 나눠 부를 때: unit(head 하나 x query 512개)의 계산은 어느 코어·구간에서 도는지와 무관하므로 출력이
    같다(칩: 20480에서 head 8 한 번과 head 4 두 번이 바이트까지 같다). 두 코어는 work 목록(head x unit)을 반씩 나누므로
    묶음의 head 수가 홀수여도 한쪽으로 쏠리지 않는다. 시간은 head 수에 비례하고(20480 head 8 = head 4의 2.0005배) 호출마다
    시작부와 첫 K/V 적재(합쳐 약 30 us, 추정)가 더 든다.
    칩(논리 코어 1, nrtpy device, 피크 대비): 20480 head 4 빠른 93.8%(마스크 4096도 93.8%), 일반 46.3%(마스크 4096 43.5%),
    16512 빠른 93.6%(마스크 128 93.5%), 일반 + 마스크 128 46.0%, 16384 94.5%. 슬롯 시간 455 ns(4096^2 head 24 453 ns).
    head 8 묶음도 같은 비율이다: 20480 빠른 93.8%(마스크 4096 93.8%), 일반 + 마스크 4096 43.5%, 16512 빠른 + 마스크 128
    93.7%, 일반 + 마스크 128 46.1%(호출 시간은 head 4의 1.997~2.001배).
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl
import nki.lnc as lnc

from nkidnn.kernels.budget import SBUF_BYTES_TRN2, sbuf_budget  # noqa: F401  (SBUF_BYTES_TRN2: 호스트 미리 보기)


def _cdiv(a, b):
    return (a + b - 1) // b


LN2 = math.log(2.0)
# 키 마스크에서 채운 키의 점수·exp 인자에 더하는 음수의 크기. exp(-3e4 + x)는 fp32에서 0이고, bf16(일반 경로의 q-major
# 점수 행)으로도 정확하지는 않지만 충분히 크다(-29952). 유효 키는 (m - 1) * BIG = 0이라 값이 바뀌지 않는다.
MASK_BIG = 30000.0


def a2_round_score_max(score_max):
    """빠른 경로 상수 C를 커널이 쓰는 C'(ln2 배수로 올림)로. 점수 0인 key의 확률 exp(-C')가 2의 거듭제곱이 된다."""
    return math.ceil(float(score_max) / LN2) * LN2


def a2_score_bias(score_max):
    """커널 입력 score_bias: [-C'] (fp32, 모양 [1]). cross_half.cross_score_bias와 같은 꼴."""
    import numpy as np
    return np.array([-a2_round_score_max(score_max)], dtype=np.float32)


# 빠른 경로의 창(모듈 끝 "빠른 경로의 약속" 참고). ln(fp32 최대) = 88.72, ln(bf16 최대) = 88.72.
A2_LN_FP32_MAX = math.log(3.4028234663852886e38)
A2_LN_BF16_MAX = math.log(3.3895313892515355e38)
A2_LOGDEN_MIN = -60.0
# chunk_q(None)의 시작값: 예전 기본값. SBUF가 모자라면 반씩 줄인다(K2-T6)
A2_CHUNK_Q_MAX = 2048


def a2_window_limit(tk, v_absmax=1.0):
    """위쪽 한계 U: 점수 - C' <= U면 P = e^(s - C')(bf16), 분모 sum_k P <= Tk e^U(fp32), 분자 sum_k P v <= Tk e^U |v|max
    (fp32)가 넘치지 않는다. U = min(ln bf16 최대, ln fp32 최대 - ln Tk - ln max(1, |v|max))."""
    return min(A2_LN_BF16_MAX, A2_LN_FP32_MAX - math.log(max(1, int(tk))) - math.log(max(1.0, float(v_absmax))))


def a2_check_window(den, over=None, tk=None, v_absmax=1.0, low=A2_LOGDEN_MIN, valid=None):
    """check=True(와 check_over=True)로 받은 den [G, Tq], over [G, Tq]가 창 안인지 본다. 어기면 ValueError.
    반환 dict: logden_min, logden_max, over_max, U(tk를 주면), 여유(아래 = logden_min - low, 위 = U - over_max), n_rows.

    계약: 판정에는 유효 query 행만 넣는다. 호출자가 유효 행만 잘라 넘기거나 valid를 준다. 채운 query 행(키 마스크의 버킷
    채움 등)의 분모·초과는 커널이 계산하지만 쓰이지 않는 값이라, 그대로 넣으면 창을 어기지 않았는데 위반으로 나올 수 있다.
    valid: bool 배열(1이 유효), den과 같은 모양이거나 [Tq](모든 head에 같은 행) 또는 [G, 1]처럼 넓혀 맞출 수 있는 모양.
        None이면 모든 행을 본다(예전과 같다).
    """
    import numpy as np
    d = np.asarray(den, dtype=np.float64)
    o = None if over is None else np.asarray(over, dtype=np.float64)
    if valid is not None:
        m = np.broadcast_to(np.asarray(valid, dtype=bool), d.shape)
        d = d[m]
        if o is not None:
            o = o[np.broadcast_to(np.asarray(valid, dtype=bool), o.shape)]
    with np.errstate(divide="ignore", invalid="ignore"):
        ld = np.log(d)
    res = {"logden_min": float(np.min(ld)) if np.all(np.isfinite(ld)) else float("-inf"),
           "logden_max": float(np.max(ld)) if np.all(np.isfinite(ld)) else float("inf"),
           "finite": bool(np.all(np.isfinite(d)) and np.all(d > 0)),
           "n_rows": int(d.size)}
    if o is not None:
        res["over_max"] = float(np.max(o)) if np.all(np.isfinite(o)) else float("inf")
        res["finite"] = res["finite"] and bool(np.all(np.isfinite(o)))
    if tk is not None:
        res["U"] = a2_window_limit(tk, v_absmax)
    res["margin_low"] = res["logden_min"] - low
    if "U" in res and "over_max" in res:
        res["margin_high"] = res["U"] - res["over_max"]
    bad = (not res["finite"]) or res["margin_low"] < 0 or res.get("margin_high", 0.0) < 0
    if bad:
        raise ValueError(f"attention2 fast-path window violated: {res}")
    return res


class A2Shape:
    """커널 전체가 공유하는 타일 크기와 스케줄 상수."""

    def __init__(self, dh, tk, q_block, egroup=3, n_oaug=2, kblock=16, gp_cols=16, exp_lag=4, gp_lag=6,
                 mm2_cap=4, n_spare=0, copy_lag=1, gp_batch=2, oaug_pack=1, te_tr=False):
        self.P = nl.tile_size.pmax                       # partition 수, key 타일 크기
        self.MOV = nl.tile_size.gemm_moving_fmax         # moving free 한도 = PSUM bank의 fp32 수
        self.STAT = nl.tile_size.gemm_stationary_fmax    # stationary free 한도 = query 부분 타일
        assert q_block <= self.MOV, "q_block > 512 does not fit one PSUM bank per score tile"
        self.dh = dh
        self.tk = tk
        self.nkt = _cdiv(tk, self.P)
        self.kr_last = tk - (self.nkt - 1) * self.P
        self.qb = q_block
        self.nsub = _cdiv(q_block, self.STAT)
        self.egroup = egroup
        self.n_oaug = n_oaug
        # bank 하나에 차례로 여는 O_aug 그룹 수(같은 unit·key 블록의 연속 그룹). 2면 VectorE 복사 한 번이 둘을 비운다.
        assert 1 <= oaug_pack and oaug_pack * (dh + 1) * 4 <= nl.tile_size.psum_fmax * 4
        self.oaug_pack = oaug_pack
        self.kblock = max(1, kblock)
        self.gp_cols = gp_cols
        self.exp_lag = exp_lag
        self.gp_lag = gp_lag
        self.mm2_cap = mm2_cap
        self.n_spare = n_spare
        # GpSimd 몫 점수 꺼내기(VectorE)를 exp 그룹 몇 개 뒤에 낼지. 컴파일러는 같은 PSUM bank를 읽는 VectorE와
        # ScalarE 명령을 차례로 묶는다(측정: 같은 자리에 두면 exp가 VectorE 세마포어를 평균 0.4 us 기다렸다).
        self.copy_lag = copy_lag
        # GpSimd exp 한 명령이 덮는 exp 그룹 수. GpSimd 명령은 고정 비용이 크다(측정: [128, 32] fp32 -> bf16 858 ns,
        # 원소당 약 14 ns + 약 400 ns).
        self.gp_batch = max(1, gp_batch)
        n_banks = nl.tile_size.psum_num_banks
        # 출력 전치를 Tensor Engine으로(bank 하나, bf16 전치 출력). key가 짧으면 unit이 짧아 DMA 전치가 묶는다
        # (측정: 크로스 어텐션에서 [128, 4, 128] bf16 DMA 전치가 unit마다 약 2 us, 전치 큐 74% 사용).
        self.te_tr = te_tr
        # 점수 버퍼 수: 남은 bank를 exp 그룹 크기로 나눈 몫. 많을수록 Tensor Engine이 Scalar Engine보다 앞서 갈 수 있다.
        self.n_sbuf = (n_banks - n_oaug - n_spare - (1 if te_tr else 0)) // egroup
        assert self.n_sbuf >= 2, "PSUM too small for this egroup"
        # 꺼내기는 그 점수 버퍼를 다음에 쓰는 MM1(그룹 g + n_sbuf)보다 앞서야 한다(아니면 덮어쓴 점수를 읽는다.
        # copy_lag=2, n_sbuf=2에서 칩 출력 오차 24%로 확인).
        assert 0 <= copy_lag <= self.n_sbuf - 1, f"copy_lag must be <= n_sbuf - 1 = {self.n_sbuf - 1}"
        # [V | 1] 행 간격: 64 B(32 원소) 배수. moving 시작 주소가 64 B 정렬이 아니면 행렬곱이 느리다.
        self.vrow = _cdiv(dh + 1, 32) * 32

    def key_rows(self, kt):
        return self.kr_last if kt == self.nkt - 1 else self.P

    def gp_of(self, qbu):
        """query 블록 너비 qbu에서 GpSimd가 맡는 열 수(작은 블록은 넘기지 않는다). 512보다 좁은 unit은 너비에 비례해 줄인다
        (K2-T8: GpSimd exp는 명령당 고정 비용이 커서 384열 unit에 20열을 주면 GpSimd가 Tensor Engine보다 늦었다)."""
        if self.gp_cols <= 0 or qbu < 2 * self.STAT:
            return 0
        if qbu >= self.MOV:
            return self.gp_cols
        return max(1, (self.gp_cols * qbu + self.MOV // 2) // self.MOV)


class A2Unit:
    """(head, query 블록) 하나. q[:, q_off:q_off+qbu]가 이 블록의 query, o[:, o_off:o_off+qbu]에 출력이 온다."""

    def __init__(self, q, k, v, o, qbu, tag, q_off=0, o_off=0):
        self.q = q          # [dh, >=q_off+qbu] bf16 SBUF
        self.k = k          # [dh, >=tk] bf16 SBUF
        self.v = v          # [P, nkt, >=dh+1] bf16 SBUF, 열 dh는 1, 행 간격 64 B 배수
        self.o = o          # [dh, >=o_off+qbu] bf16 SBUF
        self.qbu = qbu
        self.tag = tag
        self.q_off = q_off
        self.o_off = o_off


class A2Plan:
    """프로그램 순서 계획(순수 파이썬, 추적 시점에 정해진다).

    slots[s] = (unit, key 타일). groups[g] = exp 그룹(연속 슬롯 목록, 크기 <= egroup, key 행 수와 query 너비가 같다).
    mm2[m] = (unit, i, t, c): c는 O_aug 누산 그룹 번호. mm2_slot[m] = 그 MM2를 낼 슬롯.
    oaug[c] = (unit, 블록, i, 첫 MM2 번호, 마지막 MM2 번호, 마지막 블록인가).
    """

    def __init__(self, units, s):
        self.slots = [(u, t) for u in range(len(units)) for t in range(s.nkt)]
        n = len(self.slots)
        self.n_slots = n
        self.unit_first = [u * s.nkt for u in range(len(units))]
        self.groups = []
        cur = []

        def gkey(si):
            u, t = self.slots[si]
            return (s.key_rows(t), units[u].qbu)

        for si in range(n):
            if cur and (len(cur) == s.egroup or gkey(cur[0]) != gkey(si)):
                self.groups.append(cur)
                cur = []
            cur.append(si)
        if cur:
            self.groups.append(cur)
        self.slot_group = [0] * n
        self.slot_pos = [0] * n
        for g, sl in enumerate(self.groups):
            for j, si in enumerate(sl):
                self.slot_group[si] = g
                self.slot_pos[si] = j
        self.group_end = {sl[-1]: g for g, sl in enumerate(self.groups)}

        # MM2 스트림: unit -> key 블록 -> i -> t
        self.mm2 = []
        self.oaug = []
        for u, un in enumerate(units):
            ns = _cdiv(un.qbu, s.STAT)
            blocks = [(t0, min(s.nkt, t0 + s.kblock)) for t0 in range(0, s.nkt, s.kblock)]
            for b, (t0, t1) in enumerate(blocks):
                for i in range(ns):
                    c = len(self.oaug)
                    first = len(self.mm2)
                    for t in range(t0, t1):
                        self.mm2.append((u, i, t, c))
                    self.oaug.append((u, b, i, first, len(self.mm2) - 1, b == len(blocks) - 1))
        # O_aug 자리: 같은 (unit, 블록)의 연속 그룹을 oaug_pack개씩 한 bank에 묶는다. 묶음 k가 bank k % n_oaug.
        # oaug_loc[c] = (bank, 칸), oaug_flush[c] = 그룹 c가 닫힌 뒤 비울 묶음(그룹 번호 목록) 또는 None
        self.oaug_loc = [None] * len(self.oaug)
        self.oaug_flush = [None] * len(self.oaug)
        packs = []
        for c, (u, b, i, _, _, _) in enumerate(self.oaug):
            if packs and len(packs[-1]) < s.oaug_pack and self.oaug[packs[-1][0]][:2] == (u, b):
                packs[-1].append(c)
            else:
                packs.append([c])
        for k, pk in enumerate(packs):
            for j, c in enumerate(pk):
                self.oaug_loc[c] = (k % s.n_oaug, j)
            self.oaug_flush[pk[-1]] = pk
        # 배정: 그 key 타일의 exp가 끝났을 슬롯 이후, 슬롯당 최대 mm2_cap개, 스트림 순서 유지.
        # 꼬리(MM1이 끝난 뒤)에서는 한도 없이 낸다.
        self.mm2_slot = []
        cur_s, cnt = 0, 0
        for (u, i, t, c) in self.mm2:
            si = self.unit_first[u] + t
            g = self.slot_group[si]
            e = self.groups[g][-1] + s.exp_lag
            if i == _cdiv(units[u].qbu, s.STAT) - 1 and s.gp_of(units[u].qbu) > 0:
                gc = min(len(self.groups) - 1, (g // s.gp_batch) * s.gp_batch + s.gp_batch - 1 + s.copy_lag)
                e = max(e, self.groups[gc][-1] + s.gp_lag)
            e = min(e, n)            # 꼬리 슬롯(n)에서는 모두 낼 수 있다
            sl = max(cur_s, e)
            if sl == cur_s and cnt >= s.mm2_cap and sl < n:
                sl += 1
            if sl != cur_s:
                cur_s, cnt = sl, 0
            cnt += 1
            self.mm2_slot.append(sl)
        self.n_emit = max([n] + [x + 1 for x in self.mm2_slot])
        self.slot_mm2 = [[] for _ in range(self.n_emit)]
        for m, sl in enumerate(self.mm2_slot):
            self.slot_mm2[sl].append(m)
        # 사용 기간: P^T 링(그룹 단위)과 unit별 마지막 사용 슬롯
        self.group_last_use = [0] * len(self.groups)
        self.unit_last_mm2 = [0] * len(units)
        for m, (u, i, t, c) in enumerate(self.mm2):
            g = self.slot_group[self.unit_first[u] + t]
            self.group_last_use[g] = max(self.group_last_use[g], self.mm2_slot[m])
            self.unit_last_mm2[u] = max(self.unit_last_mm2[u], self.mm2_slot[m])

    def ring_groups_needed(self):
        """P^T 링에 동시에 살아 있는 exp 그룹 수의 최대값(그룹은 끝 슬롯에 쓰이고 마지막 MM2 슬롯까지 산다)."""
        live = 0
        ends = sorted((sl[-1], self.group_last_use[g]) for g, sl in enumerate(self.groups))
        import heapq
        h = []
        for st, en in ends:
            while h and h[0] < st:
                heapq.heappop(h)
            heapq.heappush(h, en)
            live = max(live, len(h))
        return live


class A2Buffers:
    """핵심부의 PSUM·SBUF 작업 공간. 호출자가 만들어 넘긴다(융합 커널에서도 같은 방식)."""

    def __init__(self, s, n_pg, n_raw=2, gp_bias=None):
        P, dh = s.P, s.dh
        bank = nl.tile_size.psum_fmax * 4
        n_banks = nl.tile_size.psum_num_banks
        assert (dh + 1) * 4 <= bank
        addr = 0
        self.oaug = []
        for _ in range(s.n_oaug):
            self.oaug.append(nl.ndarray((P, s.oaug_pack, dh + 1), dtype=nl.float32, buffer=nl.psum,
                                        address=(0, addr)))
            addr += bank
        self.s_buf = []
        for _ in range(s.n_sbuf):
            self.s_buf.append(nl.ndarray((P, s.egroup, bank // 4), dtype=nl.float32, buffer=nl.psum,
                                         address=(0, addr)))
            addr += s.egroup * bank
        self.x_ps = []
        for _ in range(s.n_spare):
            self.x_ps.append(nl.ndarray((P, bank // 4), dtype=nl.float32, buffer=nl.psum, address=(0, addr)))
            addr += bank
        self.tr_ps = None
        if s.te_tr:
            self.tr_ps = nl.ndarray((P, s.qb), dtype=nl.bfloat16, buffer=nl.psum, address=(0, addr))
            addr += bank
        assert addr <= n_banks * bank, f"PSUM plan needs {addr // bank} banks"
        self.n_pg = n_pg
        self.p_ring = nl.ndarray((P, n_pg, s.egroup, s.qb), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.n_raw = n_raw
        self.o_raw = nl.ndarray((P, n_raw, s.nsub, dh + 1), dtype=nl.float32, buffer=nl.sbuf)
        # 부분 타일의 남는 행도 유한한 값이 되게 한 번 채운다(역수·곱을 unit당 한 명령으로 하기 위해)
        nisa.memset(dst=self.o_raw, value=1.0)
        self.recip = nl.ndarray((P, n_raw, s.nsub), dtype=nl.float32, buffer=nl.sbuf)
        self.o_n = nl.ndarray((P, n_raw, s.nsub, dh), dtype=nl.bfloat16, buffer=nl.sbuf)
        self.n_gpb = n_gpb = 2 * s.gp_batch
        gp = max(1, s.gp_cols)
        self.gp_sc = nl.ndarray((P, n_gpb, s.egroup, gp), dtype=nl.float32, buffer=nl.sbuf)
        self.gp_bias = gp_bias
        # 꼬리 unit의 출력 전치(Tensor Engine)에 쓰는 단위 행렬과, 일반 경로의 D 행렬 대각에 쓴다.
        idx = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[-1, P]], offset=0, channel_multiplier=1)
        self.ident = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=self.ident, data=idx, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)


def a2_sbuf_bytes(s, n_pg, n_raw, n_kv, n_qc, chunk_q, general, extra=0):
    """partition당 SBUF 사용량 추정(바이트). extra: 키 마스크 버퍼(a2_mask_bytes)."""
    P, dh = 128, s.dh
    b = (n_kv * (s.nkt * P * 2 + s.nkt * s.vrow * 2)     # K, [V|1]
         + 2 * n_qc * chunk_q * 2                       # Q, 출력 묶음
         + n_pg * s.egroup * s.qb * 2                   # P^T 링
         + n_raw * s.nsub * ((dh + 1) * 4 + 4 + dh * 2)  # O_raw, 역수, 정규화 출력
         + 2 * s.gp_batch * s.egroup * max(1, s.gp_cols) * 4   # GpSimd 입력
         + P * 4 + P * 2 + 64)                          # iota, 단위 행렬
    if general:
        b += 3 * s.qb * 2 + P * 2 + 4 * (_cdiv(s.tk, 512) + 4)
    return b + extra


def a2_mask_bytes(n_samples, n_tail, nk_reg, nq_reg, general):
    """키 마스크 버퍼의 partition당 SBUF 바이트. nk_reg = 꼬리 타일의 key 수, nq_reg = 일반 경로 행 마스크의 key 수."""
    P = 128
    b = P * 4 + P * 2 + n_samples * n_tail * 4          # 마스크 행(fp32, bf16, 전치 전 [타일, 128]), 분모 열 mcol
    if general:
        b += n_samples * nk_reg * (4 + 2)               # 오프셋 stationary -m(fp32로 싣고 bf16으로)
        b += n_samples * nq_reg * (4 + 2) + P * 2       # q-major 점수에 더할 행(fp32 -> bf16), ones 행
    return b


def attention2_pipeline(units, s, bufs, plan, scale, score_max, hooks=None, after_unit=None, q_offset=None,
                        on_group_done=None, tail_te=True, direct_norm=True, tr_defer=3, norm_gp=0, exp_bias=None):
    """SBUF에 올라 있는 unit들을 계산한다. 융합 커널이 직접 부를 수 있는 핵심부다.

    units: A2Unit 목록. plan: A2Plan(units, s). bufs: A2Buffers(s, n_pg >= plan.ring_groups_needed()).
    hooks: {슬롯: [함수]}. 그 슬롯의 MM1 앞에 프로그램 순서로 넣을 일(적재 등). 버퍼를 다시 쓰는 적재는 이전 사용자의
        마지막 사용 슬롯(plan.unit_last_mm2 등) 뒤에 넣어야 한다.
    after_unit(u): unit u의 출력 타일(un.o)이 다 쓰인 뒤에 넣을 일(HBM 저장 등).
    q_offset: 일반 경로(attention_fm과 같다). (neg, off_tiles): MM1 뒤 neg^T D 를 같은 PSUM에 누산해 query별 상수를 뺀다.
        세 번째 원소 neg_of(u, t, kr)가 있으면 그것이 None이 아닌 key 타일에서 neg 대신 쓴다(키 마스크 (나)).
    on_group_done(u, i, w, par): query 부분 타일 (u, i)의 O_raw가 완성된 직후(분모 내보내기 등).
    tail_te: 마지막 unit의 출력 전치를 Tensor Engine으로 한다(점수 bank 0을 쓴다).
    exp_bias: [P, 1] fp32 SBUF 타일(-C', 실행 중 값) 또는 None(score_max에서 만든 상수 -C'를 쓴다).
    PSUM 8 bank를 모두 쓰므로 호출하는 동안 다른 PSUM 텐서를 두면 안 된다.
    """
    P, MOV, STAT, dh = s.P, s.MOV, s.STAT, s.dh
    neg_c = -float(score_max)
    n_slots = plan.n_slots
    gb_ctr = [0]
    cur = [0]                 # 지금 내고 있는 슬롯
    deferred = {}             # 슬롯 -> [함수]: 정해진 슬롯의 MM1 앞에 낸다

    pend_tr = {}              # o_n 칸 -> (슬롯, 함수): 그 칸을 읽는 미룬 전치

    def later(fn, k):
        deferred.setdefault(cur[0] + k, []).append(fn)

    def claim_on(par):
        # o_n[par]를 다시 쓰기 전에, 그 칸을 읽는 미룬 전치가 아직 안 나갔으면 지금 낸다. 프로그램 순서가 곧 의미라
        # 미룬 읽기가 다음 쓰기 뒤로 가면 덮어쓴 값을 읽는다(시뮬레이터에서 Tk=300, tr_defer=8로 오차 60%를 냈다).
        if par in pend_tr:
            k, fn = pend_tr.pop(par)
            lst = deferred.get(k, [])
            if fn in lst:
                lst.remove(fn)
                fn()

    def mm1(si):
        u, t = plan.slots[si]
        un = units[u]
        kr = s.key_rows(t)
        g = plan.slot_group[si]
        ps = bufs.s_buf[g % s.n_sbuf]
        j = plan.slot_pos[si]
        w = un.qbu
        # 기본값(None)은 같은 PSUM을 다시 쓰면 누산으로 추론하므로 명시한다
        nisa.nc_matmul(dst=ps[0:kr, j, 0:w], stationary=un.k[0:dh, t * P:t * P + kr],
                       moving=un.q[0:dh, un.q_off:un.q_off + w], accumulate=False)
        if q_offset is not None:
            neg, off_tiles = q_offset[0], q_offset[1]
            kp = neg.shape[0]
            stat = neg[0:kp, 0:kr]
            if len(q_offset) > 2:
                # 키 마스크 (나): 꼬리 타일은 key별 stationary(-m)를 써서 채운 키에는 오프셋을 빼지 않는다
                alt = q_offset[2](u, t, kr)
                if alt is not None:
                    stat = alt
            nisa.nc_matmul(dst=ps[0:kr, j, 0:w], stationary=stat, moving=off_tiles(u)[0:kp, 0:w], accumulate=True)

    def group_geom(g):
        sl = plan.groups[g]
        u, t = plan.slots[sl[0]]
        w = units[u].qbu
        gp = s.gp_of(w)
        return s.key_rows(t), len(sl), w, gp, w - gp

    def exp_group(g):
        kr, n, w, gp, wa = group_geom(g)
        ps = bufs.s_buf[g % s.n_sbuf]
        nisa.activation(dst=bufs.p_ring[0:kr, g % bufs.n_pg, 0:n, 0:wa], op=nl.exp, data=ps[0:kr, 0:n, 0:wa],
                        scale=float(scale), bias=neg_c if exp_bias is None else exp_bias[0:kr, 0:1])

    gp_pending = []

    def gp_exp(gs):
        # gs: 같은 모양의 연속 그룹들(p_ring, gp_sc 칸이 이어져 있다)
        kr, n, w, gp, wa = group_geom(gs[0])
        r0, b0, nb = gs[0] % bufs.n_pg, gs[0] % bufs.n_gpb, len(gs)
        nisa.activation(dst=bufs.p_ring[0:kr, r0:r0 + nb, 0:n, wa:w], op=nl.exp,
                        data=bufs.gp_sc[0:kr, b0:b0 + nb, 0:n, 0:gp], scale=float(scale),
                        bias=bufs.gp_bias[0:kr, 0:1], engine=nisa.engine.gpsimd)

    def gp_flush():
        if not gp_pending:
            return
        geo = [group_geom(x) for x in gp_pending]
        same = all(x == geo[0] for x in geo)
        contig = (gp_pending[0] % bufs.n_pg + len(gp_pending) <= bufs.n_pg
                  and gp_pending[0] % bufs.n_gpb + len(gp_pending) <= bufs.n_gpb)
        if same and contig:
            gp_exp(list(gp_pending))
        else:
            for x in gp_pending:
                gp_exp([x])
        gp_pending.clear()

    def gp_group(g, last=False):
        # GpSimd 몫: VectorE가 PSUM에서 fp32로 꺼낸다(exp(g)보다 copy_lag 그룹 늦게). GpSimd exp는 gp_batch 그룹씩.
        kr, n, w, gp, wa = group_geom(g)
        if gp > 0:
            ps = bufs.s_buf[g % s.n_sbuf]
            gb = g % bufs.n_gpb
            nisa.tensor_copy(dst=bufs.gp_sc[0:kr, gb, 0:n, 0:gp], src=ps[0:kr, 0:n, wa:w], engine=nisa.engine.vector)
            gp_pending.append(g)
        if g % s.gp_batch == s.gp_batch - 1 or last:
            gp_flush()

    def mm2(m):
        u, i, t, c = plan.mm2[m]
        un = units[u]
        si = plan.unit_first[u] + t
        g = plan.slot_group[si]
        j = plan.slot_pos[si]
        kr = s.key_rows(t)
        w = min(STAT, un.qbu - i * STAT)
        first = plan.oaug[c][3] == m
        bk, sl_ = plan.oaug_loc[c]
        nisa.nc_matmul(dst=bufs.oaug[bk][0:w, sl_, 0:dh + 1],
                       stationary=bufs.p_ring[0:kr, g % bufs.n_pg, j, i * STAT:i * STAT + w],
                       moving=un.v[0:kr, t, 0:dh + 1], accumulate=not first)

    def unit_out(u):
        un = units[u]
        par = u % bufs.n_raw
        ns = _cdiv(un.qbu, STAT)
        nb = un.qbu // STAT
        if s.te_tr and not (u == len(units) - 1):
            # Tensor Engine 전치(bf16 PSUM) -> VectorE 복사(bf16, PSUM 읽기 2배 모드). 정규화가 끝날 즈음까지 몇 슬롯 미룬다
            # (Tensor Engine 큐가 VectorE를 기다리며 서지 않게).
            def tr(u=u, un=un, par=par, ns=ns):
                for i in range(ns):
                    w = min(STAT, un.qbu - i * STAT)
                    nisa.nc_transpose(dst=bufs.tr_ps[0:dh, i * STAT:i * STAT + w], data=bufs.o_n[0:w, par, i, 0:dh],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=un.o[0:dh, un.o_off:un.o_off + un.qbu], src=bufs.tr_ps[0:dh, 0:un.qbu],
                                 engine=nisa.engine.vector)
                if after_unit is not None:
                    after_unit(u)
                pend_tr.pop(par, None)
            later(tr, tr_defer)
            pend_tr[par] = (cur[0] + tr_defer, tr)
            return
        if u == len(units) - 1 and tail_te:
            # 마지막 unit: 점수 bank가 비었으므로 Tensor Engine(단위 행렬)으로 전치한다. DMA 전치는 지연이 길어 꼬리를 늘린다.
            tp = bufs.s_buf[0]
            for i in range(ns):
                w = min(STAT, un.qbu - i * STAT)
                nisa.nc_matmul(dst=tp[0:dh, 0, i * STAT:i * STAT + w], stationary=bufs.o_n[0:w, par, i, 0:dh],
                               moving=bufs.ident[0:w, 0:w], accumulate=False)
            nisa.tensor_copy(dst=un.o[0:dh, un.o_off:un.o_off + un.qbu], src=tp[0:dh, 0, 0:un.qbu],
                             engine=nisa.engine.vector)
            if after_unit is not None:
                after_unit(u)
            return
        if nb > 0:
            ocols = un.o.shape[1]
            nisa.dma_transpose(dst=un.o.ap(pattern=[[ocols, dh], [STAT, nb], [1, STAT]], offset=un.o_off),
                               src=bufs.o_n[0:STAT, par, 0:nb, 0:dh])
        if ns > nb:
            w = un.qbu - nb * STAT
            nisa.dma_transpose(dst=un.o[0:dh, un.o_off + nb * STAT:un.o_off + un.qbu],
                               src=bufs.o_n[0:w, par, nb, 0:dh])
        if after_unit is not None:
            after_unit(u)

    def evac(c):
        pk = plan.oaug_flush[c]
        if pk is None:
            return
        if len(pk) > 1:
            evac_pack(pk)
            return
        u, b, i, _, _, last = plan.oaug[c]
        un = units[u]
        par = u % bufs.n_raw
        w = min(STAT, un.qbu - i * STAT)
        ns = _cdiv(un.qbu, STAT)
        bk, sl_ = plan.oaug_loc[c]
        acc = bufs.oaug[bk][:, sl_, :]
        if b == 0 and last and direct_norm and s.oaug_pack == 1:
            # key 블록이 하나뿐이면 PSUM에서 바로 정규화한다(fp32로 SBUF에 꺼내는 복사가 없다). 분모 열의 역수 -> 곱해서 bf16.
            # 크로스 어텐션(key 4타일)에서 VectorE가 묶는 엔진이라 unit당 명령 수가 곧 시간이다.
            claim_on(par)
            nisa.reciprocal(dst=bufs.recip[0:w, par, i:i + 1], data=acc[0:w, dh:dh + 1])
            nisa.tensor_scalar(dst=bufs.o_n[0:w, par, i, :], data=acc[0:w, 0:dh], op0=nl.multiply,
                               operand0=bufs.recip[0:w, par, i:i + 1], engine=nisa.engine.vector)
            if on_group_done is not None:
                nisa.tensor_copy(dst=bufs.o_raw[0:w, par, i, dh:dh + 1], src=acc[0:w, dh:dh + 1],
                                 engine=nisa.engine.vector)
                on_group_done(u, i, w, par)
            if i == ns - 1:
                unit_out(u)
            return
        if b == 0:
            nisa.tensor_copy(dst=bufs.o_raw[0:w, par, i, :], src=acc[0:w, 0:dh + 1], engine=nisa.engine.vector)
        else:
            nisa.tensor_tensor(dst=bufs.o_raw[0:w, par, i, :], data1=bufs.o_raw[0:w, par, i, :],
                               data2=acc[0:w, 0:dh + 1], op=nl.add, engine=nisa.engine.vector)
        if not last:
            return
        if on_group_done is not None:
            on_group_done(u, i, w, par)
        if i != ns - 1:
            return
        unit_norm(u)

    def unit_norm(u):
        # unit의 모든 query 부분 타일이 끝났다: 분모 역수 한 명령, 곱(역수를 dh 축으로 늘려 읽는다) 한 명령 -> bf16 [query, dh].
        # 부분 타일별로 하면 VectorE 명령 고정 비용(약 0.16-0.29 us)이 4배라 key가 짧을 때 VectorE가 묶는다.
        un = units[u]
        par = u % bufs.n_raw
        ns = _cdiv(un.qbu, STAT)
        nr, nsb = bufs.n_raw, s.nsub
        claim_on(par)
        nisa.reciprocal(dst=bufs.recip[0:P, par, 0:ns], data=bufs.o_raw[0:P, par, 0:ns, dh])
        # 뒤 norm_gp개 부분 타일의 곱은 GpSimd가 맡을 수 있다(짧은 key에서 VectorE가 묶고 GpSimd는 논다)
        ng = min(norm_gp, ns - 1) if ns > 1 else 0
        nv = ns - ng
        nisa.tensor_tensor(dst=bufs.o_n[0:P, par, 0:nv, 0:dh], data1=bufs.o_raw[0:P, par, 0:nv, 0:dh],
                           data2=bufs.recip.ap(pattern=[[nr * nsb, P], [1, nv], [0, dh]], offset=par * nsb),
                           op=nl.multiply, engine=nisa.engine.vector)
        if ng > 0:
            nisa.tensor_tensor(dst=bufs.o_n[0:P, par, nv:ns, 0:dh], data1=bufs.o_raw[0:P, par, nv:ns, 0:dh],
                               data2=bufs.recip.ap(pattern=[[nr * nsb, P], [1, ng], [0, dh]], offset=par * nsb + nv),
                               op=nl.multiply, engine=nisa.engine.gpsimd)
        unit_out(u)

    def evac_pack(pk):
        # 한 bank에 묶인 연속 그룹(같은 unit, 같은 key 블록, i가 이어진다)을 VectorE 한 명령으로 비운다.
        # 부분 타일의 남는 행(쓰지 않은 PSUM)도 함께 옮기지만 출력에는 [0:w] 행만 쓰인다.
        u, b, i0, _, _, last = plan.oaug[pk[0]]
        i1 = plan.oaug[pk[-1]][2]
        un = units[u]
        par = u % bufs.n_raw
        ns = _cdiv(un.qbu, STAT)
        bk, s0 = plan.oaug_loc[pk[0]]
        n = len(pk)
        wmax = min(STAT, un.qbu - i0 * STAT)
        src = bufs.oaug[bk][0:wmax, s0:s0 + n, 0:dh + 1]
        dst = bufs.o_raw[0:wmax, par, i0:i1 + 1, :]
        if b == 0:
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)
        else:
            nisa.tensor_tensor(dst=dst, data1=dst, data2=src, op=nl.add, engine=nisa.engine.vector)
        if not last:
            return
        if on_group_done is not None:
            for c in pk:
                i = plan.oaug[c][2]
                on_group_done(u, i, min(STAT, un.qbu - i * STAT), par)
        if i1 == ns - 1:
            unit_norm(u)

    last_of = {}
    for c, (_, _, _, _, lastm, _) in enumerate(plan.oaug):
        last_of[lastm] = c

    with nl.no_reorder():
        for sl in range(plan.n_emit):
            cur[0] = sl
            for fn in (hooks or {}).get(sl, ()):
                fn()
            for fn in deferred.pop(sl, ()):
                fn()
            if sl < n_slots:
                mm1(sl)
                if sl in plan.group_end:
                    g = plan.group_end[sl]
                    exp_group(g)
                    ng = len(plan.groups)
                    if g - s.copy_lag >= 0:
                        gp_group(g - s.copy_lag, last=(g - s.copy_lag == ng - 1))
                    if g == ng - 1:
                        for g2 in range(max(0, g - s.copy_lag + 1), g + 1):
                            gp_group(g2, last=(g2 == ng - 1))
            for m in plan.slot_mm2[sl]:
                mm2(m)
                if m in last_of:
                    evac(last_of[m])
        while deferred:                 # 남은 미룬 일(꼬리)
            k = min(deferred)
            cur[0] = k
            for fn in deferred.pop(k):
                fn()


@nki.jit
def attention2_fm(q_T, k_T, v, heads, score_max=None, softmax_scale=None, v_layout="token", q_block=512,
                  check=False, seg_tiles=4096, kblock=None, gp_cols=None, egroup=None, exp_lag=4, gp_lag=4, mm2_cap=4,
                  n_kv=None, chunk_q=None, kv_chunk=8, n_pg=None, copy_lag=1, gp_batch=2, kv_first=2,
                  seg_barrier=False, v_dma0="act", tail_te=True, k_first=True, direct_norm=True, oaug_pack=None,
                  te_tr=None, tr_defer=8, n_oaug=None, norm_gp=0, key_mask=None, mask_tail=None, mask_lead=6,
                  score_bias=None, check_over=False, q_balance=True):
    """attention_fm의 대체. 인자와 의미는 attention_fm과 같다(모듈 설명 참고). 반환 o_T [G*dh, Tq] bf16,
    check=True면 (o_T, den), den [G, Tq] fp32 = query별 분모 sum_k exp(scale*s - C')(빠른 경로) 또는
    sum_k exp(scale*s - m_q')(일반 경로, m_q'는 query별 최대값을 bf16으로 올린 값).

    score_max: 빠른 경로의 exp 오프셋 C(커널은 ln2 배수로 올린 C'를 쓴다). None이면 일반 경로(query별 정확한 최대값).
        이름과 달리 점수 상한일 필요가 없다. 약속: 모든 query에서 log 분모 = log sum_k exp(scale*s - C') >= -60이고
        scale*s - C' <= U = a2_window_limit(Tk, |v|max)(약 88.72 - ln Tk - ln |v|max). 모듈 끝 "빠른 경로의 약속" 참고.
    q_balance: Tq가 q_block의 배수가 아니면 unit 수는 그대로 두고 query 128개 묶음을 unit에 고르게 나눈다(4224 = 6 x 512 +
        3 x 384, 예전에는 8 x 512 + 128). 끄면 예전처럼 q_block씩 자르고 나머지가 꼬리 unit이 된다. kblock(None)은 key 타일
        수가 목표의 배수에서 조금 넘칠 때(나머지 < 목표/2) 블록을 고르게 나눈다(33타일 = 17 + 16). 둘 다 K2-T8.
    check_over: check=True(빠른 경로, 컴파일 시점 score_max)와 같이 켜면 (o_T, den, over)를 낸다. over [G, Tq] fp32 =
        query별 scale*(최대 점수) - C'(위쪽 초과). 일반 경로의 q-major 최대값 계산을 빌려 쓰므로 그만큼 느리다(감시용).
        채운 키(k = 0)의 점수 0도 최대값에 들어간다(C' > 0이면 초과의 최댓값에는 영향이 없다). 끄면 명령열이 예전과 같다.
    seg_tiles: 코어당 key 타일 슬롯이 이보다 많으면 head 구간으로 나눠 구간 사이에 물리 코어 장벽을 둔다. None이면 나누지 않는다.
    kblock: MM2를 i 우선으로 도는 key 블록 크기(key 타일 수). P^T 링 크기가 약 1.5*kblock 타일이다. None이면 목표(빠른 16,
        일반 32). key 타일 수를 목표로 나눈 나머지가 0이 아니고 목표의 절반보다 작으면 블록 수를 몫으로 두고 고르게 키운다.
    gp_cols: query 512개 중 GpSimd가 exp를 맡는 열 수(0이면 끈다).
    egroup: exp 한 명령이 덮는 key 타일 수(None이면 빠른 경로 3, 일반 경로 2).
    exp_lag, gp_lag, mm2_cap: MM2 배정(A2Plan). n_kv: K/V 버퍼 벌 수(None이면 자동: 2 또는 3, 코어가 구간에서 도는 head
        수를 넘지 않게 자르고, 돌려 쓸 수 없으면 늘린다).
    chunk_q: Q·출력을 한 번에 옮기는 query 수(같은 head의 연속 unit 묶음). None이면 2048부터 SBUF에 들어갈 때까지 반씩
        줄인다(들어가는 구성은 2048 그대로). kv_chunk: 첫 head의 K/V를 나눠 싣는 타일 수.
    n_pg: P^T 링 그룹 수(None이면 계획에서 필요한 만큼).

    큰 길이(Tq = Tk >= 16384, MOSS 2048^2)는 head 묶음으로 나눠 부른다(호출당 head 8개 이하). 이 커널은 명령을 모두 펼쳐
    내므로 컴파일 메모리가 코어당 슬롯 수(head x query unit x key 타일 / 2)에 비례한다. 칩 인스턴스 호스트에서 잰 컴파일
    (neuronx-cc 최대 RSS, 시간, 다른 작업과 CPU를 같이 쓰는 중):
        N       head  경로·마스크 꼬리          최대 RSS  시간
        20480   4     빠른 / 빠른 4096          16 / 16 GB  3.5 / 5.3분
        20480   4     일반 / 일반 4096          20 / 22 GB  7.4 / 4.7분
        20480   8     빠른 / 빠른 4096          33 / 32 GB  15 / 8.7분
        20480   8     일반 4096                 45 GB       11.4분
        20480   24    빠른                      84 GB 넘음  24분에 멈춤(못 끝냄)
        16512   4     빠른 / 빠른 128 / 일반 128  7 / 7 / 10 GB  5 / 4 / 5.6분
        16512   8     빠른 128 / 일반 128       14 / 20 GB  3.3 / 4.9분
        16384   4     빠른                      12 GB       6.6분
        8192    24    빠른                      19 GB       5.6분
    나눠 부른 결과는 한 번에 부른 것과 같다: unit의 계산은 코어·구간과 무관하다(칩: N 20480 head 8 한 번과 head 4 두 번이
    바이트까지 같다. K1이 N 4224에서 head 3·6 묶음의 끝 결과가 한 번에 부른 경로와 바이트까지 같음을 확인했다). q·k는
    head 행 구간이라 뷰로 넘겨도 복사가 없고, v(토큰 우선)의 열 구간 뷰는 호출마다 약 0.077 ms가 더 든다(K1 칩 측정).
    시간은 head 수에 비례한다(N 20480 head 8 = head 4의 2.0005배). 모듈 설명 "긴 시퀀스" 참고.

    키 마스크(모듈 끝 "키 마스크" 참고):
    key_mask: HBM [B, Tk] fp32(1 유효, 0 채움) 또는 None(마스크 없음: 마스크 이전과 같은 명령열). 실행 중 입력이라 유효
        길이가 바뀌어도 다시 컴파일하지 않는다. G = B x head이고 head g는 샘플 g // (G // B)의 마스크를 쓴다.
        꼬리 구간 [Tk - mask_tail, Tk) 밖의 마스크 값은 읽지 않는다(유효로 본다). 마스크를 만드는 쪽이
        mask[:, :Tk - mask_tail]이 모두 1임을 보장한다. 값은 0과 1만 쓴다(그 밖의 값은 정의되지 않는다: 분모 열에 그대로
        들어가 부분 가중 키가 된다). 샘플마다 유효 키가 하나 이상 있어야 한다.
        계약: 마스크가 0인 키의 k_T 열과 v 행은 호출자(k·v를 만드는 쪽)가 정확히 0으로 둔다. 이 커널은 K·V 값을 고치지
        않고 분모 열만 마스크로 바꾼다. 계약이 깨지면(채운 k·v가 0이 아니면) 그 키가 분자에 들어가 결과가 틀린다.
    mask_tail: 마스크가 걸릴 수 있는 꼬리 key 수(컴파일 시점 값, None이면 Tk). 이 구간에 걸치는 key 타일만 처리한다.
    mask_lead: 샘플이 여럿일 때 분모 열을 바꾸는 일을 꼬리 타일을 읽는 첫 MM2보다 몇 슬롯 앞에 낼지.

    exp 오프셋(K2-T3):
    score_bias: HBM [1] fp32 = -C'(a2_score_bias(C)) 또는 None. 주면 빠른 경로의 exp 오프셋을 실행 중 값으로 쓴다. 블록마다
        C가 달라도 컴파일된 커널 하나를 같이 쓴다(cross_half_fm의 score_bias와 같은 방식). 빠른·일반 경로의 구분은 그대로
        컴파일 시점이다: score_bias는 score_max가 None이 아닐 때만 받고, 그때 score_max의 값은 쓰지 않는다(경로 표시일 뿐.
        캐시를 나누지 않으려면 같은 값, 예를 들어 0.0을 넘긴다). C'가 같으면 컴파일 시점 상수 판과 출력이 비트까지 같다.
        비용: Scalar Engine exp가 [P,1] 타일 bias를 읽으면 명령마다 더 든다(이 커널의 빠른 경로에서 +7.8~9.4 %).
        그래서 기본은 컴파일 시점 상수(score_bias=None)다. 모듈 끝 "exp 오프셋" 참고.
    """
    GD, Tq = q_T.shape
    GD_k, Tk = k_T.shape
    G = heads
    assert GD % G == 0 and GD_k == GD, "q_T/k_T rows must be heads*head_dim"
    dh = GD // G
    assert dh <= nl.tile_size.pmax, "head_dim > 128 needs a split contraction (not implemented)"
    if v_layout == "token":
        assert tuple(v.shape) == (Tk, GD), "v must be [Tk, heads*head_dim] for v_layout='token'"
    else:
        assert tuple(v.shape) == (GD, Tk), "v must be [heads*head_dim, Tk] for v_layout='feature'"
    general = score_max is None
    scale = 1.0 / math.sqrt(dh) if softmax_scale is None else float(softmax_scale)
    runtime_bias = score_bias is not None
    if check_over:
        assert check and not general and not runtime_bias, \
            "check_over needs check=True on the fast path with a compile-time score_max"
    # query별 최대값(q-major 점수)을 구하는가: 일반 경로(오프셋으로 쓴다) 또는 check_over(위쪽 초과를 내보낸다)
    qmax = general or check_over
    if runtime_bias:
        assert not general, "score_bias needs the fast path (score_max not None; its value is then unused)"
        assert tuple(score_bias.shape) == (1,), "score_bias must be [1] fp32 (-C')"
    if not general:
        # attention_fm과 같은 올림: 점수 0인 key의 확률 exp(-C')가 2의 거듭제곱이라 bf16 반올림 오차가 없다.
        score_max = math.ceil(float(score_max) / LN2) * LN2
    nkt_ = _cdiv(Tk, 128)
    if kblock is None:
        # 일반 경로는 VectorE가 query별 최대값으로 바빠 O_aug 비우기·더하기를 줄인다(블록이 길면 unit당 비우기가 적다)
        # 목표 크기(빠른 16, 일반 32). 나머지가 작으면(0 < 나머지 < 목표/2) 블록 수를 몫으로 두고 key 타일을 고르게
        # 나눈다(K2-T8). 33타일이 16+16+1이면 unit마다 key 블록이 하나 더 생겨 O_aug 비우기·더하기가 늘었다(N 4224에서
        # VectorE 더하기 2배). 이제 17+16. 나머지가 크면 예전 그대로다: 40타일(N 5120)은 16+16+8이 20+20보다 0.9% 빨랐다.
        kb_target = 32 if general else 16
        kb_rem = nkt_ % kb_target
        kblock = kb_target
        if nkt_ > kb_target and 0 < kb_rem < kb_target // 2:
            kblock = _cdiv(nkt_, nkt_ // kb_target)
    short = min(kblock, nkt_) < 8
    if te_tr is None:
        te_tr = short
    if oaug_pack is None:
        # key가 짧으면 VectorE가 묶는다: 그룹 둘을 한 bank에 묶어 비우기 명령 수를 반으로
        oaug_pack = 2 if short else 1
    # key 블록이 짧으면(크로스 어텐션 등) O_aug 그룹 하나가 금방 닫혀 bank 2개로는 VectorE가 비울 틈이 없다.
    # 묶음(그룹 2개)이 bank 하나이므로 bank 3개면 비울 틈이 묶음 둘이다.
    if n_oaug is None:
        n_oaug = (3 if oaug_pack >= 2 else 4) if short else 2
    if gp_cols is None:
        # key가 짧으면 GpSimd 몫을 꺼내는 VectorE 복사가 VectorE(묶는 엔진)를 더 무겁게 한다. 일반 경로는 Tensor Engine이
        # 묶고(오프셋 행렬곱) VectorE가 query별 최대값으로 바쁘므로 역시 끈다(켜면 head 16개 4096^2에서 2.158 대 1.904 ms).
        gp_cols = 0 if (short or general) else 20
    if egroup is None:
        # 3 tile 그룹(bank 3개 x 2벌)보다 2 tile 그룹(bank 2개 x 3벌)이 빨랐다(0.9356 대 1.110 ms, head 16개 4096^2):
        # 점수 버퍼가 3벌이면 Tensor Engine이 exp 그룹 둘만큼 앞서 갈 수 있어 두 엔진이 서로를 덜 기다린다.
        egroup = 1 if (qmax and short) else 2

    masked = key_mask is not None
    if masked:
        m_B, m_tk = key_mask.shape
        assert m_tk == Tk and G % m_B == 0, "key_mask must be [B, Tk] with heads = B x heads_per_sample"
        m_hs = G // m_B                                   # 샘플당 head 수
        m_len = Tk if mask_tail is None else int(mask_tail)
        assert 0 < m_len <= Tk, "mask_tail must be in (0, Tk]"
        m_ts = Tk - m_len                                 # 꼬리 시작 key
        m_t0 = m_ts // nl.tile_size.pmax                  # 첫 꼬리 key 타일
        m_km0 = m_t0 * nl.tile_size.pmax                  # 꼬리 타일 첫 key
        m_nt = nkt_ - m_t0                                # 샘플당 꼬리 타일 수
        m_nk = Tk - m_km0                                 # 꼬리 타일의 key 수
        assert m_nt <= nl.tile_size.pmax, "mask_tail spans > 128 key tiles (one transpose block per sample)"
        # 일반 경로: 꼬리에 걸치는 첫 q-major 점수 묶음(MOV key)의 첫 key와 그 뒤 key 수
        m_cq0 = (m_ts // nl.tile_size.gemm_moving_fmax) * nl.tile_size.gemm_moving_fmax
        m_nq = Tk - m_cq0

    qb = min(q_block, _cdiv(Tq, 128) * 128)
    s = A2Shape(dh, Tk, qb, egroup=egroup, n_oaug=n_oaug, kblock=kblock, gp_cols=gp_cols, exp_lag=exp_lag,
                gp_lag=gp_lag, mm2_cap=mm2_cap, n_spare=2 if qmax else 0, copy_lag=copy_lag,
                gp_batch=gp_batch, oaug_pack=oaug_pack, te_tr=te_tr)
    P, nkt = s.P, s.nkt
    MOV = s.MOV

    o_T = nl.ndarray((GD, Tq), dtype=q_T.dtype, buffer=nl.shared_hbm)
    dma_kw = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    nqb = _cdiv(Tq, qb)
    # query unit의 시작과 너비. Tq가 qb의 배수가 아니면 unit 수(nqb)는 그대로 두고 query 128개 묶음을 unit에 고르게 나눈다
    # (K2-T8. 4224 = 6 x 512 + 3 x 384, 예전에는 8 x 512 + 128). 좁은 꼬리 unit은 Scalar Engine exp와 GpSimd exp의
    # 명령당 고정 비용 때문에 Tensor Engine보다 늦다(128열 unit은 GpSimd 몫도 없다). 384열 unit은 세 엔진이 맞는다.
    q_starts = [b * qb for b in range(nqb)]
    q_widths = [min(qb, Tq - x) for x in q_starts]
    P_ = nl.tile_size.pmax
    if q_balance and nqb >= 2 and Tq % qb != 0 and qb % P_ == 0:
        n_sub = _cdiv(Tq, P_)
        per, extra = divmod(n_sub, nqb)
        counts = [per + 1] * extra + [per] * (nqb - extra)
        assert max(counts) * P_ <= qb and sum(counts) == n_sub
        q_starts = [sum(counts[:b]) * P_ for b in range(nqb)]
        q_widths = [min(c * P_, Tq - x) for c, x in zip(counts, q_starts)]
        assert q_starts[-1] + q_widths[-1] == Tq and min(q_widths) >= 1
    n_prog = nl.num_programs()
    pid = nl.program_id(0)
    if check:
        den = nl.ndarray((G, Tq), dtype=nl.float32, buffer=nl.shared_hbm)
    if check_over:
        over = nl.ndarray((G, Tq), dtype=nl.float32, buffer=nl.shared_hbm)

    def dma(dst, src):
        nisa.dma_copy(dst=dst, src=src, **dma_kw)

    def prep_mask(bufs):
        """키 마스크 준비(구간마다 한 번, 파이프라인 앞). 반환 dict: "mcol"(분모 열), 일반 경로면 "negm", "ones1", "mrowq".

        마스크 행을 [꼬리 타일, 128 key]로 촘촘히 실은 뒤(꼬리 밖은 1로 둔다) Tensor Engine으로 전치해 key가 partition인
        열 mcol [128, 샘플 x 꼬리 타일]을 만든다(4바이트 원소를 흩어 읽는 DMA는 큐를 오래 막는다). 전치는 점수 bank 0을 잠깐
        쓴다. 첫 MM1보다 프로그램 순서가 앞이고 같은 텐서라 컴파일러가 순서를 지킨다. 마스크 DMA는 소프트웨어 DGE 큐로
        내서 Sync 큐의 첫 K/Q 적재 앞에 서지 않게 한다.
        """
        def mdma(dst, src):
            nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)

        out = {}
        ncol = m_B * m_nt
        per = max(1, P // m_nt)                            # 전치 한 번에 넣는 샘플 수
        f0, f1 = m_ts - m_km0, Tk - m_km0                  # 꼬리 구간의 꼬리 타일 안 위치
        mcol = nl.ndarray((P, ncol, 1), dtype=nl.float32, buffer=nl.sbuf)
        for b0 in range(0, m_B, per):
            b1 = min(m_B, b0 + per)
            nr = (b1 - b0) * m_nt
            rows = nl.ndarray((nr, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=rows, value=1.0)
            for b in range(b0, b1):
                rb = (b - b0) * m_nt
                a = f0
                while a < f1:                              # 행 조각: 첫 행의 뒤쪽, 꽉 찬 행들, 마지막 행의 앞쪽
                    r, c = a // P, a % P
                    if c == 0 and f1 - a >= P:
                        nf = (f1 - a) // P
                        mdma(rows[rb + r:rb + r + nf, 0:P],
                             key_mask.ap(pattern=[[P, nf], [1, P]], offset=b * Tk + m_km0 + a))
                        a += nf * P
                    else:
                        e = min(f1, (r + 1) * P)
                        mdma(rows[rb + r:rb + r + 1, c:c + e - a], key_mask[b:b + 1, m_km0 + a:m_km0 + e])
                        a = e
            rows_bf = nl.ndarray((nr, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rows_bf, src=rows, engine=nisa.engine.vector)      # 0/1은 bf16에서 정확하다
            tp = bufs.s_buf[0][0:P, 0, 0:nr]
            nisa.nc_matmul(dst=tp, stationary=rows_bf[0:nr, 0:P], moving=bufs.ident[0:nr, 0:nr], accumulate=False)
            nisa.tensor_copy(dst=mcol.ap(pattern=[[ncol, P], [1, nr]], offset=b0 * m_nt), src=tp,
                             engine=nisa.engine.vector)
        out["mcol"] = mcol
        if general:
            # 오프셋 행렬곱의 꼬리 타일 stationary -m: key 축이 free라 partition 128개 모두에 같은 행이 필요하다
            # (HBM에서 partition 보폭 0으로 펼쳐 싣는다)
            mrowk = nl.ndarray((P, m_B * m_nk), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=mrowk, value=1.0)
            for b in range(m_B):
                mdma(mrowk[0:P, b * m_nk + f0:(b + 1) * m_nk],
                     key_mask.ap(pattern=[[0, P], [1, Tk - m_ts]], offset=b * Tk + m_ts))
            negm = nl.ndarray((P, m_B * m_nk), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=mrowk, op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)
            out["negm"] = negm
            # query별 최대값(q-major 점수)에서 채운 키를 뺀다: 꼬리에 걸치는 점수 묶음에 ones^T x [(m-1)*BIG] 를 누산
            ones1 = nl.ndarray((1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=ones1, value=1.0)
            rowq = nl.ndarray((1, m_B * m_nq), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=rowq, value=1.0)
            for b in range(m_B):
                mdma(rowq[0:1, b * m_nq + (m_ts - m_cq0):(b + 1) * m_nq], key_mask[b:b + 1, m_ts:Tk])
            mrowq = nl.ndarray((1, m_B * m_nq), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mrowq, data=rowq, op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                               operand1=MASK_BIG, engine=nisa.engine.vector)
            out["ones1"] = ones1
            out["mrowq"] = mrowq
        return out

    def run_heads(h_lo, h_hi):
        work = [(h, b) for h in range(h_lo, h_hi) for b in range(nqb)]
        lo = (len(work) * pid) // n_prog
        hi = (len(work) * (pid + 1)) // n_prog
        work = work[lo:hi]
        if len(work) == 0:
            return
        head_order = list(dict.fromkeys(h for h, _ in work))
        # Q·출력 묶음: 같은 head의 연속 unit, 최대 chunk_q개 query
        def make_chunks(cq):
            chunks = []       # (h, q_lo, q_hi, [unit 번호])
            for i, (h, b) in enumerate(work):
                q0 = q_starts[b]
                q1 = q0 + q_widths[b]
                if chunks and chunks[-1][0] == h and q1 - chunks[-1][1] <= max(cq, qb) and chunks[-1][2] == q0:
                    chunks[-1][2] = q1
                    chunks[-1][3].append(i)
                else:
                    chunks.append([h, q0, q1, [i]])
            return chunks

        n_qc = 2
        # 계획은 unit의 query 너비와 순서(work 순서, 묶음과 무관)만 보므로 버퍼 없이 먼저 세운다(실제 계획과 같다)
        pplan = A2Plan([A2Unit(None, None, None, None, q_widths[b], (h, b)) for (h, b) in work], s)
        nkv = n_kv if n_kv is not None else (2 if len(work) // max(1, len(head_order)) * nkt >= 24 else 3)
        if n_kv is None:
            # 코어가 이 구간에서 head 하나만 돌면 두 번째 벌은 쓰이지 않는다(K2-T6: N 20480, head 24는 구간마다 코어당
            # head 하나라 K/V 두 벌 184 KB가 SBUF를 넘었다). 벌 수를 head 수로 자른다(남는 벌은 쓰이지 않았다: 버퍼 번호가
            # head 순번 % 벌 수다). 코어당 head 수가 기본 벌 수 이상인 구성은 그대로다.
            nkv = min(nkv, len(head_order))
            # 기본 벌 수로 K/V 버퍼를 돌려 쓸 수 없으면(앞 head의 마지막 MM2가 다음 사용자의 첫 MM1 뒤에 온다) 늘린다.
            # head가 작고 많으면 생긴다(head 24, Tk <= 128에서 3벌이 "K/V buffer reuse" assert였다). 기본값이 맞는
            # 구성은 그대로다.
            f_h, l_h = {}, {}
            for u, (h, _) in enumerate(work):
                f = pplan.unit_first[u]
                f_h.setdefault(h, f)
                l_h[h] = max(l_h.get(h, 0), pplan.unit_last_mm2[u], f + nkt - 1)
            while nkv < len(head_order) and any(l_h[head_order[j - nkv]] + 1 > f_h[head_order[j]]
                                                for j in range(nkv, len(head_order))):
                nkv += 1
        need = pplan.ring_groups_needed()
        npg = n_pg if n_pg is not None else need
        npg = _cdiv(max(npg, 2), s.gp_batch) * s.gp_batch    # GpSimd 묶음이 링 경계를 넘지 않게
        n_raw = 2 if nkt > 4 else 3
        mb = a2_mask_bytes(m_B, m_nt, m_nk, m_nq, general) if masked else 0
        budget = sbuf_budget()
        # chunk_q None: 2048부터 반씩 줄여 SBUF에 들어가는 첫 값(K2-T6: N 20480 일반 경로 + 키 마스크 4096은 512).
        # 들어가는 구성은 예전 기본값 2048 그대로다.
        cq_try = [chunk_q] if chunk_q is not None else [A2_CHUNK_Q_MAX >> i for i in range(8)
                                                        if (A2_CHUNK_Q_MAX >> i) >= min(qb, A2_CHUNK_Q_MAX)]
        for cq in cq_try:
            chunks = make_chunks(cq)
            cmax = max(c[2] - c[1] for c in chunks)
            sb = a2_sbuf_bytes(s, npg, n_raw, nkv, n_qc, cmax, qmax, extra=mb)
            if sb <= budget:
                break
        assert sb <= budget, f"attention2 SBUF per partition ~{sb} B > {budget}; lower kblock, chunk_q or n_kv"

        q_sb = [nl.ndarray((dh, cmax), dtype=q_T.dtype, buffer=nl.sbuf) for _ in range(n_qc)]
        o_sb = [nl.ndarray((dh, cmax), dtype=q_T.dtype, buffer=nl.sbuf) for _ in range(n_qc)]
        k_sb = [nl.ndarray((dh, nkt * P), dtype=k_T.dtype, buffer=nl.sbuf) for _ in range(nkv)]
        v_sb = [nl.ndarray((P, nkt, s.vrow), dtype=k_T.dtype, buffer=nl.sbuf) for _ in range(nkv)]
        for b in range(nkv):
            nisa.memset(dst=v_sb[b][:, :, dh:dh + 1], value=1.0)

        units = []
        unit_chunk = {}
        for ci, (h, c0, c1, ids) in enumerate(chunks):
            for i in ids:
                hh, b = work[i]
                q0 = q_starts[b]
                qbu = q_widths[b]
                kv = head_order.index(h) % nkv
                units.append(A2Unit(q_sb[ci % n_qc], k_sb[kv], v_sb[kv], o_sb[ci % n_qc], qbu, (h, q0),
                                    q_off=q0 - c0, o_off=q0 - c0))
                unit_chunk[len(units) - 1] = ci
        plan = A2Plan(units, s)
        assert plan.ring_groups_needed() == need and plan.unit_first == pplan.unit_first
        gp_bias = None
        sb_tile = None
        if runtime_bias:
            # 실행 중 exp 오프셋 -C'를 partition마다 같은 값으로 싣는다(Scalar Engine exp와 GpSimd exp가 같이 쓴다).
            # 소프트웨어 DGE 큐로 내서 Sync 큐의 첫 K/Q 적재 앞에 서지 않게 한다.
            sb_tile = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sb_tile[0:P, 0:1], src=score_bias.ap(pattern=[[0, P], [1, 1]], offset=0),
                          dge_mode=nisa.dge_mode.swdge)
            if s.gp_cols > 0:
                gp_bias = sb_tile
        elif s.gp_cols > 0:
            gp_bias = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=gp_bias, value=0.0 if general else -float(score_max))
        bufs = A2Buffers(s, npg, n_raw=n_raw, gp_bias=gp_bias)
        mk = prep_mask(bufs) if masked else None

        hooks = {}

        def at(g, fn):
            hooks.setdefault(max(0, g), []).append(fn)

        chunk_starts = list(range(0, nkt, kv_chunk))
        # 첫 head: 첫 MM1까지의 지연을 줄이려고 앞 kv_first 타일을 따로, 나머지는 kv_chunk씩
        first_ranges = [(0, min(nkt, kv_first))] + [(c0, min(nkt, c0 + kv_chunk))
                                                     for c0 in range(min(nkt, kv_first), nkt, kv_chunk)]

        def dma_v(dst, src, first):
            # 첫 head의 V(행 256 B로 끊겨 느리다)는 Scalar Engine DGE 큐로 낸다: Sync 큐에서 K 뒤를 막지 않게.
            # 그때 Scalar Engine은 아직 exp가 없어 논다. 다음 head부터는 미리 싣으므로 Sync 큐에 둔다.
            if first and v_dma0 == "act":
                nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
            else:
                dma(dst, src)

        def load_kv(h, slot, cks=None, first=False, do_k=True, do_v=True):
            r0 = h * dh
            nfull = Tk // P
            for c0, c1 in (cks if cks is not None else [(c, min(nkt, c + kv_chunk)) for c in chunk_starts]):
                k1 = min(Tk, c1 * P)
                if do_k:
                    dma(k_sb[slot][0:dh, c0 * P:k1], k_T[r0:r0 + dh, c0 * P:k1])
                if not do_v:
                    continue
                if v_layout == "token":
                    f1 = min(c1, nfull)
                    if f1 > c0:
                        dma_v(v_sb[slot][0:P, c0:f1, 0:dh],
                              v.ap(pattern=[[GD, P], [P * GD, f1 - c0], [1, dh]], offset=c0 * P * GD + r0), first)
                    if c1 > nfull:
                        kr = Tk - nfull * P
                        dma_v(v_sb[slot][0:kr, nfull, 0:dh], v[nfull * P:Tk, r0:r0 + dh], first)
                else:
                    for kt in range(c0, c1):
                        kr = s.key_rows(kt)
                        nisa.dma_transpose(dst=v_sb[slot][0:kr, kt, 0:dh], src=v[r0:r0 + dh, kt * P:kt * P + kr])

        def load_q(ci, a=None, b=None):
            h, c0, c1, _ = chunks[ci]
            a = c0 if a is None else a
            b = c1 if b is None else b
            dma(q_sb[ci % n_qc][0:dh, a - c0:b - c0], q_T[h * dh:(h + 1) * dh, a:b])

        # 사용 기간(슬롯): head별 첫 MM1, 마지막 MM1·MM2, 묶음별 첫 MM1, 마지막 MM1
        first_h, last_h = {}, {}
        first_c, last_mm1_c = {}, {}
        for u, un in enumerate(units):
            h = un.tag[0]
            f = plan.unit_first[u]
            l1 = f + nkt - 1
            first_h.setdefault(h, f)
            last_h[h] = max(last_h.get(h, 0), plan.unit_last_mm2[u], l1)
            ci = unit_chunk[u]
            first_c.setdefault(ci, f)
            last_mm1_c[ci] = l1

        # 일반 경로: unit마다 query별 최대값(앞 unit이 도는 동안 조각으로) -> D 행렬
        # check_over(빠른 경로): 같은 방식으로 구한 query별 최대값에서 위쪽 초과 scale x m_q - C'를 내보낸다(exp에는 안 쓴다)
        q_offset = None
        if qmax:
            nkc = _cdiv(Tk, MOV)
            n_d = 3
            # 할당·초기화 순서는 일반 경로에서 예전과 같다(명령열 동일)
            if general:
                d_off = nl.ndarray((P, n_d, qb), dtype=nl.bfloat16, buffer=nl.sbuf)
                neg = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            mx = nl.ndarray((P, nkc), dtype=nl.float32, buffer=nl.sbuf)
            mtile = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            mpad = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            if general:
                nisa.memset(dst=neg, value=-1.0)
            nisa.memset(dst=mx, value=0.0)
            nisa.memset(dst=mtile, value=0.0)
            if general:
                nisa.memset(dst=d_off, value=0.0)
            else:
                n_ov = 4
                ov_sb = nl.ndarray((P, n_ov), dtype=nl.float32, buffer=nl.sbuf)
                ovctr = [0]
            xctr = [0]

            def max_steps(u):
                un = units[u]
                ds = u % n_d
                steps_ = []
                for tq in range(_cdiv(un.qbu, P)):
                    qr = min(P, un.qbu - tq * P)
                    c0q = un.q_off + tq * P
                    for c in range(nkc):
                        def chunk(c=c, qr=qr, c0q=c0q, un=un):
                            w = min(MOV, Tk - c * MOV)
                            xp = bufs.x_ps[xctr[0] % 2]
                            xctr[0] += 1
                            nisa.nc_matmul(dst=xp[0:qr, 0:w], stationary=un.q[0:dh, c0q:c0q + qr],
                                           moving=un.k[0:dh, c * MOV:c * MOV + w], accumulate=False)
                            if masked and general and c * MOV + w > m_ts:
                                # 키 마스크: 채운 키의 점수에 (m-1)*BIG(유효 키는 +0)를 rank-1 행렬곱으로 누산해 최대값에서 뺀다
                                o = (un.tag[0] // m_hs) * m_nq + c * MOV - m_cq0
                                nisa.nc_matmul(dst=xp[0:qr, 0:w], stationary=mk["ones1"][0:1, 0:qr],
                                               moving=mk["mrowq"][0:1, o:o + w], accumulate=True)
                            nisa.tensor_reduce(dst=mx[0:qr, c:c + 1], op=nl.maximum, data=xp[0:qr, 0:w], axis=1)
                        steps_.append(chunk)

                    def finalize_over(qr=qr, tq=tq, un=un):
                        # 위쪽 초과 = scale x (query별 최대 점수) - C'. 채운 키(k = 0, 점수 0)도 최대값에 들어간다:
                        # C' > 0이면 초과의 최댓값은 바뀌지 않는다(그 query의 실제 최대가 0보다 작을 때만 -C'로 보인다).
                        nisa.tensor_reduce(dst=mtile[0:qr, 0:1], op=nl.maximum, data=mx[0:qr, 0:nkc], axis=1)
                        k_ = ovctr[0] % n_ov
                        ovctr[0] += 1
                        nisa.tensor_scalar(dst=ov_sb[0:qr, k_:k_ + 1], data=mtile[0:qr, 0:1], op0=nl.multiply,
                                           operand0=float(scale), op1=nl.add, operand1=-float(score_max),
                                           engine=nisa.engine.vector)
                        h_, q0_ = un.tag
                        dma(over.ap(pattern=[[1, qr], [1, 1]], offset=h_ * Tq + q0_ + tq * P), ov_sb[0:qr, k_:k_ + 1])

                    if not general:
                        steps_.append(finalize_over)
                        continue

                    def finalize(qr=qr, tq=tq, ds=ds):
                        nisa.tensor_reduce(dst=mtile[0:qr, 0:1], op=nl.maximum, data=mx[0:qr, 0:nkc], axis=1)
                        # D는 bf16이라 m이 반올림된다. m + |m|/256으로 올려 두면 반올림 뒤에도 m 이상이다(attention_fm과 같다).
                        nisa.tensor_scalar(dst=mpad[0:qr, 0:1], data=mtile[0:qr, 0:1], op0=nl.abs, operand0=0.0,
                                           op1=nl.multiply, operand1=2.0 ** -8, engine=nisa.engine.vector)
                        nisa.tensor_tensor(dst=mtile[0:qr, 0:1], data1=mtile[0:qr, 0:1], data2=mpad[0:qr, 0:1],
                                           op=nl.add, engine=nisa.engine.vector)
                        nisa.tensor_scalar(dst=d_off[0:P, ds, tq * P:tq * P + qr], data=bufs.ident[0:P, 0:qr],
                                           op0=nl.multiply, operand0=mtile[0:P, 0:1], engine=nisa.engine.vector)
                    steps_.append(finalize)
                return steps_

            if general:
                q_offset = (neg, lambda u: d_off[0:P, u % n_d, 0:qb])
            if general and masked:
                # 채운 키는 K가 0이라(계약) 점수가 0이다. 여기에 query별 오프셋 -m_q를 그대로 빼면 실제 최대 점수가
                # 아주 낮은 query(scale x m_q < -88)에서 exp(-scale x m_q)가 넘쳐 inf x 0 = NaN이 된다(adv100 경우에서
                # 시뮬레이터 확인). 꼬리 타일은 stationary를 -m(유효 -1, 채운 키 0)으로 바꿔 채운 키는 exp(0) = 1로 둔다.
                negm = mk["negm"]

                def neg_of(u, t, kr):
                    if t < m_t0:
                        return None
                    o = (units[u].tag[0] // m_hs) * m_nk + (t - m_t0) * P
                    return negm[0:P, o:o + kr]

                q_offset = q_offset + (neg_of,)

        # 적재 시점. 첫 head는 첫 MM1에 필요한 조각만 먼저, 나머지는 조금씩 미룬다.
        g_kv = {}
        h0 = head_order[0]
        g_kv[h0] = 0
        if qmax:
            at(0, lambda: load_kv(h0, 0))
        else:
            # 같은 DMA 큐에서 V(행 256 B로 끊긴다)가 Q 앞에 서면 첫 MM1이 기다린다: Q -> K/V 첫 조각 -> 나머지 순서
            at(0, lambda: load_kv(h0, 0, cks=first_ranges[:1], first=True))
            if k_first and nkt > kv_first:
                # 나머지 K를 한 DMA로 먼저(행이 길어 빠르다), V는 조각으로 뒤따른다(행 256 B라 느리다)
                at(0, lambda: load_kv(h0, 0, cks=[(kv_first, nkt)], first=True, do_v=False))
                for c, rng in enumerate(first_ranges[1:], start=1):
                    at(min(c, first_h[h0] + rng[0]), lambda rng=rng: load_kv(h0, 0, cks=[rng], first=True, do_k=False))
            else:
                for c, rng in enumerate(first_ranges[1:], start=1):
                    at(min(c, first_h[h0] + rng[0]), lambda rng=rng: load_kv(h0, 0, cks=[rng], first=True))
        for j, h in enumerate(head_order[1:], start=1):
            if j < nkv:
                g = min(len(chunk_starts), first_h[h])
            else:
                g = last_h[head_order[j - nkv]] + 1
            assert g <= first_h[h], "K/V buffer reuse would overwrite live data (raise n_kv)"
            g_kv[h] = g
            at(g, lambda h=h, slot=j % nkv: load_kv(h, slot))
        g_q = {}
        for ci in range(len(chunks)):
            if ci < n_qc:
                g = 0 if ci == 0 else min(len(chunk_starts), first_c[ci])
            else:
                g = last_mm1_c[ci - n_qc] + 1
                if general:
                    g = max(g, last_mm1_c[ci - n_qc] + 1)
            assert g <= first_c[ci], "Q buffer reuse would overwrite live data"
            g_q[ci] = g
            if ci == 0 and not qmax:
                c0, c1 = chunks[0][1], chunks[0][2]
                hooks.setdefault(0, []).insert(0, lambda c0=c0, c1=c1: load_q(0, c0, min(c1, c0 + qb)))
                if c1 > c0 + qb:
                    at(1, lambda c0=c0, c1=c1: load_q(0, c0 + qb, c1))
            else:
                at(g, lambda ci=ci: load_q(ci))
        if qmax:
            for u in range(len(units)):
                h = units[u].tag[0]
                hi_ = plan.unit_first[u]
                lo_ = max(plan.unit_first[u - 1] if u > 0 else 0, g_kv[h], g_q[unit_chunk[u]])
                lo_ = min(lo_, hi_)
                fns = max_steps(u)
                nwin = hi_ - lo_ + 1
                for i, fn in enumerate(fns):
                    at(lo_ + (i * nwin) // len(fns), fn)

        if masked:
            # 분모 열: 꼬리 타일의 [V|1]에서 1 열을 그 head 샘플의 마스크 m으로 둔다(V 행은 계약상 이미 0이다).
            # 열은 K/V 버퍼마다 있고 V 적재가 건드리지 않으므로 버퍼의 샘플이 바뀔 때만 다시 쓴다(B=1이면 파이프라인 앞에서
            # 버퍼마다 한 번). 바꾸는 일은 그 버퍼를 쓰던 head가 끝난 뒤(적재 슬롯 이후), 꼬리 타일을 읽는 첫 MM2 전에 낸다.
            mcol = mk["mcol"]

            def set_den(h, slot):
                bsm = h // m_hs
                nisa.tensor_copy(dst=v_sb[slot][0:P, m_t0:nkt, dh:dh + 1],
                                 src=mcol[0:P, bsm * m_nt:(bsm + 1) * m_nt, 0:1], engine=nisa.engine.vector)

            first_mm2 = {}
            for m, (u, i, t, c) in enumerate(plan.mm2):
                if t >= m_t0:
                    h = units[u].tag[0]
                    first_mm2[h] = min(first_mm2.get(h, plan.n_emit), plan.mm2_slot[m])
            for j, h in enumerate(head_order):
                if j < nkv:
                    set_den(h, j)                           # 버퍼의 첫 사용자: 파이프라인 앞
                elif h // m_hs != head_order[j - nkv] // m_hs:
                    ftv = first_mm2[h]
                    assert g_kv[h] <= ftv, "key mask: buffer reuse is scheduled after its first tail MM2"
                    at(min(ftv, max(g_kv[h], ftv - mask_lead)), lambda h=h, slot=j % nkv: set_den(h, slot))

        def after_unit(u):
            un = units[u]
            h, q0 = un.tag
            ci = unit_chunk[u]
            _, c0, c1, ids = chunks[ci]
            if u == ids[-1] or h == head_order[-1]:
                # 마지막 head는 꼬리를 줄이려고 unit마다, 나머지는 묶음을 한 번에 내보낸다.
                a = q0 if h == head_order[-1] else c0
                b = q0 + un.qbu if h == head_order[-1] else c1
                dma(o_T[h * dh:(h + 1) * dh, a:b], un.o[0:dh, a - c0:b - c0])

        on_done = None
        if check:
            def on_done(u, i, w, par):
                h, q0 = units[u].tag
                dma(den.ap(pattern=[[1, w], [1, 1]], offset=h * Tq + q0 + i * P),
                    bufs.o_raw[0:w, par, i:i + 1, dh])

        attention2_pipeline(units, s, bufs, plan, scale, 0.0 if general else score_max, hooks=hooks,
                            after_unit=after_unit, q_offset=q_offset, on_group_done=on_done, tail_te=tail_te,
                            direct_norm=direct_norm, tr_defer=tr_defer, norm_gp=norm_gp, exp_bias=sb_tile)

    # attention_fm과 같은 이유로 코어당 key 타일 슬롯이 많으면 head를 구간으로 나눠 물리 코어 장벽을 둔다
    # (attention_fm 측정: 9216x9216, head 16개에서 15.65 -> 4.83 ms. 원인은 모듈 끝 주석).
    per_head = nqb * nkt
    if seg_tiles is None:
        bounds = [0, G]
    else:
        heads_seg = max(1, (int(seg_tiles) * n_prog) // per_head)
        n_seg = _cdiv(G, heads_seg)
        bounds = [(G * i) // n_seg for i in range(n_seg + 1)]
    for i in range(len(bounds) - 1):
        if i > 0 and seg_barrier:
            lnc.core_barrier(o_T, (0, 1))
        run_heads(bounds[i], bounds[i + 1])

    if check_over:
        return o_T, den, over
    if check:
        return o_T, den
    return o_T
