"""판정: 커널 출력 -> PASS / FAIL과 수치.

출력 하나(Item)마다 본다.
1. 유한: 출력 전체(유효 구간 밖 포함)에 NaN·Inf가 없다.
2. 상대 L2 비율: err = ||out - ref|| / ||ref||(fp64 기준, 유효 구간), emu = 모사 BF16의 같은 값.
   ratio = err / emu <= RATIO_MAX(1.5, 커널 합격 기준).
3. 국소 실패: 토큰 축을 TILE(128)개씩 자른 열 타일마다 상대 L2를 구해 그 최악값이 TILE_FACTOR_MAX(2) x err 이하
   (스펙 7절 제안값. 조사 실측은 1.09배 이하).
4. 갱신항: 잔차형 커널이 fp32를 낼 때 (out - x)를 기준 갱신항과 비교한 비율과 타일 최악값.
   - fp32 잔차(res=fp32)는 fp32 출력이 실제 구성이라 판정에 넣는다(upd_binding): 비율 <= 1.5, 타일 <= 2 x 전체.
     잔차가 크면 출력 전체의 오차는 잔차가 덮어 갱신항의 오류를 보지 못하므로 이것이 주 판정이다.
   - bf16 잔차에 out_dtype=float32를 준 검증용 변형은 SBUF 계획이 실제 구성과 다를 수 있어(K1-T2의 계획 고정 전)
     판정에 넣지 않고 기록만 한다.
문제의 판정은 모든 출력이 1~4(판정에 넣는 것)를 지킬 때 PASS다. 그 전에 출력의 개수, shape, dtype이 기대와 같아야
한다(다르면 FAIL. 브로드캐스트로 엉뚱한 shape이 비교되거나, out_dtype을 무시한 커널 때문에 갱신항 비교가 조용히 빠지지
않게).
"""

from dataclasses import dataclass, field

import numpy as np

from nkidnn.bench.refs import f64

RATIO_MAX = 1.5
TILE_FACTOR_MAX = 2.0
TILE = 128


@dataclass
class Item:
    """판정할 출력 하나. axis: 토큰 축. valid: 토큰 축의 유효 색인(None이면 전부). upd: (x_in, upd_ref, upd_emu).
    out이 None이면 커널이 그 출력을 내지 않은 것이다(FAIL). expect_dtype: 기대 dtype 이름(다르면 FAIL)."""
    name: str
    out: object
    ref: object
    emu: object
    axis: int = -1
    valid: object = None
    upd: tuple = None
    upd_binding: bool = False
    expect_dtype: str = None
    extra: dict = field(default_factory=dict)


def outputs_items(names, outs, make):
    """커널 출력 목록을 기대 이름에 맞춘다. 모자라면 None(그 출력 FAIL), 남으면 'extra_<i>' 항목으로 FAIL을 만든다.

    make(name, out) -> Item. 남는 출력은 기준이 없으므로 extra 항목의 reasons에 들어가게 out=None인 Item을 쓴다.
    """
    items = [make(n, outs[i] if i < len(outs) else None) for i, n in enumerate(names)]
    for i in range(len(names), len(outs)):
        items.append(Item(f"extra_{i}", None, None, None, extra={"unexpected": True}))
    return items


def _num(v):
    """JSON용: 유한하지 않은 값은 None."""
    v = float(v)
    return v if np.isfinite(v) else None


def _sel(a, axis, valid):
    return a if valid is None else np.take(a, valid, axis=axis)


def tile_errors(out, ref, axis, tile=TILE):
    """토큰 축을 tile개씩 자른 열 타일마다 상대 L2 -> (최악값, 최악 타일 시작 색인)."""
    o = np.moveaxis(f64(out), axis, -1)
    r = np.moveaxis(f64(ref), axis, -1)
    T = o.shape[-1]
    d2 = ((o - r) ** 2).reshape(-1, T).sum(0)
    r2 = (r ** 2).reshape(-1, T).sum(0)
    starts = np.arange(0, T, tile)
    dt = np.add.reduceat(d2, starts)
    rt = np.add.reduceat(r2, starts)
    e = np.sqrt(dt / np.where(rt > 0, rt, 1.0))
    i = int(np.nanargmax(e)) if np.isfinite(e).any() else 0
    return float(e[i]), int(starts[i])


def rel(out, ref):
    d = float(np.linalg.norm(f64(out) - f64(ref)))
    n = float(np.linalg.norm(f64(ref)))
    return d / (n if n > 0 else 1.0)


def judge_item(it):
    if it.out is None:
        why = "the kernel returned an unexpected extra output" if it.extra.get("unexpected") else \
            "the kernel returned no such output"
        return {"shape": None, "dtype": None, "finite": False, "err": None, "emu_err": None, "ratio": None}, \
            [f"{it.name}: {why}"]
    out = f64(it.out)
    m = {"shape": list(out.shape), "dtype": str(np.asarray(it.out).dtype)}
    want_shape = tuple(np.shape(it.ref))
    if tuple(out.shape) != want_shape:
        m.update(finite=False, err=None, emu_err=None, ratio=None)
        return m, [f"{it.name}: shape {tuple(out.shape)} != expected {want_shape}"]
    if it.expect_dtype is not None and m["dtype"] != it.expect_dtype:
        m.update(finite=bool(np.isfinite(out).all()), err=None, emu_err=None, ratio=None)
        return m, [f"{it.name}: dtype {m['dtype']} != expected {it.expect_dtype}"]
    finite = bool(np.isfinite(out).all())
    m["finite"] = finite
    o, r, e = (_sel(a, it.axis, it.valid) for a in (out, f64(it.ref), f64(it.emu)))
    err = rel(o, r) if finite else float("nan")
    emu = rel(e, r)
    ratio = err / emu if emu > 0 else (0.0 if err == 0 else float("inf"))
    m.update(err=_num(err), emu_err=_num(emu), ratio=_num(ratio))
    reasons = []
    if not finite:
        bad = int((~np.isfinite(out)).sum())
        m["nonfinite"] = bad
        reasons.append(f"{it.name}: {bad} non-finite values")
    else:
        worst, at = tile_errors(o, r, it.axis)
        tf = worst / err if err > 0 else 0.0
        m.update(worst_tile_err=_num(worst), worst_tile_at=at, tile_factor=_num(tf))
        if not ratio <= RATIO_MAX:
            reasons.append(f"{it.name}: ratio {ratio:.3g} > {RATIO_MAX}")
        if not tf <= TILE_FACTOR_MAX:
            reasons.append(f"{it.name}: worst 128-token tile {worst:.3g} = {tf:.3g} x err > {TILE_FACTOR_MAX}")
    if it.upd is not None and finite:
        x_in, u_ref, u_emu = (f64(a) for a in it.upd)
        u = out - x_in
        u, u_ref, u_emu = (_sel(a, it.axis, it.valid) for a in (u, u_ref, u_emu))
        ue, uemu = rel(u, u_ref), rel(u_emu, u_ref)
        uw, _ = tile_errors(u, u_ref, it.axis)
        ur = ue / uemu if uemu > 0 else (0.0 if ue == 0 else float("inf"))
        utf = uw / ue if ue > 0 else 0.0
        m.update(upd_err=_num(ue), upd_emu_err=_num(uemu), upd_ratio=_num(ur), upd_worst_tile_err=_num(uw),
                 upd_tile_factor=_num(utf), upd_judged=bool(it.upd_binding))
        if it.upd_binding:
            if not ur <= RATIO_MAX:
                reasons.append(f"{it.name}: update-term ratio {ur:.3g} > {RATIO_MAX}")
            if not utf <= TILE_FACTOR_MAX:
                reasons.append(f"{it.name}: update-term worst tile {uw:.3g} = {utf:.3g} x err > {TILE_FACTOR_MAX}")
    m.update(it.extra)
    return m, reasons


def judge(items):
    """-> {"verdict", "reasons", "outputs": {이름: 수치}, "max_ratio", "max_tile_factor", "finite"}."""
    outs, reasons = {}, []
    for it in items:
        m, rs = judge_item(it)
        outs[it.name] = m
        reasons += rs
    ratios = [m["ratio"] for m in outs.values()]
    tfs = [m.get("tile_factor") for m in outs.values()]
    return {
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "finite": all(m["finite"] for m in outs.values()),
        "max_ratio": None if any(r is None for r in ratios) else max(ratios),
        "max_tile_factor": None if any(t is None for t in tfs) else max(tfs),
        "outputs": outs,
    }
