"""문제 기술자: 한 줄 문자열 `<드라이버>:<키>=<값>,...`.

예: `ffn:D=256,H=1024,L=4173,B=2,act=gelu,res=bf16,lnc=2`

- 키와 값의 목록은 드라이버 모듈의 `KEYS`(꼭 있는 키와 기본값이 있는 키)와 `OPTS`(커널 일정 인자 등, 주지 않으면
  커널 기본값)가 정한다. 모든 드라이버에 공통으로 `seed`(입력 난수, 기본 0), `lnc`(기본 2), `wrong`(일부러 틀린 변형,
  선택)이 붙는다.
- 정규형(`canon()`): KEYS 순서로 모든 값을 채워 쓰고(기본값 포함), 그 뒤에 `seed`, 준 OPTS만 OPTS 순서로, `lnc`,
  `wrong`(준 경우). 같은 문제는 키 순서나 기본값 생략과 무관하게 같은 문자열이 된다. 결과 기록과 NEFF 폴더 이름
  (`hash()`)은 정규형으로 정한다.
- 모르는 키, 같은 키 두 번, 꼭 있는 키가 빠진 경우, 허용 목록 밖의 값은 `ValueError`다(오타가 조용히 기본값으로
  돌지 않게).
- 값 형식: int, float(정규형은 `repr`), bool(0/1로 쓴다), str(공백, `,`, `=`, `:`를 뺀 낱말. `wrong`은 `이름` 또는
  `이름:인자`).
"""

import hashlib
from dataclasses import dataclass

REQ = object()          # 꼭 있어야 하는 키의 기본값 표시


@dataclass(frozen=True)
class Key:
    """기술자 키 하나. default: REQ(필수), None(선택, 없으면 정규형에서 빠짐), "=X"(키 X의 값), 함수(앞선 키들의 값
    dict -> 기본값. KEYS에서 그 키보다 앞에 있는 키만 본다), 그 밖의 값."""
    name: str
    type: type = int
    default: object = REQ
    choices: tuple = ()
    doc: str = ""


COMMON_HEAD = (Key("seed", int, 0, doc="입력 난수 seed"),)
COMMON_TAIL = (Key("lnc", int, 2, (1, 2), doc="NEURON_LOGICAL_NC_CONFIG"),
               Key("wrong", str, None, doc="일부러 틀린 변형 `이름` 또는 `이름:인자`(드라이버의 WRONGS)"))
_BAD_CHARS = set(" \t,=:")


def _fmt(v):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _conv(key, raw):
    t = key.type
    try:
        if t is bool:
            if raw not in ("0", "1"):
                raise ValueError
            v = raw == "1"
        elif t is int:
            v = int(raw)
        elif t is float:
            v = float(raw)
        else:
            v = str(raw)
    except ValueError:
        raise ValueError(f"key {key.name}: cannot read {raw!r} as {t.__name__}") from None
    if key.choices and v not in key.choices:
        raise ValueError(f"key {key.name}: {raw!r} is not one of {list(key.choices)}")
    if t is str:
        bad = _BAD_CHARS - {":"} if key.name == "wrong" else _BAD_CHARS
        if not v or set(v) & bad or (key.name == "wrong" and (v.count(":") > 1 or v.endswith(":"))):
            raise ValueError(f"key {key.name}: bad value {raw!r}")
    return v


@dataclass(frozen=True)
class Problem:
    driver: str
    items: tuple        # ((키, 값), ...) 정규형 순서

    def __getattr__(self, name):
        for k, v in object.__getattribute__(self, "items"):
            if k == name:
                return v
        if name in _all_key_names(object.__getattribute__(self, "driver")):
            return None         # 주지 않은 선택 키
        raise AttributeError(name)

    def get(self, name, default=None):
        for k, v in self.items:
            if k == name:
                return v
        return default

    def params(self):
        return dict(self.items)

    def opts(self):
        """준 OPTS(커널 인자로 그대로 넘기는 값)만 이름 → 값."""
        names = {k.name for k in driver_module(self.driver).OPTS}
        return {k: v for k, v in self.items if k in names}

    def canon(self):
        return self.driver + ":" + ",".join(f"{k}={_fmt(v)}" for k, v in self.items)

    def hash(self):
        return hashlib.sha1(self.canon().encode()).hexdigest()[:12]

    def base(self):
        """wrong을 뺀 같은 문제(같은 입력)."""
        return Problem(self.driver, tuple((k, v) for k, v in self.items if k != "wrong"))

    def wrong_name(self):
        w = self.get("wrong")
        return None if w is None else w.split(":", 1)[0]

    def wrong_arg(self):
        w = self.get("wrong")
        if w is None or ":" not in w:
            return None
        return w.split(":", 1)[1]

    def __str__(self):
        return self.canon()


def driver_module(name):
    from nkidnn.bench.drivers import REGISTRY
    if name not in REGISTRY:
        raise ValueError(f"unknown driver {name!r} (known: {sorted(REGISTRY)})")
    return REGISTRY[name]


def _all_key_names(driver):
    m = driver_module(driver)
    return [k.name for k in (*m.KEYS, *COMMON_HEAD, *m.OPTS, *COMMON_TAIL)]


def parse(text):
    """문자열 -> Problem(정규형). 형식 오류는 ValueError."""
    text = text.strip()
    if ":" not in text:
        raise ValueError(f"problem must look like <driver>:<key>=<value>,... : {text!r}")
    drv, rest = text.split(":", 1)
    m = driver_module(drv)
    given = {}
    for part in [s for s in rest.split(",") if s.strip()] if rest.strip() else []:
        if "=" not in part:
            raise ValueError(f"item {part!r} is not key=value")
        k, raw = part.split("=", 1)
        k, raw = k.strip(), raw.strip()
        if k in given:
            raise ValueError(f"key {k} given twice")
        given[k] = raw
    keys = {k.name: k for k in (*m.KEYS, *COMMON_HEAD, *m.OPTS, *COMMON_TAIL)}
    unknown = sorted(set(given) - set(keys))
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} for driver {drv} (known: {list(keys)})")
    vals = {}
    for k, raw in given.items():
        vals[k] = _conv(keys[k], raw)
    # 기본값 채우기(KEYS와 공통 키). "=X"는 X가 정해진 뒤에 푼다
    for key in (*m.KEYS, *COMMON_HEAD, *COMMON_TAIL):
        if key.name in vals:
            continue
        if key.default is REQ:
            raise ValueError(f"driver {drv}: key {key.name} is required")
        if key.default is None:
            continue
        if callable(key.default) or (isinstance(key.default, str) and key.default.startswith("=")):
            continue
        vals[key.name] = key.default
    for key in m.KEYS:
        if key.name in vals:
            continue
        if isinstance(key.default, str) and key.default.startswith("="):
            vals[key.name] = vals[key.default[1:]]
        elif callable(key.default):
            vals[key.name] = _conv(key, _fmt(key.default(dict(vals))))
    if "wrong" in vals:
        name, _, arg = vals["wrong"].partition(":")
        if name not in m.WRONGS:
            raise ValueError(f"driver {drv}: unknown wrong variant {name!r} (known: {sorted(m.WRONGS)})")
        if arg:
            try:
                m.WRONGS[name].type(arg)
            except ValueError:
                raise ValueError(f"wrong {name}: cannot read argument {arg!r} as {m.WRONGS[name].type.__name__}") \
                    from None
    order = [k.name for k in m.KEYS] + [k.name for k in COMMON_HEAD] + [k.name for k in m.OPTS] + \
            [k.name for k in COMMON_TAIL]
    p = Problem(drv, tuple((k, vals[k]) for k in order if k in vals))
    check = getattr(m, "validate", None)
    if check is not None:
        check(p)
    if p.get("wrong") is not None:
        avail = m.wrongs(p)
        if p.wrong_name() not in avail:
            raise ValueError(f"wrong variant {p.wrong_name()!r} does not apply to {p.base().canon()} "
                             f"(applicable: {sorted(avail)})")
    return p
