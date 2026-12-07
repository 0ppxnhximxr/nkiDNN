"""블록 명세(nkidnn/spec) 자체 시험. nki·torch 없이 돈다(WSL 가상환경, Windows 파이썬 둘 다).

    python scripts/spec_selftest.py
    wsl.exe -d Ubuntu -- bash -lc "cd /mnt/d/Claude_Project/nkiDNN-wt/link && ~/.venvs/nkidnn/bin/python scripts/spec_selftest.py"

보는 것:
- Anima 명세(nkidnn/models/specs/anima.py)와 MOSS-Image 결합·텍스트 블록 명세(이 파일 안에서 만든다.
  정본은 MOSS 배선 파일 몫)가 검사를 통과한다.
- 같은 명세의 repr·hash·key·as_tuple이 PYTHONHASHSEED가 다른 두 하위 프로세스와 이 프로세스에서 같다.
- 필드 하나만 다른 명세는 다르다(eq, repr, hash, key, as_tuple, nki 캐시 키 꼴, TorchNeuron eager 키 꼴).
  모든 명세 쌍에서 repr이 같으면 eq이고 eq면 repr이 같다.
- 해시할 수 없는 값(list, dict, set, 임의 객체)과 허용되지 않는 값은 만들 때 오류다.
- as_tuple/from_tuple 왕복, 깨진 튜플 거부, frozen, pickle·deepcopy, repr을 eval하면 같은 명세.
종료 코드 0이면 통과.
"""

import collections.abc
import copy
import dataclasses
import importlib.util
import json
import os
import pickle
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nkidnn.spec import AttnHalf, BlockPlan, BlockSpec, FfnHalf, StagePlan, from_tuple  # noqa: E402
from nkidnn.spec.blockspec import ACT_ARITY, ACTS  # noqa: E402
from nkidnn.spec.variants import one_field_variants  # noqa: E402


def load_anima():
    """nkidnn/models/specs/anima.py를 파일 경로로 읽는다. nkidnn.models 패키지는 import할 때 torch를
    불러오므로(cosmos_predict2) torch 없는 환경에서는 패키지 경로로 import할 수 없다."""
    path = os.path.join(ROOT, "nkidnn", "models", "specs", "anima.py")
    s = importlib.util.spec_from_file_location("_spec_selftest_anima", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


# MOSS-Image(스펙 6.1 예시). 정본은 MOSS 배선 파일(nkidnn/models/specs/moss_image.py) 몫이다.
MOSS_JOINT_BLOCK = BlockSpec(dim=3072, residual="fp32", halves=(
    AttnHalf(kind="self", heads=24, kv_heads=24, head_dim=128, norm="rms", norm_eps=1e-6,
             qk_norm="rms", qk_norm_eps=1e-6, rope="split_half", qkv_bias=False, out_bias=False,
             key_mask=True, softmax_scale=None, fused=False),
    FfnHalf(norm="rms", norm_eps=1e-6, hidden=8192, kind="glu", act="situ", act_params=(4.0, 25.0), bias=False),
))

MOSS_TEXT_BLOCK = BlockSpec(dim=3072, residual="fp32", halves=(
    AttnHalf(kind="self", heads=24, kv_heads=24, head_dim=128, norm="rms", norm_eps=1e-6,
             qk_norm="rms", qk_norm_eps=1e-6, rope="split_half", qkv_bias=True, out_bias=True,
             key_mask=True, softmax_scale=None, fused=False),
    FfnHalf(norm="rms", norm_eps=1e-6, hidden=8192, kind="glu", act="situ", act_params=(4.0, 25.0), bias=True),
))


def base_specs():
    am = load_anima()
    return {"anima": am.ANIMA_BLOCK, "anima_fp32": am.anima_block("fp32"),
            "moss_joint": MOSS_JOINT_BLOCK, "moss_text": MOSS_TEXT_BLOCK}


def all_specs():
    """기준 명세 + 유효한 한 필드 변형 전부. {이름: 명세}. 순서는 결정적이다."""
    out = {}
    for bname, b in base_specs().items():
        out[bname] = b
        for path, v, _ in one_field_variants(b):
            if v is not None:
                out[f"{bname}/{path}"] = v
    return out


def nki_key_form(spec):
    """nki 메모리·추적 캐시 키에서 명세 인자가 차지하는 꼴(compiled.py _generate_cache_key의
    key_parts 원소 (이름, _hashable_arg(값))). 해시 가능한 객체는 그대로 들어가 repr로 찍힌다."""
    return repr(("spec", spec))


def eager_key_form(spec):
    """TorchNeuron eager 호출의 상수 인자 키(nki_hop.py NKIHOPCaller.__call__의 constant_args_key)."""
    constant_args = {"spec": spec}
    return str(tuple((k, v) for k, v in sorted(constant_args.items())))


def dump():
    d = {}
    for name, s in all_specs().items():
        d[name] = {"repr": repr(s), "hash": hash(s), "key": s.key(), "tuple": repr(s.as_tuple())}
    d["_str_hash_bf16"] = hash("bf16")      # 파이썬 기본 str 해시(PYTHONHASHSEED에 따라 바뀐다)
    return d


class Checks:
    def __init__(self):
        self.n_pass = 0
        self.fails = []

    def __call__(self, name, cond, detail=""):
        if cond:
            self.n_pass += 1
        else:
            self.fails.append(f"{name}: {detail}")
            print(f"FAIL {name}: {detail}")

    def raises(self, name, exc, fn):
        try:
            fn()
        except exc as e:
            self.n_pass += 1
            return str(e)
        except Exception as e:  # noqa: BLE001
            self.fails.append(f"{name}: raised {type(e).__name__}: {e} (expected {exc})")
            print(f"FAIL {name}: raised {type(e).__name__}: {e}")
            return None
        self.fails.append(f"{name}: no exception (expected {exc})")
        print(f"FAIL {name}: no exception (expected {exc})")
        return None


def walk_plain(t):
    """as_tuple() 결과가 원시 값과 튜플뿐인지."""
    if t is None or type(t) in (bool, int, float, str):
        return True
    if type(t) is tuple:
        return all(walk_plain(e) for e in t)
    return False


def main():
    if "--dump" in sys.argv:
        print(json.dumps(dump(), sort_keys=True))
        return 0

    ck = Checks()
    bases = base_specs()
    am = load_anima()

    # ---- 1. 기준 명세가 만들어지고 설정에서 만든 Anima 명세와 같다
    class _Cfg:   # CosmosPredict2Config의 Anima 값(model_channels 2048, head 16, mlp_ratio 4, norm_eps 1e-6)
        model_channels, num_heads, head_dim, mlp_hidden, norm_eps = 2048, 16, 128, 8192, 1e-6
    ck("anima_from_config", am.block_spec_from_config(_Cfg()) == am.ANIMA_BLOCK)
    ck("anima_fp32_differs", am.anima_block("fp32") != am.ANIMA_BLOCK and am.anima_block("fp32").residual == "fp32")
    ck("anima_num_blocks", am.ANIMA_NUM_BLOCKS == 28)
    for n, b in bases.items():
        ck(f"{n}_is_blockspec", type(b) is BlockSpec)

    # ---- 2. 하위 프로세스 두 개(PYTHONHASHSEED 1, 2)에서 repr·hash·key·as_tuple이 이 프로세스와 같다
    here = dump()
    subs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump"], env=env,
                           capture_output=True, text=True, check=True)
        subs.append(json.loads(r.stdout))
    ck("str_hash_salted", subs[0]["_str_hash_bf16"] != subs[1]["_str_hash_bf16"],
       "the two subprocesses should see different str hashes (seed not applied?)")
    n_same = 0
    for name in here:
        if name.startswith("_"):
            continue
        same = here[name] == subs[0][name] == subs[1][name]
        n_same += same
        ck(f"cross_process[{name}]", same, f"{here[name]} vs {subs[0].get(name)} vs {subs[1].get(name)}")
    ck("cross_process_count", n_same == len([k for k in here if not k.startswith("_")]))

    # ---- 3. 한 필드 변형: 모두 다르다. 덮지 못한 (클래스, 필드)는 정해 둔 것뿐이다
    covered, constrained = set(), {}
    n_var = 0
    for bname, b in bases.items():
        for path, v, err in one_field_variants(b):
            fields = path.split(".")[-1].split("+")      # "heads+kv_heads"는 짝으로 같이 바꾼 변형
            node = b if "." not in path else b.halves[int(path[path.index("[") + 1:path.index("]")])]
            if v is None:
                constrained.setdefault((type(node).__name__, fields[0]), []).append(f"{bname}/{path}: {err}")
                continue
            covered.update((type(node).__name__, fld) for fld in fields)
            n_var += 1
            tag = f"{bname}/{path}"
            ck(f"var_ne[{tag}]", v != b)
            ck(f"var_repr[{tag}]", repr(v) != repr(b))
            ck(f"var_hash[{tag}]", hash(v) != hash(b))
            ck(f"var_key[{tag}]", v.key() != b.key())
            ck(f"var_tuple[{tag}]", v.as_tuple() != b.as_tuple())
            ck(f"var_nki_key[{tag}]", nki_key_form(v) != nki_key_form(b))
            ck(f"var_eager_key[{tag}]", eager_key_form(v) != eager_key_form(b))
    all_fields = set()
    for cls in (BlockSpec, AttnHalf, FfnHalf):
        for f in dataclasses.fields(cls):
            all_fields.add((cls.__name__, f.name))
    # heads와 kv_heads는 kv_heads == heads 규칙(판정 9 전까지) 때문에 짝으로만 바뀐다(경로 "heads+kv_heads")
    ck("field_coverage", all_fields == covered, f"uncovered={sorted(all_fields - covered)} constrained={constrained}")
    print(f"one-field variants: {n_var} valid; fields covered {len(covered)}/{len(all_fields)}; "
          f"constrained: {sorted(constrained)}")

    # 모든 명세 쌍: repr이 같다 <=> eq. dataclass 꼴과 튜플 꼴을 섞어도 키가 겹치지 않는다
    specs = list(all_specs().values())
    by_repr = {}
    for s in specs:
        by_repr.setdefault(repr(s), []).append(s)
    ck("repr_eq_iff", all(all(x == g[0] for x in g) for g in by_repr.values()))
    n_distinct = len({s for s in specs})
    ck("hash_eq_consistent", n_distinct == len(by_repr), f"{n_distinct} distinct by eq/hash vs {len(by_repr)} reprs")
    keys = [nki_key_form(s) for s in specs] + [nki_key_form(s.as_tuple()) for s in specs]
    ck("nki_keys_distinct_across_forms", len(set(keys)) == 2 * len(by_repr), f"{len(set(keys))} vs {2 * len(by_repr)}")
    print(f"distinct specs: {len(by_repr)} (of {len(specs)} constructed)")

    # ---- 4. 해시할 수 없는 값과 허용되지 않는 값은 만들 때 오류
    A0, C0, F0 = am.ANIMA_BLOCK.halves
    rep = dataclasses.replace
    for name, fn in [
        ("halves_list", lambda: BlockSpec(dim=2048, residual="bf16", halves=list(am.ANIMA_BLOCK.halves))),
        ("act_params_list", lambda: rep(MOSS_JOINT_BLOCK.halves[1], act_params=[4.0, 25.0])),
        ("act_params_dict", lambda: rep(MOSS_JOINT_BLOCK.halves[1], act_params={"a": 4.0, "b": 25.0})),
        ("halves_set", lambda: BlockSpec(dim=2048, residual="bf16", halves={F0})),
        ("half_object", lambda: BlockSpec(dim=2048, residual="bf16", halves=(object(),))),
        ("half_blockspec", lambda: BlockSpec(dim=2048, residual="bf16", halves=(am.ANIMA_BLOCK,))),
        ("heads_bool", lambda: rep(A0, heads=True, kv_heads=True)),
        ("heads_float", lambda: rep(A0, heads=16.0, kv_heads=16.0)),
        ("eps_str", lambda: rep(A0, norm_eps="1e-6")),
        ("eps_bool", lambda: rep(A0, norm_eps=True)),
        ("bias_int", lambda: rep(A0, qkv_bias=1)),
        ("norm_bytes", lambda: rep(A0, norm=b"layer")),
        ("norm_str_subclass", lambda: rep(A0, norm=type("S", (str,), {})("layer"))),
        ("stage_params_list", lambda: StagePlan(half=0, kernel="k", params=[("a", 1)])),
        ("stage_params_value_list", lambda: StagePlan(half=0, kernel="k", params=(("a", [1, 2]),))),
        ("stage_params_value_dict", lambda: StagePlan(half=0, kernel="k", params=(("a", {"x": 1}),))),
        ("plan_stages_list", lambda: BlockPlan(stages=[], barriers=(), mask_tail=0)),
    ]:
        ck.raises(f"reject_type[{name}]", TypeError, fn)
    for name, fn in [
        ("halves_empty", lambda: BlockSpec(dim=2048, residual="bf16", halves=())),
        ("dim_not_128", lambda: rep(am.ANIMA_BLOCK, dim=2000)),
        ("dim_small", lambda: rep(am.ANIMA_BLOCK, dim=0)),
        ("residual_fp16", lambda: rep(am.ANIMA_BLOCK, residual="fp16")),
        ("kind_bad", lambda: rep(A0, kind="joint")),
        ("norm_bad", lambda: rep(A0, norm="batch")),
        ("qk_norm_bad", lambda: rep(A0, qk_norm="layer")),
        ("rope_interleaved", lambda: rep(A0, rope="interleaved")),
        ("kv_heads_gqa", lambda: rep(A0, kv_heads=8)),
        ("head_dim_256", lambda: rep(A0, head_dim=256)),
        ("head_dim_96", lambda: rep(A0, head_dim=96, heads=32, kv_heads=32)),
        ("heads_odd_dh128", lambda: rep(A0, heads=15, kv_heads=15)),
        ("heads_dh64_not_x4", lambda: rep(A0, heads=6, kv_heads=6, head_dim=64)),
        ("eps_zero", lambda: rep(A0, norm_eps=0.0)),
        ("eps_negative", lambda: rep(A0, qk_norm_eps=-1e-6)),
        ("eps_nan", lambda: rep(A0, norm_eps=float("nan"))),
        ("eps_inf", lambda: rep(A0, norm_eps=float("inf"))),
        ("softmax_scale_zero", lambda: rep(A0, softmax_scale=0.0)),
        ("fused_self", lambda: rep(A0, fused=True)),
        ("hidden_not_128", lambda: rep(F0, hidden=8000)),
        ("ffn_kind_bad", lambda: rep(F0, kind="moe")),
        ("act_bad", lambda: rep(F0, act="swish")),
        ("situ_plain", lambda: rep(MOSS_JOINT_BLOCK.halves[1], kind="plain")),
        ("situ_arity", lambda: rep(MOSS_JOINT_BLOCK.halves[1], act_params=(4.0,))),
        ("gelu_params", lambda: rep(F0, act_params=(1.0,))),
        ("act_param_nan", lambda: rep(MOSS_JOINT_BLOCK.halves[1], act_params=(4.0, float("nan")))),
        ("stage_dup_params", lambda: StagePlan(half=0, kernel="k", params=(("a", 1), ("a", 2)))),
        ("plan_barrier_after_last", lambda: BlockPlan(
            stages=(StagePlan(half=0, kernel="a", params=()), StagePlan(half=0, kernel="b", params=())),
            barriers=(1,), mask_tail=0)),
        ("plan_barrier_unsorted", lambda: BlockPlan(
            stages=tuple(StagePlan(half=0, kernel=k, params=()) for k in "abc"), barriers=(1, 0), mask_tail=0)),
        ("plan_mask_tail_neg", lambda: BlockPlan(stages=(), barriers=(), mask_tail=-1)),
    ]:
        ck.raises(f"reject_value[{name}]", ValueError, fn)
    ck("acts_have_arity_rule", all(ACT_ARITY.get(a, 0) >= 0 for a in ACTS))

    # ---- 5. 정규화: 같은 값이면 같은 repr·hash
    e1 = rep(A0, norm_eps=1e-6)
    ck("float_same", e1 == A0 and repr(e1) == repr(A0) and hash(e1) == hash(A0))
    i1 = rep(A0, softmax_scale=1)                      # 정수 1 -> 1.0
    f1 = rep(A0, softmax_scale=1.0)
    ck("int_to_float", type(i1.softmax_scale) is float and i1 == f1 and repr(i1) == repr(f1) and hash(i1) == hash(f1))
    sj = MOSS_JOINT_BLOCK.halves[1]
    z1, z2 = rep(sj, act_params=(4, -0.0)), rep(sj, act_params=(4.0, 0.0))
    ck("neg_zero_canon", z1 == z2 and repr(z1) == repr(z2) and hash(z1) == hash(z2), f"{z1!r} vs {z2!r}")
    try:
        import numpy as np
    except ImportError:
        np = None
        print("numpy not available: numpy canonicalization not checked")
    if np is not None:
        try:
            n1 = rep(A0, heads=np.int64(16), kv_heads=np.int32(16), norm_eps=np.float64(1e-6),
                     qk_norm_eps=np.float32(1e-6))
            # np.float32(1e-6)은 1e-6과 다른 수다(float32 반올림). 같은 값의 파이썬 float와 같아야 한다
            n2 = rep(A0, qk_norm_eps=float(np.float32(1e-6)))
            ck("numpy_canon", n1 == n2 and repr(n1) == repr(n2) and type(n1.heads) is int
               and type(n1.norm_eps) is float, f"{n1!r} vs {n2!r}")
        except Exception as e:  # noqa: BLE001
            ck("numpy_canon", False, f"{type(e).__name__}: {e}")
        ck.raises("numpy_bool_rejected", TypeError, lambda: rep(A0, qkv_bias=np.bool_(False)))

    # ---- 6. as_tuple / from_tuple
    for n, s in all_specs().items():
        t = s.as_tuple()
        ck(f"tuple_plain[{n}]", walk_plain(t))
        back = from_tuple(t)
        ck(f"tuple_roundtrip[{n}]", back == s and repr(back) == repr(s) and hash(back) == hash(s))
    t = am.ANIMA_BLOCK.as_tuple()
    for name, bad in [
        ("wrong_tag", ("BlockSpecX",) + t[1:]),
        ("missing_field", t[:-1]),
        ("extra_field", t + (("extra", 1),)),
        ("reordered", (t[0], t[2], t[1], t[3])),
        ("nested_wrong_class", (t[0], t[1], t[2], ("halves", (t,)))),
        ("not_tuple", list(t)),
    ]:
        ck.raises(f"from_tuple_rejects[{name}]", (ValueError, TypeError), lambda bad=bad: from_tuple(bad))

    # ---- 7. frozen, pickle, deepcopy, replace, eval(repr)
    ck.raises("frozen", dataclasses.FrozenInstanceError, lambda: setattr(am.ANIMA_BLOCK, "dim", 4096))
    ck.raises("frozen_half", dataclasses.FrozenInstanceError, lambda: setattr(A0, "heads", 8))
    ns = {"BlockSpec": BlockSpec, "AttnHalf": AttnHalf, "FfnHalf": FfnHalf, "StagePlan": StagePlan,
          "BlockPlan": BlockPlan}
    for n, s in bases.items():
        p = pickle.loads(pickle.dumps(s))
        c = copy.deepcopy(s)
        ck(f"pickle[{n}]", p == s and repr(p) == repr(s) and hash(p) == hash(s))
        ck(f"deepcopy[{n}]", c == s and repr(c) == repr(s))
        try:
            ev = eval(repr(s), ns)                      # repr이 값 전체를 담는다
        except Exception as e:  # noqa: BLE001
            ev = f"{type(e).__name__}: {e}"
        ck(f"eval_repr[{n}]", ev == s, str(ev)[:200])
        ck(f"no_address[{n}]", " at 0x" not in repr(s))
        ck(f"hashable[{n}]", isinstance(s, collections.abc.Hashable))
        ck(f"not_tensor_like[{n}]", not (hasattr(s, "shape") and hasattr(s, "dtype")))
        for node in (s,) + s.halves:
            for f in dataclasses.fields(node):
                ck(f"field_in_repr[{n}.{type(node).__name__}.{f.name}]", f"{f.name}=" in repr(node))

    # ---- 8. 블록 계획(자리): params 정렬, 계획과 명세를 같이 넘기는 꼴
    sp1 = StagePlan(half=0, kernel="attn_front_fm", params=(("tok_block", 512), ("ln_keep_d", True)))
    sp2 = StagePlan(half=0, kernel="attn_front_fm", params=(("ln_keep_d", True), ("tok_block", 512)))
    ck("stage_params_canon", sp1 == sp2 and repr(sp1) == repr(sp2) and hash(sp1) == hash(sp2))
    plan = BlockPlan(stages=(sp1, StagePlan(half=0, kernel="attention2_fm", params=(("path", "fast"),))),
                     barriers=(0,), mask_tail=0)
    ck("plan_roundtrip", from_tuple(plan.as_tuple()) == plan)
    for path, v, err in one_field_variants(plan):
        if v is not None:
            ck(f"plan_var[{path}]", v != plan and repr(v) != repr(plan) and v.key() != plan.key())

    print(f"selftest: {ck.n_pass} passed, {len(ck.fails)} failed")
    return 0 if not ck.fails else 1


if __name__ == "__main__":
    sys.exit(main())
