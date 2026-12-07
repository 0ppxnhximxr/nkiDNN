"""T-T3: nkilib 커널 넷(gdn_cte, gdn_conv1d_prefill, attention_cte, mlp)을 torch neuron 텐서로 격자 없이 / [2]로
번갈아(A/B 세 번, 호출 다섯 번 뒤 동기화) 잰다. 호스트 시간. 두 출력이 비트까지 같은지도 본다. 확정은 성능 잠금 안에서:

    NKIDNN_SRC=~/nkidnn/te/src bash ~/nkidnn/remote/corerun.sh --perf 2 (줄 이음)
        bash ~/nkidnn/remote/run.sh ~/nkidnn/te/remote/te_grid_probe.py 512,4096
"""
import os, sys, time
sys.path.insert(0, os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/te/src")))
import numpy as np, torch, torch_neuronx  # noqa
from nkilib.experimental.gdn.gdn_cte import gdn_cte
from nkilib.experimental.gdn.gdn_conv1d import gdn_conv1d_prefill
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.mlp.mlp import mlp
from nkilib.core.utils.common_types import ActFnType, ComputationMode, NormType
dev = torch.device("neuron")
g0 = torch.Generator().manual_seed(0)
def l2(x): return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
def bench(fn, n=5):
    torch.neuron.synchronize(); t0 = time.perf_counter()
    for _ in range(n): r = fn()
    torch.neuron.synchronize(); return (time.perf_counter() - t0) / n * 1e3, r
@torch.inference_mode()
def run(S):
    q = l2(torch.randn(1, 16, S, 128, generator=g0)).to(dev); k = l2(torch.randn(1, 16, S, 128, generator=g0)).to(dev)
    v = torch.randn(1, 32, S, 128, generator=g0).to(dev)
    gg = (-torch.rand(1, 32, S, generator=g0) * 2.0).to(dev); b = torch.rand(1, 32, S, generator=g0).to(dev)
    mp = torch.from_numpy(np.ascontiguousarray(build_mask_pack(), dtype=np.float32)).to(dev)
    mixed = torch.randn(1, 8192, S, generator=g0).bfloat16().to(dev); cw = (torch.randn(8192, 4, generator=g0) * 0.5).bfloat16().to(dev)
    aq = torch.randn(16, 256, S, generator=g0).bfloat16().to(dev); ak = torch.randn(4, 256, S, generator=g0).bfloat16().to(dev)
    av = torch.randn(4, S, 256, generator=g0).bfloat16().to(dev)
    x = (torch.randn(1, S, 4096, generator=g0) * 0.5).bfloat16().to(dev)
    wg = (torch.randn(4096, 12288, generator=g0) / 64).bfloat16().to(dev); wu = (torch.randn(4096, 12288, generator=g0) / 64).bfloat16().to(dev)
    wd = (torch.randn(12288, 4096, generator=g0) / 110).bfloat16().to(dev)
    kw = dict(activation_fn=ActFnType.SiLU, normalization_type=NormType.NO_NORM, mode=ComputationMode.PREFILL)
    kernels = {
        "gdn_cte": (lambda: gdn_cte(q, k, v, gg, b, scale=128**-0.5, mask_pack=mp)[0], lambda: gdn_cte[2](q, k, v, gg, b, scale=128**-0.5, mask_pack=mp)[0]),
        "gdn_conv1d": (lambda: gdn_conv1d_prefill(mixed, cw)[0], lambda: gdn_conv1d_prefill[2](mixed, cw)[0]),
        "attention_cte": (lambda: attention_cte(aq, ak, av, scale=1/16, causal_mask=True, tp_q=False, tp_k=False, tp_out=True),
                          lambda: attention_cte[2](aq, ak, av, scale=1/16, causal_mask=True, tp_q=False, tp_k=False, tp_out=True)),
        "mlp": (lambda: mlp(x, wg, wu, wd, **kw), lambda: mlp[2](x, wg, wu, wd, **kw)),
    }
    for name, (fa, fb) in kernels.items():
        _, ra = bench(fa, 1); _, rb = bench(fb, 1)
        ra = ra[0] if isinstance(ra, (list, tuple)) else ra; rb = rb[0] if isinstance(rb, (list, tuple)) else rb
        same = torch.equal(ra.cpu(), rb.cpu())
        ta, tb = [], []
        for _ in range(3):
            ta.append(bench(fa)[0]); tb.append(bench(fb)[0])
        print(f"S {S:>4} {name:<14} gridless {min(ta):8.3f} ms  [2] {min(tb):8.3f} ms  (all a {['%.2f' % t for t in ta]} b {['%.2f' % t for t in tb]})  outputs equal {same}", flush=True)
for S in [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "512,4096").split(",")]:
    run(S)
