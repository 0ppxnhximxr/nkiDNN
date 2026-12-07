"""kernel_edges 통과를 구간별로 나눠 잰다(구간마다 장치를 기다리므로 합은 실제 통과보다 조금 길다). Trn2 인스턴스에서 실행한다.

    NEURON_RT_VISIBLE_CORES=3 bash ~/nkidnn/remote/run.sh ~/nkidnn/remote/30b_edges_split.py
"""
import json
import os
import statistics
import sys
import time

import torch
import torch_neuronx  # noqa: F401
from safetensors.torch import load_file

sys.path.insert(0, os.path.expanduser("~/nkidnn/src"))
from nkidnn.kernels.attn_proj import attn_front_fm  # noqa: E402
from nkidnn.kernels.gemm import gemm_fm  # noqa: E402
from nkidnn.models import cosmos_predict2 as cp2  # noqa: E402
from nkidnn.models.runner import KernelDiT  # noqa: E402

OUT = os.path.expanduser("~/nkidnn/out")
MODEL = os.path.expanduser("~/models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors")


def main():
    ref = torch.load(os.path.join(OUT, "ref_128_b1.pt"))
    sd = cp2.strip_state_dict_prefix(load_file(MODEL))
    bf = torch.bfloat16
    x, t, ctx = ref["x"], ref["t"], ref["ctx"]
    acc = {}

    def tick(name, t0):
        acc.setdefault(name, []).append((time.perf_counter() - t0) * 1000)

    with torch.inference_mode():
        r = KernelDiT(cp2.build_model(sd, dtype=bf), chain="block", fused_cross=True, compile_edges=True,
                      kernel_edges=True).to("neuron")
        kv = r.prepare_context(ctx.to("neuron", bf).contiguous())
        for _ in range(3):
            r.forward_cpu(x, t, kv)
        sync = torch.neuron.synchronize
        for it in range(8):
            t_all = time.perf_counter()
            t0 = time.perf_counter(); patches_T, grid, crop = r.patchify_cpu(x); tick("1 patchify (cpu)", t0)
            t0 = time.perf_counter(); mod = r.timestep_modulation(t); tick("2 timestep cache lookup", t0)
            t0 = time.perf_counter(); pd = patches_T.to("neuron", bf).contiguous(); sync(); tick("3 upload patches", t0)
            t0 = time.perf_counter(); x_T = gemm_fm(pd, r.edge_embed_w); sync(); tick("4 embed kernel", t0)
            t0 = time.perf_counter(); x_T = r._blocks(x_T, 1, grid, mod[0], mod[1], mod[2], kv); sync(); tick("5 blocks", t0)
            t0 = time.perf_counter()
            y_T = attn_front_fm(x_T, mod[3], mod[4], wv_t=r.edge_final_w, layout="global", v_layout="feature",
                                eps=r.ref.final_layer.eps)
            y_T = y_T[0] if isinstance(y_T, (tuple, list)) else y_T
            sync(); tick("6 final kernel", t0)
            t0 = time.perf_counter(); y = y_T.cpu(); tick("7 download", t0)
            t0 = time.perf_counter()
            y = y[: r.final_features].float().t().reshape(1, -1, r.final_features)
            out = r.ref.unpatchify(y, grid)[:, :, :crop[0], :crop[1], :crop[2]]
            tick("8 unpatchify (cpu)", t0)
            tick("total (with waits)", t_all)
        t0 = time.perf_counter(); n = 8
        for _ in range(n):
            r.forward_cpu(x, t, kv)
        free = (time.perf_counter() - t0) * 1000 / n
    res = {k: round(statistics.median(v), 3) for k, v in acc.items()}
    res["forward_cpu free run"] = round(free, 3)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
