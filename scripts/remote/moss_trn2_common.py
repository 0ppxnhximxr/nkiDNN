"""MOSS Trn2 점검 스크립트들(moss_trn2_*.py)의 공통 도우미. Trn2 인스턴스에서 쓴다.

경로(환경 변수로 바꿀 수 있다):
  MOSS_MODELS  ~/models/moss_image            공식 체크포인트(transformer/만 있으면 된다)
  MOSS_REF     ~/nkidnn/out/moss/ref          GPU 기준(R 트랙)에서 옮겨 온 조건(cond/c32, c16)과 캡처(img/<id>/capture.pt)
  MOSS_OUT     ~/nkidnn/out/moss              결과
  NKIDNN_SRC   ~/nkidnn/moss/src              우리 코드
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(os.path.expanduser(os.environ.get("NKIDNN_SRC", "~/nkidnn/moss/src")))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

MODELS = Path(os.path.expanduser(os.environ.get("MOSS_MODELS", "~/models/moss_image")))
REF = Path(os.path.expanduser(os.environ.get("MOSS_REF", "~/nkidnn/out/moss/ref")))
OUT = Path(os.path.expanduser(os.environ.get("MOSS_OUT", "~/nkidnn/out/moss")))
CAPTURE_ID = "p062_1024x1024_s1003"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tensor_sha256(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().cpu().contiguous()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes())
    return h.hexdigest()


def load_cond(kind, pid):
    """GPU 기준의 조건 파일(moss_common.save_cond 형식). 내용 해시를 확인한다. -> (embeds [L, 4096], dict)."""
    rec = torch.load(REF / "cond" / kind / f"{pid}.pt", map_location="cpu", weights_only=True)
    if tensor_sha256(rec["embeds"], rec["mask"]) != rec["content_sha256"]:
        raise RuntimeError(f"cond {kind}/{pid}: content hash mismatch")
    return rec["embeds"][0][rec["mask"][0]], rec


def load_capture(image_id=CAPTURE_ID):
    """GPU 통과 캡처: steps, timesteps [3], x [3, 1, 128, h, w], out[set][cond|uncond] [3, 1, 128, h, w]."""
    return torch.load(REF / "img" / image_id / "capture.pt", map_location="cpu", weights_only=True)


def rel_l2(a, b):
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    return float((a - b).norm() / b.norm())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    tmp.replace(path)


def load_ref(dtype=torch.bfloat16):
    from nkidnn.models.specs.moss_wiring import load_reference
    t0 = time.time()
    ref = load_reference(MODELS / "transformer", dtype=dtype)
    log(f"reference model {dtype} loaded in {time.time() - t0:.1f}s")
    return ref


def make_wiring(residual="fp32", constants="shared", buckets=None):
    """CPU에 기준 모델을 읽어 배선을 만든다(장치로는 호출자가 옮긴다). buckets: 텍스트 버킷(None이면 정확한 길이)."""
    from nkidnn.models.specs.moss_wiring import MossWiring
    ref = load_ref(torch.bfloat16)
    t0 = time.time()
    w = MossWiring(ref, residual=residual, constants=constants, buckets=buckets)
    log(f"wiring built in {time.time() - t0:.1f}s")
    return w


def kernel_files_hash():
    """nkidnn/kernels, spec, models/specs의 파이썬 파일 내용 해시(결과 기록용)."""
    h = hashlib.sha256()
    for sub in ("nkidnn/kernels", "nkidnn/spec", "nkidnn/models/specs", "nkidnn/models"):
        d = SRC / sub
        for p in sorted(d.glob("*.py")):
            h.update(str(p.relative_to(SRC)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()
