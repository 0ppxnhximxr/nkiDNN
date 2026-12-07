#!/usr/bin/env bash
# GPU 기준 인스턴스(Nvidia, Ubuntu)에 MOSS-Image 기준 환경을 만든다. GPU 인스턴스에서 실행한다.
#
#   bash ~/nkidnn/moss-ref/remote/gpu_setup_moss.sh [moss] [download] [verify] [te_ref]
#   (작업 트리의 scripts/remote/를 ~/nkidnn/moss-ref/remote/에 올린 뒤. 인자가 없으면 전부)
#
# moss      ~/venvs/moss: 공식 파이프라인(diffusers) + 텍스트 인코더(transformers). Anima 환경과 따로 둔다.
# download  공개 저장소 OpenMOSS-Team/MOSS-Image-Base(Apache-2.0, 로그인 불필요)를 커밋 고정으로
#           ~/models/moss_image/에 받는다(텍스트 인코더 사본 text_encoder/ 포함). ~/models/moss-image-base는
#           같은 폴더를 가리키는 링크다.
# verify    받은 파일 전부를 허브 메타데이터(LFS sha256, 작은 파일은 git blob sha1)와 대조하고, 다 맞으면
#           ~/models/moss_image/DOWNLOAD_COMPLETE와 VERIFIED.json을 쓴다. 이 표시가 없으면 받기가
#           끝나지 않았거나 깨진 것이다(받는 동안 hf는 .cache/ 아래 .incomplete 파일에 쓴다).
# te_ref    ~/venvs/te_ref: 텍스트 인코더 기준(C32, C16) 전용. torch 2.14.0 + transformers 5.26.0만.
#           T 트랙도 같은 환경을 쓴다. moss 환경과 torch·transformers 판이 같다.
#
# 버전 고정의 근거:
#   torch 2.14.0         Trn2 인스턴스와 Anima GPU 환경과 같다.
#   transformers 5.26.0  Trn2 인스턴스(~/venvs/anima)와 같다(판정 22). 텍스트 인코더 조사가 이 판이다.
#   diffusers 0.43.0     요구는 >= 0.38. 공식 constraints-mac.txt의 0.41.0은 huggingface-hub < 2.0을 요구해
#                        transformers 5.26.0(hub >= 2.4)과 함께 깔리지 않는다. 그래서 둘을 함께 받는 최신판.
#   accelerate 1.16.0, safetensors 0.8.0  요구(>= 1.10, >= 0.6)를 만족하는 최신판.
# flash-linear-attention(fla), causal-conv1d는 깔지 않는다. 깔려 있으면 transformers가 GDN·conv1d를 그
# 커널로 바꿔 수치가 torch 경로와 달라진다(공식 의존성에도 없다). find_spec으로 확인하고 있으면 실패한다.
# kernels(허브 커널 적재기)는 transformers 5.26.0의 필수 의존성이라 깔린다. 실행 스크립트는
# HF_HUB_OFFLINE=1로 돌려 허브에서 커널을 받아 오지 못하게 한다(moss_common.py).
set -euo pipefail

REPO=OpenMOSS-Team/MOSS-Image-Base
REV=85975793d8b3d432f1b6e27f352abaa4c2a4c0d3
VENV=~/venvs/moss
TEVENV=~/venvs/te_ref
MODELS=~/models/moss_image
STEPS="${*:-moss download verify te_ref}"
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }

mkdir -p ~/nkidnn/out/moss_ref ~/nkidnn/logs ~/models

FLA_CHECK='
import importlib.util, sys
found = {m: importlib.util.find_spec(m) is not None for m in ("fla", "causal_conv1d")}
print("find_spec", found)
sys.exit(1 if any(found.values()) else 0)
'

if has moss; then
    [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q "torch==2.14.0"
    "$VENV/bin/pip" install -q "diffusers==0.43.0" "transformers==5.26.0" "accelerate==1.16.0" \
        "safetensors==0.8.0" "huggingface_hub[cli]" pillow numpy
    "$VENV/bin/python" -c "$FLA_CHECK"
fi

if has te_ref; then
    [ -x "$TEVENV/bin/python" ] || python3 -m venv "$TEVENV"
    "$TEVENV/bin/pip" install -q --upgrade pip
    "$TEVENV/bin/pip" install -q "torch==2.14.0"
    "$TEVENV/bin/pip" install -q "transformers==5.26.0" "safetensors==0.8.0" numpy
    "$TEVENV/bin/python" -c "$FLA_CHECK"
    "$TEVENV/bin/python" -c "import torch, transformers, tokenizers, safetensors; print('te_ref torch', torch.__version__, 'transformers', transformers.__version__, 'tokenizers', tokenizers.__version__, 'safetensors', safetensors.__version__)"
fi

if has download; then
    # 그림 자산은 받지 않는다. 나머지(파이프라인 코드, 설정, 토크나이저, 가중치 셋)는 전부.
    rm -f "$MODELS/DOWNLOAD_COMPLETE"
    "$VENV/bin/hf" download "$REPO" --revision "$REV" --exclude "assets/*" --local-dir "$MODELS" > /dev/null
    [ -e ~/models/moss-image-base ] || ln -s "$MODELS" ~/models/moss-image-base
fi

VERIFY='
import hashlib, json, os, sys, time
from huggingface_hub import HfApi
repo, rev, root = os.environ["REPO"], os.environ["REV"], os.path.expanduser(os.environ["MODELS"])
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
rows, bad = [], []
for s in info.siblings:
    if s.rfilename.startswith("assets/"):
        continue
    path = os.path.join(root, s.rfilename)
    if not os.path.isfile(path):
        bad.append([s.rfilename, "missing"])
        continue
    size = os.path.getsize(path)
    if s.lfs is not None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        ok = size == s.lfs.size and h.hexdigest() == s.lfs.sha256
        rows.append({"file": s.rfilename, "size": size, "sha256": h.hexdigest(), "ok": ok})
    else:
        data = open(path, "rb").read()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        ok = blob == s.blob_id
        rows.append({"file": s.rfilename, "size": size, "git_blob_sha1": blob, "ok": ok})
    if not ok:
        bad.append([s.rfilename, "hash mismatch"])
res = {"repo": repo, "revision": rev, "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "files": rows, "bad": bad, "complete": not bad}
json.dump(res, open(os.path.join(root, "VERIFIED.json"), "w"), indent=1)
for r in rows:
    print(("ok  " if r["ok"] else "BAD ") + "%12d  %s" % (r["size"], r["file"]))
print("bad:", bad)
sys.exit(1 if bad else 0)
'

if has verify; then
    rm -f "$MODELS/DOWNLOAD_COMPLETE"
    REPO="$REPO" REV="$REV" MODELS="$MODELS" HF_HUB_OFFLINE=0 "$VENV/bin/python" -c "$VERIFY"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$MODELS/DOWNLOAD_COMPLETE"
    echo "verified: $MODELS (DOWNLOAD_COMPLETE written)"
    echo "== LICENSE (head)"
    head -n 5 "$MODELS/LICENSE"
    echo "== pipeline_moss_image.py sha256 (root, transformer/, scheduler/)"
    sha256sum "$MODELS/pipeline_moss_image.py" "$MODELS/transformer/pipeline_moss_image.py" \
        "$MODELS/scheduler/pipeline_moss_image.py"
fi

if has moss; then
    echo "== versions (moss)"
    "$VENV/bin/python" - <<'EOF'
import sys
import torch, diffusers, transformers, accelerate, safetensors, tokenizers, huggingface_hub, numpy, PIL, kernels
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(),
      "available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
for m in (diffusers, transformers, accelerate, safetensors, tokenizers, huggingface_hub, numpy, PIL, kernels):
    print(m.__name__, getattr(m, "__version__", "?"))
EOF
fi
echo "setup done: $STEPS"
