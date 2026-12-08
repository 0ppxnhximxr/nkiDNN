#!/usr/bin/env bash
# 로컬에서 실행한다(Git Bash). 워크트리의 nkidnn/, scripts/, comfyui/를 인스턴스의 ~/nkidnn/comfy/tree로 올린다.
#   bash scripts/remote/comfy_sync_tree.sh
# 그 트리를 쓰는 프로세스(사슬, ComfyUI 서버: 환경의 NKIDNN_SRC로 찾는다)가 있으면 바꾸지 않는다(nkidnn은 import한 뒤
# 소스가 바뀌면 SourceChangedError를 낸다). 공유 소스(~/nkidnn/src, ~/nkidnn/remote)는 건드리지 않는다.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
# trn2.sh의 PC별 설정(scripts/trn2.local.env)은 주 작업 폴더에만 있다. 워크트리에서 부르면 주 작업 폴더의 trn2.sh를 쓴다.
main_repo="${NKIDNN_MAIN_REPO:-$(git -C "$repo" worktree list --porcelain | sed -n '1s/^worktree //p')}"
tmp="$(mktemp -d)"
tar -C "$repo" --exclude='__pycache__' -cf "$tmp/tree.tar" nkidnn scripts comfyui
cat > "$tmp/swap.sh" <<'EOF'
set -e
cd ~/nkidnn/comfy
tree="$HOME/nkidnn/comfy/tree"
busy="$(pgrep -f "[n]kidnn/comfy/tree/" || true) $(grep -l -a "NKIDNN_SRC=$tree" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3 | tr '\n' ' ')"
if [ -n "${busy// /}" ]; then
    echo "processes use $tree ($busy); not replacing" >&2
    exit 3
fi
rm -rf tree.new
mkdir tree.new
tar -C tree.new -xf tree.tar
rm -rf tree
mv tree.new tree
echo "synced $(find tree -name '*.py' | wc -l) py files"
EOF
(cd "$main_repo" && bash scripts/trn2.sh put "$tmp/tree.tar" /home/ubuntu/nkidnn/comfy/tree.tar >/dev/null)
(cd "$main_repo" && bash scripts/trn2.sh put "$tmp/swap.sh" /home/ubuntu/nkidnn/comfy/swap.sh >/dev/null)
(cd "$main_repo" && bash scripts/trn2.sh ssh 'bash ~/nkidnn/comfy/swap.sh')
rm -rf "$tmp"
