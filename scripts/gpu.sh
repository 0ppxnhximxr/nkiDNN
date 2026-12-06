#!/usr/bin/env bash
# GPU 기준 인스턴스 접속. Windows의 Git Bash에서 실행한다.
#
#   bash scripts/gpu.sh ssh '<명령>'            인스턴스에서 명령 실행
#   bash scripts/gpu.sh put <로컬> <원격>       파일 올리기
#   bash scripts/gpu.sh get <원격> <로컬>       파일 내려받기
#   bash scripts/gpu.sh job <이름> '<명령>'     백그라운드 실행(명령에 작은따옴표를 쓰지 않는다)
#   bash scripts/gpu.sh wait <이름> [분] [줄 수] 작업이 끝나기를 기다렸다가 종료 코드와 로그 끝을 본다
#
# GPU 인스턴스는 Trn2 출력과 견줄 기준(GPU FP32, GPU BF16)을 만드는 데만 쓴다.
# 인스턴스를 만들고 지우는 일은 여기서 하지 않는다. 주소와 키 경로는 PC마다 다르므로
# scripts/gpu.local.env 에 둔다(gpu.local.env.example 참고, 커밋하지 않는 파일).
set -euo pipefail
export MSYS_NO_PATHCONV=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/gpu.local.env" ]; then
    . "$HERE/gpu.local.env"
fi
HOST="${NKIDNN_GPU_HOST:?NKIDNN_GPU_HOST is not set (see scripts/gpu.local.env.example)}"
USER_="${NKIDNN_GPU_USER:-ubuntu}"
KEY="${NKIDNN_GPU_KEY:?NKIDNN_GPU_KEY is not set (see scripts/gpu.local.env.example)}"
KNOWN="${NKIDNN_GPU_KNOWN_HOSTS:-$HOME/.ssh/known_hosts_nkidnn_gpu}"
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o "UserKnownHostsFile=$KNOWN" -o StrictHostKeyChecking=accept-new
          -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR)
TARGET="$USER_@$HOST"

cmd="${1:-}"
[ $# -gt 0 ] && shift
case "$cmd" in
    ssh)
        ssh "${SSH_OPTS[@]}" "$TARGET" "$@"
        ;;
    put)
        scp "${SSH_OPTS[@]}" -r "$1" "$TARGET:$2"
        ;;
    get)
        scp "${SSH_OPTS[@]}" -r "$TARGET:$1" "$2"
        ;;
    job)
        name="$1"
        shift
        ssh "${SSH_OPTS[@]}" "$TARGET" "mkdir -p ~/nkidnn/logs; rm -f ~/nkidnn/logs/$name.done; nohup bash -c '( $* ) > ~/nkidnn/logs/$name.log 2>&1; echo \$? > ~/nkidnn/logs/$name.done' > /dev/null 2>&1 < /dev/null & echo started $name"
        ;;
    wait)
        name="$1"
        max_min="${2:-60}"
        for _ in $(seq 1 $((max_min * 3))); do
            if ssh "${SSH_OPTS[@]}" "$TARGET" "test -f ~/nkidnn/logs/$name.done"; then
                break
            fi
            sleep 20
        done
        ssh "${SSH_OPTS[@]}" "$TARGET" "echo \"exit code: \$(cat ~/nkidnn/logs/$name.done 2>/dev/null || echo still-running)\"; tail -n ${3:-80} ~/nkidnn/logs/$name.log"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
