#!/usr/bin/env bash
# Trn2 인스턴스 제어와 접속. Windows의 Git Bash에서 실행한다.
#
#   bash scripts/trn2.sh status            인스턴스 상태와 공인 IP
#   bash scripts/trn2.sh ssh '<명령>'      인스턴스에서 명령 실행
#   bash scripts/trn2.sh put <로컬> <원격> 파일 올리기
#   bash scripts/trn2.sh get <원격> <로컬> 파일 내려받기
#   bash scripts/trn2.sh start             중지된 인스턴스 켜기
#   bash scripts/trn2.sh stop              인스턴스 중지 (종료가 아니다)
#   bash scripts/trn2.sh allow-my-ip       지금 PC의 공인 IP를 SSH 허용 목록에 추가
#
# 이 스크립트에는 종료(terminate)와 스팟 요청 취소가 없다. 스팟 요청을 취소하면
# 중지된 인스턴스가 삭제되고, 인스턴스를 종료하면 요청이 새 인스턴스를 띄운다.
set -euo pipefail
export MSYS_NO_PATHCONV=1

# AWS 프로필과 SSH 키 경로는 PC마다 다르다. scripts/trn2.local.env 에 둔다
# (trn2.local.env.example 참고, 커밋하지 않는 파일).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/trn2.local.env" ]; then
    . "$HERE/trn2.local.env"
fi
PROFILE="${NKIDNN_AWS_PROFILE:?NKIDNN_AWS_PROFILE is not set (see scripts/trn2.local.env.example)}"
REGION="${NKIDNN_REGION:-ap-southeast-4}"
NAME=nkidnn-trn2
SG_NAME=nkidnn-trn2-ssh
KEY="${NKIDNN_SSH_KEY:?NKIDNN_SSH_KEY is not set (see scripts/trn2.local.env.example)}"
KNOWN="${NKIDNN_KNOWN_HOSTS:-$HOME/.ssh/known_hosts_nkidnn_trn2}"
AWS="aws --profile $PROFILE --region $REGION"
SSH_OPTS=(-i "$KEY" -o "UserKnownHostsFile=$KNOWN" -o StrictHostKeyChecking=accept-new
          -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR)

iid() {
    $AWS ec2 describe-instances \
        --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
        --query "Reservations[].Instances[].InstanceId" --output text | tr -d '\r'
}

ip() {
    $AWS ec2 describe-instances --instance-ids "$(iid)" \
        --query "Reservations[0].Instances[0].PublicIpAddress" --output text | tr -d '\r'
}

cmd="${1:-}"
[ $# -gt 0 ] && shift
case "$cmd" in
    status)
        $AWS ec2 describe-instances --instance-ids "$(iid)" \
            --query "Reservations[0].Instances[0].[InstanceId,State.Name,PublicIpAddress,InstanceLifecycle]" --output text
        ;;
    ssh)
        ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" "$@"
        ;;
    put)
        scp "${SSH_OPTS[@]}" -r "$1" "ubuntu@$(ip):$2"
        ;;
    get)
        scp "${SSH_OPTS[@]}" -r "ubuntu@$(ip):$1" "$2"
        ;;
    start)
        id="$(iid)"
        $AWS ec2 start-instances --instance-ids "$id" --query "StartingInstances[].CurrentState.Name" --output text
        $AWS ec2 wait instance-running --instance-ids "$id"
        echo "running at $(ip)"
        ;;
    stop)
        id="$(iid)"
        $AWS ec2 stop-instances --instance-ids "$id" --query "StoppingInstances[].CurrentState.Name" --output text
        $AWS ec2 wait instance-stopped --instance-ids "$id"
        echo "stopped"
        ;;
    allow-my-ip)
        myip="$(curl -s https://checkip.amazonaws.com | tr -d '\r\n')"
        sg="$($AWS ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
            --query "SecurityGroups[0].GroupId" --output text | tr -d '\r')"
        $AWS ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 \
            --cidr "$myip/32" --query "Return" --output text
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
