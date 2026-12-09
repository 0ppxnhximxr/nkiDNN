#!/usr/bin/env bash
# Trn2 인스턴스 제어와 접속. Windows의 Git Bash에서 실행한다.
#
#   bash scripts/trn2.sh status            인스턴스 상태와 공인 IP
#   bash scripts/trn2.sh ssh '<명령>'      인스턴스에서 명령 실행
#   bash scripts/trn2.sh put <로컬> <원격> 파일 올리기
#   bash scripts/trn2.sh get <원격> <로컬> 파일 내려받기
#   bash scripts/trn2.sh start             중지된 인스턴스 켜기
#   bash scripts/trn2.sh stop              인스턴스 중지 (종료가 아니다)
#   bash scripts/trn2.sh tunnel [포트]     인스턴스의 127.0.0.1:<포트>를 이 PC의 같은 포트로 잇는다(ComfyUI 등)
#   bash scripts/trn2.sh allow-my-ip       지금 PC의 공인 IP를 SSH 허용 목록에 추가
#   bash scripts/trn2.sh clone             기준 인스턴스와 같은 설정으로 스팟 인스턴스를 하나 더 띄운다
#
# 다른 인스턴스를 다룰 때는 NKIDNN_INSTANCE_NAME=<이름> 을 앞에 붙인다(기본값 nkidnn-trn2).
# clone은 그 이름으로 새 인스턴스를 만든다. 인스턴스를 늘리는 일이므로 사용자에게 먼저 묻는다.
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
BASE_NAME=nkidnn-trn2
NAME="${NKIDNN_INSTANCE_NAME:-$BASE_NAME}"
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
    job)
        # job <이름> '<명령>': 인스턴스에서 백그라운드로 실행한다. 명령에 작은따옴표를 쓰지 않는다.
        name="$1"
        shift
        ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" "mkdir -p ~/nkidnn/logs; rm -f ~/nkidnn/logs/$name.done; nohup bash -c '( $* ) > ~/nkidnn/logs/$name.log 2>&1; echo \$? > ~/nkidnn/logs/$name.done' > /dev/null 2>&1 < /dev/null & echo started $name"
        ;;
    wait)
        # wait <이름> [최대 분] [출력할 줄 수]: 작업이 끝날 때까지 기다렸다가 종료 코드와 로그 끝을 보여 준다.
        name="$1"
        max_min="${2:-60}"
        host="ubuntu@$(ip)"
        for _ in $(seq 1 $((max_min * 3))); do
            if ssh "${SSH_OPTS[@]}" "$host" "test -f ~/nkidnn/logs/$name.done"; then
                break
            fi
            sleep 20
        done
        ssh "${SSH_OPTS[@]}" "$host" "echo \"exit code: \$(cat ~/nkidnn/logs/$name.done 2>/dev/null || echo still-running)\"; tail -n ${3:-80} ~/nkidnn/logs/$name.log"
        ;;
    tunnel)
        # tunnel [로컬 포트] [원격 포트]: 인스턴스 안에서만 열린 서버(127.0.0.1)를 이 PC의 127.0.0.1로 잇는다.
        # 보안 그룹에 포트를 더 열지 않는다. 떠 있는 동안만 이어지고 Ctrl+C로 끊는다.
        lport="${1:-8188}"
        rport="${2:-$lport}"
        echo "http://127.0.0.1:$lport  (Ctrl+C to close)"
        ssh "${SSH_OPTS[@]}" -N -o ExitOnForwardFailure=yes -L "127.0.0.1:$lport:127.0.0.1:$rport" "ubuntu@$(ip)"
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
    clone)
        # 기준 인스턴스의 이미지, 서브넷, 보안 그룹, 키, 디스크 크기를 그대로 쓴다. 스팟 요청은 기준과 같이
        # persistent, 중단 동작 stop이다(중지했다가 다시 켤 수 있다).
        [ "$NAME" != "$BASE_NAME" ] || { echo "set NKIDNN_INSTANCE_NAME to a new name"; exit 1; }
        [ -z "$(iid)" ] || { echo "instance $NAME already exists"; exit 1; }
        read -r ami subnet sg key itype vol dev <<< "$($AWS ec2 describe-instances \
            --filters "Name=tag:Name,Values=$BASE_NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
            --query "Reservations[0].Instances[0].[ImageId,SubnetId,SecurityGroups[0].GroupId,KeyName,InstanceType,BlockDeviceMappings[0].Ebs.VolumeId,BlockDeviceMappings[0].DeviceName]" \
            --output text | tr -d '\r')"
        read -r vsize vtype <<< "$($AWS ec2 describe-volumes --volume-ids "$vol" \
            --query "Volumes[0].[Size,VolumeType]" --output text | tr -d '\r')"
        $AWS ec2 run-instances --image-id "$ami" --instance-type "$itype" --key-name "$key" \
            --subnet-id "$subnet" --security-group-ids "$sg" \
            --block-device-mappings "[{\"DeviceName\":\"$dev\",\"Ebs\":{\"VolumeSize\":$vsize,\"VolumeType\":\"$vtype\",\"DeleteOnTermination\":true}}]" \
            --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"persistent","InstanceInterruptionBehavior":"stop"}}' \
            --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" "ResourceType=volume,Tags=[{Key=Name,Value=$NAME}]" \
            --query "Instances[0].State.Name" --output text
        $AWS ec2 wait instance-running --instance-ids "$(iid)"
        echo "running ($itype, $vsize GB $vtype)"
        ;;
    allow-my-ip)
        myip="$(curl -s https://checkip.amazonaws.com | tr -d '\r\n')"
        sg="$($AWS ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
            --query "SecurityGroups[0].GroupId" --output text | tr -d '\r')"
        $AWS ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 \
            --cidr "$myip/32" --query "Return" --output text
        ;;
    *)
        sed -n '2,13p' "$0"
        exit 1
        ;;
esac
