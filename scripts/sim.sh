#!/usr/bin/env bash
# A Go2 in Isaac Sim with the sgn bridge, in a container of its own: private network and ROS domain, one GPU, so it does
# not meet other simulators on the machine. Only the bridge's port is open, to this machine.
#
#   scripts/sim.sh start [scene] [gpu]     scene: a Replica scan (room_2); gpu: index (2)
#   scripts/sim.sh log | stop
#
# SGN_SIM_DIR: a folder with code/ (a checkout of isaac-go2-ros2), and cache/, logs/, data/ (made here; the first start
# fills the shader cache and takes several minutes). SGN_REPLICA_ISAAC: the scans as USD. Image: SGN_SIM_IMAGE.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${SGN_SIM_NAME:-sgn-sim}
DIR=${SGN_SIM_DIR:-data/sim}
IMAGE=${SGN_SIM_IMAGE:-seanchangx/isaac-go2-ros2:humble}
SCENES=$(readlink -f "${SGN_REPLICA_ISAAC:-data/replica/isaac}")
PORT=${SGN_SIM_PORT:-5601}
NEED_MB=${SGN_SIM_NEED_MB:-9000}

case "${1:-}" in
start)
    SCENE=${2:-room_2}; GPU=${3:-2}
    DIR=$(readlink -f "$DIR")
    [ -f "$DIR/code/isaac_go2_ros2.py" ] || { echo "no simulator code in $DIR/code"; exit 1; }
    FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$FREE" -ge "$NEED_MB" ] || { echo "GPU $GPU has only $FREE MB free, the simulator needs about $NEED_MB"; exit 1; }
    mkdir -p "$DIR"/cache/{kit,ov,pip,glcache,computecache} "$DIR"/{logs,kit_logs,data,tmp}
    docker run -d --rm --name "$NAME" --log-opt max-size=20m --log-opt max-file=2 --gpus "device=$GPU" --cpus "${SGN_SIM_CPUS:-12}" -p "127.0.0.1:$PORT:5601" \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e OMNI_KIT_ALLOW_ROOT=1 -e NVIDIA_DRIVER_CAPABILITIES=all -e SERVER_IP=127.0.0.1 \
        -e ROS_DOMAIN_ID=77 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$DIR/cache/kit:/isaac-sim/kit/cache" -v "$DIR/cache/ov:/root/.cache/ov" -v "$DIR/cache/pip:/root/.cache/pip" \
        -v "$DIR/cache/glcache:/root/.cache/nvidia/GLCache" -v "$DIR/cache/computecache:/root/.nv/ComputeCache" \
        -v "$DIR/logs:/root/.nvidia-omniverse/logs" -v "$DIR/data:/root/.local/share/ov/data" \
        -v "$DIR/kit_logs:/isaac-sim/kit/logs" -v "$DIR/tmp:/tmp" \
        -v "$DIR/code:/home/ubuntu/isaac-go2-ros2" -v "$SCENES:/home/ubuntu/replica_scenes:ro" \
        -v "$PWD/ros2:/sgn/ros2:ro" -v "$PWD/sgn:/sgn/sgn:ro" --entrypoint bash "$IMAGE" -c '
            source /opt/ros/humble/setup.bash
            (while true; do /usr/bin/python3 /sgn/ros2/sgn_bridge.py --host 0.0.0.0; sleep 2; done) &
            source /home/ubuntu/miniconda3/etc/profile.d/conda.sh; conda activate isaaclab
            cd /home/ubuntu/isaac-go2-ros2
            exec python isaac_go2_ros2.py env_name=replica replica.scene='"$SCENE" >/dev/null
    echo "started $NAME: $SCENE on GPU $GPU, bridge on 127.0.0.1:$PORT (scripts/sim.sh log)" ;;
log) docker logs --tail "${2:-30}" "$NAME" 2>&1 | tr '\r' '\n' | tail -n "${2:-30}" ;;
stop) docker stop -t 5 "$NAME" ;;
*) sed -n 2,11p "$0"; exit 1 ;;
esac
