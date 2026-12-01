#!/usr/bin/env bash
SPARK_BASE="${SPARK_BASE:-$HOME}"
HY4_PIP_NCCL=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
ROCE_BACKEND="${ROCE_BACKEND:-sparknet}"
NCCL_BIDIR_SO="${NCCL_BIDIR_SO:-${SPARK_BASE}/dgx-spark-networking/build/nccl/libnccl.so.2}"
CACHE_ROOT="${CACHE_ROOT:-${KIMI_ROOT}/.cache}"

if [ "${ROCE_BACKEND}" = "sparknet" ] && [ -f "${NCCL_BIDIR_SO}" ]; then
    RING_DOCKER_ARGS="--device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 \
 -v ${NCCL_BIDIR_SO}:${HY4_PIP_NCCL}:ro \
 -e NCCL_ALGO=Ring -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0 \
 -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 \
 -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_RUNTIME_CONNECT=1 \
 -e NCCL_PAT_ENABLE=0 -e NCCL_NVLS_ENABLE=0 -e NCCL_COLLNET_ENABLE=0 -e NCCL_MNNVL_ENABLE=0 \
 -e NCCL_RMA_DISABLE=1 -e NCCL_GIN_ENABLE=0 \
 -e NCCL_IB_HCA==roceP2p1s0f0,roceP2p1s0f1,rocep1s0f0,rocep1s0f1 \
 -e NCCL_IB_MERGE_NICS=1 -e NCCL_CROSS_NIC=1 \
 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ROCE_VERSION_NUM=2 \
 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
 -e NCCL_IGNORE_CPU_AFFINITY=1 \
 -e NCCL_MIN_NCHANNELS=${NCCL_NCH:-4} -e NCCL_MAX_NCHANNELS=${NCCL_NCH:-4} \
 -e NCCL_SWITCHLESS_BIDIRECTIONAL=${NCCL_BIDIR:-2} \
 -e NCCL_MIN_TRAFFIC_PER_CHANNEL=${NCCL_MIN_TRAFFIC:-512} \
 -e 'NCCL_THREAD_THRESHOLDS=-2 -2 -2 1 1 1' \
 -e NCCL_BUFFSIZE=${NCCL_BUFF:-4194304} -e NCCL_LL128_BUFFSIZE=262144 \
 -e 'NCCL_PROTO=${NCCL_PROTO_SET:-^LL128}' \
 -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
 -e NCCL_SOCKET_IFNAME==ring0 -e GLOO_SOCKET_IFNAME=ring0 -e TP_SOCKET_IFNAME=ring0 -e GLOO_DISABLE_IPV6=1"

    ROCE_DOCKER_ARGS="-v ${SPARK_BASE}/dgx-spark-networking/sparknet:/opt/sparknet/sparknet:ro \
 -v ${CACHE_ROOT}/sparknet_cache:/sparknet_cache \
 -v ${CACHE_ROOT}/triton_cache:/root/.triton/cache \
 -v ${CACHE_ROOT}/sglang_cache:/root/.cache/sglang \
 -v ${CACHE_ROOT}/flashinfer_cache:/root/.cache/flashinfer \
 -e PYTHONPATH=/opt/sparknet \
 -e SPARKNET_ROCE_CACHE_DIR=/sparknet_cache \
 -e SPARKNET_ROCE_TOPOLOGY=${SPARKNET_TOPOLOGY:-ring4} \
 -e SPARKNET_ROCE_PROXY_CPU=${SPARKNET_PROXY_CPU:-fast} \
 -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=${ROCE_DISPATCH_MAX:-1048576} \
 -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=${ROCE_MAX:-2097152} \
 -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=${ROCE_GATHER:-2097152} \
 -e SPARKNET_ROCE_TIMEOUT_MS=${SPARKNET_TIMEOUT_MS:-120000} \
 -e SGLANG_ROCE_MODULE=sparknet.oneshot \
 -e TRITON_CACHE_DIR=/root/.triton/cache \
 -e FLASHINFER_WORKSPACE_BASE=/root/.cache/flashinfer"
else
    RING_DOCKER_ARGS="--device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 \
 -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 \
 -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1 -e NCCL_IB_GID_INDEX=3 \
 -e NCCL_ALGO=Ring -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
 -e NCCL_MIN_NCHANNELS=${NCCL_NCH:-4} -e NCCL_MAX_NCHANNELS=${NCCL_NCH:-4} \
 -e NCCL_BUFFSIZE=${NCCL_BUFF:-4194304} -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
 -e NCCL_SOCKET_IFNAME=ring0 -e GLOO_SOCKET_IFNAME=ring0 -e TP_SOCKET_IFNAME=ring0 -e GLOO_DISABLE_IPV6=1"

    ROCE_DOCKER_ARGS="-v ${CACHE_ROOT}/triton_cache:/root/.triton/cache \
 -v ${CACHE_ROOT}/sglang_cache:/root/.cache/sglang \
 -v ${CACHE_ROOT}/flashinfer_cache:/root/.cache/flashinfer \
 -e TRITON_CACHE_DIR=/root/.triton/cache \
 -e FLASHINFER_WORKSPACE_BASE=/root/.cache/flashinfer"
fi

sparknet_rank_env() {
    local rank="$1" host="$2" world="${3:-4}"
    if [ "${ROCE_BACKEND}" != "sparknet" ] || [ ! -f "${NCCL_BIDIR_SO}" ]; then
        return 0
    fi
    local next_r=$(( (rank + 1) % world ))
    local prev_r=$(( (rank + world - 1) % world ))
    local peer_json="{\"${prev_r}\":[\"rocep1s0f1\",\"roceP2p1s0f1\"],\"${next_r}\":[\"rocep1s0f0\",\"roceP2p1s0f0\"]}"
    local sub_json=""
    case "$host" in
        rk3) sub_json='{"rocep1s0f0":"10.10.4.0/24","roceP2p1s0f0":"10.10.5.0/24","rocep1s0f1":"10.10.2.0/24","roceP2p1s0f1":"10.10.3.0/24"}' ;;
        rk4) sub_json='{"rocep1s0f0":"10.10.6.0/24","roceP2p1s0f0":"10.10.7.0/24","rocep1s0f1":"10.10.4.0/24","roceP2p1s0f1":"10.10.5.0/24"}' ;;
        rk1) sub_json='{"rocep1s0f0":"10.10.0.0/24","roceP2p1s0f0":"10.10.1.0/24","rocep1s0f1":"10.10.6.0/24","roceP2p1s0f1":"10.10.7.0/24"}' ;;
        rk2) sub_json='{"rocep1s0f0":"10.10.2.0/24","roceP2p1s0f0":"10.10.3.0/24","rocep1s0f1":"10.10.0.0/24","roceP2p1s0f1":"10.10.1.0/24"}' ;;
    esac
    if [ -n "$sub_json" ]; then
        printf -- "-e 'SPARKNET_ROCE_PEER_HCAS=%s' -e 'SPARKNET_ROCE_SUBNETS=%s'" "$peer_json" "$sub_json"
    fi
}
