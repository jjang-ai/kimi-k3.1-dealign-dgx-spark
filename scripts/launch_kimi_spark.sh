#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-start}"
PROFILE="${2:-4x-kimi-dflash2-vl}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIMI_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMG="${IMG:-lmsysorg/sglang:hy4}"
MODEL_HOST="${MODEL_HOST:-${HOME}/models/Kimi-K3.1-Pro-CYBER-JANGT}"
LOGS="${LOGS:-${KIMI_ROOT}/logs}"
PROF_DIR="${PROF_DIR:-${KIMI_ROOT}/prof}"

read -r -a HOST_LIST <<< "${HOSTS:-rk2 rk3 rk4 rk1}"
N=${#HOST_LIST[@]}
HEAD="${HOST_LIST[0]}"
case "$HEAD" in
    rk3) DEFAULT_MASTER="10.10.100.3" ;;
    rk4) DEFAULT_MASTER="10.10.100.4" ;;
    rk2) DEFAULT_MASTER="10.10.100.2" ;;
    *)   DEFAULT_MASTER="10.10.100.1" ;;
esac
MASTER="${MASTER:-$DEFAULT_MASTER}"
PORT="${PORT:-29500}"
HTTP="${HTTP:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-kimi-k3.1-pro-cyber-jangt}"
LOCAL_HOST="$(hostname -s)"

source "${SCRIPT_DIR}/ring_env.sh"

ROCE_AR="${ROCE_AR:-1}"
UMA_FADVISE="${UMA_FADVISE:-1}"
INPROC_DETOK="${INPROC_DETOK:-1}"
KIMI_ONLINE_NVFP4="${KIMI_ONLINE_NVFP4:-all}"
KIMI_DFLASH2_Q8="${KIMI_DFLASH2_Q8:-1}"
KIMI_DFLASH2_NVFP4="${KIMI_DFLASH2_NVFP4:-0}"
KIMI_JANGT_TP_SPLIT_REPL="${KIMI_JANGT_TP_SPLIT_REPL:-1}"
KIMI_SPLIT_QKV_A="${KIMI_SPLIT_QKV_A:-0}"
KIMI_L2PF="${KIMI_L2PF:-0}"
KIMI_L2PF_FFN_MB="${KIMI_L2PF_FFN_MB:-10}"
KIMI_L2PF_NEXT_MB="${KIMI_L2PF_NEXT_MB:-12}"
KIMI_L2PF_GRID="${KIMI_L2PF_GRID:-2}"
KIMI_L2PF_CHUNK="${KIMI_L2PF_CHUNK:-65536}"
KIMI_L2PF_PACE_NS="${KIMI_L2PF_PACE_NS:-200}"
DFLASH_DRAFT_TOKENS="${DFLASH_DRAFT_TOKENS:-5}"
DFLASH_WINDOW="${DFLASH_WINDOW:-1024}"
KIMI_FUSED_ATTN_RES="${KIMI_FUSED_ATTN_RES:-1}"
RAGGED_VERIFY_MODE="${RAGGED_VERIFY_MODE:-static}"
MAMBA_RATIO="${MAMBA_RATIO:-0.05}"
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-bfloat16}"
ENABLE_PROFILER="${ENABLE_PROFILER:-0}"

if [ "${KIMI_ONLINE_NVFP4}" = "0" ] || [ "${KIMI_ONLINE_NVFP4}" = "off" ]; then
    if [[ "$PROFILE" == *dflash2* ]]; then
        DEFAULT_CTX=131072
        DEFAULT_MAMBA_SLOTS=$(( DFLASH_DRAFT_TOKENS * ${MAXREQ_OVERRIDE:-1} + 2 ))
    else
        DEFAULT_CTX=163840
        DEFAULT_MAMBA_SLOTS=12
    fi
else
    if [[ "$PROFILE" == *dflash2-text* ]]; then
        DEFAULT_CTX=212992
        DEFAULT_MAMBA_SLOTS=$(( DFLASH_DRAFT_TOKENS * ${MAXREQ_OVERRIDE:-1} + 2 ))
    elif [[ "$PROFILE" == *dflash2* ]]; then
        DEFAULT_CTX=114688
        DEFAULT_MAMBA_SLOTS=$(( DFLASH_DRAFT_TOKENS * ${MAXREQ_OVERRIDE:-1} + 2 ))
    elif [[ "$PROFILE" == *ar-text* ]]; then
        DEFAULT_CTX=327680
        DEFAULT_MAMBA_SLOTS=16
    else
        DEFAULT_CTX=262144
        DEFAULT_MAMBA_SLOTS=16
    fi
fi

SPEC_ARGS=""
KV_DTYPE="${KV_DTYPE_OVERRIDE:-fp8_e4m3}"
LANGUAGE_ONLY="${LANGUAGE_ONLY:-0}"
MEMFRAC="${MEMFRAC_OVERRIDE:-0.935}"
CTX="${CTX_OVERRIDE:-$DEFAULT_CTX}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS_OVERRIDE:-$CTX}"
MAX_MAMBA_SLOTS="${MAX_MAMBA_SLOTS_OVERRIDE:-$DEFAULT_MAMBA_SLOTS}"
MAXREQ="${MAXREQ_OVERRIDE:-4}"
CHUNK="${CHUNK_OVERRIDE:-2048}"
GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:-}"

case "$PROFILE" in
    4x-kimi-dflash2-vl)
        SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path /model/dflash2 --speculative-num-draft-tokens ${DFLASH_DRAFT_TOKENS} --speculative-draft-attention-backend triton"
        LANGUAGE_ONLY="${LANGUAGE_ONLY_OVERRIDE:-0}"
        MAXREQ="${MAXREQ_OVERRIDE:-1}"
        GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:---cuda-graph-backend-decode full --cuda-graph-max-bs-decode ${MAXREQ} --cuda-graph-backend-prefill disabled}"
        ;;
    4x-kimi-dflash2-text)
        SPEC_ARGS="--speculative-algorithm DFLASH --speculative-draft-model-path /model/dflash2 --speculative-num-draft-tokens ${DFLASH_DRAFT_TOKENS} --speculative-draft-attention-backend triton"
        LANGUAGE_ONLY="${LANGUAGE_ONLY_OVERRIDE:-1}"
        MAXREQ="${MAXREQ_OVERRIDE:-1}"
        GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:---cuda-graph-backend-decode full --cuda-graph-max-bs-decode ${MAXREQ} --cuda-graph-backend-prefill disabled}"
        ;;
    4x-kimi-ar-vl)
        SPEC_ARGS=""
        LANGUAGE_ONLY="${LANGUAGE_ONLY_OVERRIDE:-0}"
        MAXREQ="${MAXREQ_OVERRIDE:-8}"
        GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:---cuda-graph-backend-decode full --cuda-graph-max-bs-decode 8 --cuda-graph-backend-prefill disabled}"
        ;;
    4x-kimi-ar-text)
        SPEC_ARGS=""
        LANGUAGE_ONLY="${LANGUAGE_ONLY_OVERRIDE:-1}"
        MAXREQ="${MAXREQ_OVERRIDE:-8}"
        GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:---cuda-graph-backend-decode full --cuda-graph-max-bs-decode 8 --cuda-graph-backend-prefill disabled}"
        ;;
    4x-kimi-dcp4-512k-vl)
        SPEC_ARGS=""
        LANGUAGE_ONLY="${LANGUAGE_ONLY_OVERRIDE:-0}"
        MEMFRAC="${MEMFRAC_OVERRIDE:-0.922}"
        CTX="${CTX_OVERRIDE:-524288}"
        MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS_OVERRIDE:-$CTX}"
        MAX_MAMBA_SLOTS="${MAX_MAMBA_SLOTS_OVERRIDE:-16}"
        MAXREQ="${MAXREQ_OVERRIDE:-12}"
        GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:---cuda-graph-backend-decode full --cuda-graph-max-bs-decode 8 --cuda-graph-backend-prefill disabled}"
        EXTRA_ARGS="--dcp-size 4 --dcp-comm-backend ag_rs ${EXTRA_ARGS:-}"
        ;;
    4x-kimi-dcp4-512k-text)
        SPEC_ARGS=""
        LANGUAGE_ONLY="${LANGUAGE_ONLY_OVERRIDE:-1}"
        MEMFRAC="${MEMFRAC_OVERRIDE:-0.922}"
        CTX="${CTX_OVERRIDE:-524288}"
        MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS_OVERRIDE:-$CTX}"
        MAX_MAMBA_SLOTS="${MAX_MAMBA_SLOTS_OVERRIDE:-16}"
        MAXREQ="${MAXREQ_OVERRIDE:-12}"
        GRAPH_ARGS="${GRAPH_ARGS_OVERRIDE:---cuda-graph-backend-decode full --cuda-graph-max-bs-decode 8 --cuda-graph-backend-prefill disabled}"
        EXTRA_ARGS="--dcp-size 4 --dcp-comm-backend ag_rs ${EXTRA_ARGS:-}"
        ;;
    *)
        echo "Unknown profile: $PROFILE" >&2
        exit 1
        ;;
esac

LOADER_CFG_JSON='{"enable_multithread_load":false}'
if [ "${LANGUAGE_ONLY}" = "1" ]; then
    MODEL_OVERRIDE_JSON='{"language_only":true}'
    MM_ARGS="--disable-multimodal"
else
    MODEL_OVERRIDE_JSON='{}'
    MM_ARGS="--mm-attention-backend ${MM_ATTN_BACKEND:-sdpa} --mm-preprocess-cache-size-mb ${MM_CACHE_MB:-16}"
fi

FABRIC_ARGS="${RING_DOCKER_ARGS} ${ROCE_DOCKER_ARGS} \
 -e SGLANG_ROCE_ALLREDUCE=${ROCE_AR} \
 -e SGLANG_ROCE_MAX_SIZE=${ROCE_MAX:-2097152} \
 -e SGLANG_ROCE_GATHER=${ROCE_GATHER:-2097152}"

on_host() {
    if [ "$1" = "$LOCAL_HOST" ]; then shift; bash -c "$*"; else local h=$1; shift; ssh -n "$h" "$*"; fi
}

stop_all() {
    echo "=== Stopping sglang-kimi-spark on ${HOST_LIST[*]} ==="
    for n in "${HOST_LIST[@]}"; do
        on_host "$n" "docker ps -a --filter name=sglang-kimi-spark --format '{{.ID}}' | xargs -r docker rm -f" >/dev/null 2>&1 || true
    done
}

status_all() {
    for n in "${HOST_LIST[@]}"; do
        echo -n "$n: "
        on_host "$n" "docker ps --filter name=sglang-kimi-spark --format '{{.Names}} {{.Status}}' | tr '\n' ' '; free -h | awk '/Mem:/ {printf \"[avail=%s used=%s]\", \$7, \$3}'; echo"
    done
    curl -s --max-time 3 "http://${MASTER}:${HTTP}/health" && echo " [API HEALTHY at http://${MASTER}:${HTTP}]" || echo "[API NOT READY]"
}

start_node() {
    local rank=$1 host=$2
    local LOG="${LOGS}/sglang_rank${rank}.log"
    local PROF_ARGS=""
    local PROF_CLI=""
    if [ "${ENABLE_PROFILER}" = "1" ]; then
        PROF_ARGS="-v ${PROF_DIR}:/prof -e SGLANG_TORCH_PROFILER_DIR=/prof"
        PROF_CLI="--enable-profiling"
    fi
    local NODE_ROCE_ENV
    NODE_ROCE_ENV="$(sparknet_rank_env "$rank" "$host" "$N")"
    local CPUSET_ARG="--cpuset-cpus=${SGLANG_CPUSET_CPUS:-5-9,15-19}"

    local CMD="docker run --rm --name sglang-kimi-spark-rank${rank} \
        --gpus all --memory=116g --memory-swap=116g ${CPUSET_ARG} --network host --ipc host --shm-size=16g \
        -v ${MODEL_HOST}:/model:ro \
        -v ${KIMI_ROOT}:/kimi_patch:ro \
        ${PROF_ARGS} \
        ${FABRIC_ARGS} ${NODE_ROCE_ENV} \
        -e NCCL_DEBUG=WARN \
        -e PYTHONFAULTHANDLER=1 \
        -e PYTHONUNBUFFERED=1 \
        -e CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING:-0} \
        -e KIMI_FUSED_ATTN_RES=${KIMI_FUSED_ATTN_RES} \
        -e MALLOC_ARENA_MAX=2 \
        -e MALLOC_MMAP_THRESHOLD_=1048576 \
        -e TORCH_COMPILE_DISABLE=1 \
        -e PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-garbage_collection_threshold:0.6} \
        -e SGLANG_ENABLE_MLP_SYNC_METADATA_FILL=1 \
        -e SGLANG_DSA_FUSE_TOPK=1 \
        -e SGLANG_OPT_FUSED_KDA_VERIFY=1 \
        -e SGLANG_OPT_DFLASH_TP_AUX_FC=1 \
        -e SGLANG_SPEC_TP_SYNC=all \
        -e SGLANG_RAGGED_VERIFY_MODE=${RAGGED_VERIFY_MODE} \
        -e SGLANG_WARMUP_BF16_GEMM_MAX_M=${WARMUP_BF16_M:-2048} \
        -e SGLANG_HY4_UMA_FADVISE=${UMA_FADVISE} \
        -e SGLANG_HY4_INPROC_DETOKENIZER=${INPROC_DETOK} \
        -e KIMI_JANGT_MODEL_DIR=/model \
        -e KIMI_JANGT_EXT_SO=/kimi_patch/bin/jangt_sm121.so \
        -e KIMI_NVFP4_SO=/kimi_patch/bin/hy4_nvfp4_gemv_sm121.so \
        -e KIMI_ONLINE_NVFP4=${KIMI_ONLINE_NVFP4} \
        -e KIMI_JANGT_TP_SPLIT_REPL=${KIMI_JANGT_TP_SPLIT_REPL} \
        -e KIMI_SPLIT_QKV_A=${KIMI_SPLIT_QKV_A} \
        -e KIMI_DFLASH2_Q8=${KIMI_DFLASH2_Q8} \
        -e KIMI_DFLASH2_NVFP4=${KIMI_DFLASH2_NVFP4} \
        -e KIMI_LANGUAGE_ONLY=${LANGUAGE_ONLY} \
        -e KIMI_L2PF=${KIMI_L2PF} \
        -e KIMI_L2PF_SO=/kimi_patch/kernels/build_prod/kimi_l2pf.so \
        -e KIMI_L2PF_FFN_MB=${KIMI_L2PF_FFN_MB} \
        -e KIMI_L2PF_NEXT_MB=${KIMI_L2PF_NEXT_MB} \
        -e KIMI_L2PF_GRID=${KIMI_L2PF_GRID} \
        -e KIMI_L2PF_CHUNK=${KIMI_L2PF_CHUNK} \
        -e KIMI_L2PF_PACE_NS=${KIMI_L2PF_PACE_NS} \
        -e KIMI_LOADER_CFG='${LOADER_CFG_JSON}' \
        -e KIMI_MODEL_OVERRIDE='${MODEL_OVERRIDE_JSON}' \
        --entrypoint bash \
        ${IMG} -c '
          python3 /kimi_patch/runtime/apply_hy4_roce.py &&
          python3 /kimi_patch/runtime/apply_hy4_uma_fadvise.py &&
          python3 /kimi_patch/runtime/apply_hy4_inproc_detokenizer.py &&
          python3 /kimi_patch/runtime/apply_sm12x_mla.py &&
          python3 /kimi_patch/runtime/apply_kimi_kda_fused.py &&
          python3 /kimi_patch/runtime/apply_kimi_jangt_spark.py &&
          python3 /kimi_patch/runtime/apply_kimi_attn_res.py &&
          python3 /kimi_patch/runtime/apply_kimi_dflash2_q8.py &&
          exec python3 -m sglang.launch_server \
            --model-path /model \
            --served-model-name ${SERVED_MODEL_NAME} \
            --load-format auto \
            --model-loader-extra-config \"\$KIMI_LOADER_CFG\" \
            --json-model-override-args \"\$KIMI_MODEL_OVERRIDE\" \
            --tp ${N} --nnodes ${N} --node-rank ${rank} \
            --dist-init-addr ${MASTER}:${PORT} --host 0.0.0.0 --port ${HTTP} \
            --dtype bfloat16 \
            --kv-cache-dtype ${KV_DTYPE} \
            --mamba-ssm-dtype ${MAMBA_SSM_DTYPE} \
            --mamba-full-memory-ratio ${MAMBA_RATIO} \
            --max-mamba-cache-size ${MAX_MAMBA_SLOTS} \
            --dsa-prefill-backend triton --dsa-decode-backend triton \
            --enable-metrics --enable-cache-report \
            --mem-fraction-static ${MEMFRAC} \
            --context-length ${CTX} --max-running-requests ${MAXREQ} \
            --max-total-tokens ${MAX_TOTAL_TOKENS} \
            --chunked-prefill-size ${CHUNK} \
            ${GRAPH_ARGS} ${SPEC_ARGS} ${MM_ARGS} ${PROF_CLI} ${EXTRA_ARGS:-} \
            --tool-call-parser kimi_k3 --reasoning-parser kimi_k3 --trust-remote-code'"

    if [ "$host" = "$LOCAL_HOST" ]; then
        nohup bash -c "$CMD; echo \"[DOCKER_EXIT=\$?]\"" > "$LOG" 2>&1 < /dev/null &
    else
        nohup ssh -n "$host" "$CMD; echo \"[DOCKER_EXIT=\\\$?]\"" > "$LOG" 2>&1 < /dev/null &
    fi
    echo "  rank ${rank} on ${host}: PID $! (log: ${LOG})"
}

case "$ACTION" in
    stop)
        stop_all
        ;;
    status)
        status_all
        ;;
    start)
        stop_all
        mkdir -p "${LOGS}" "${PROF_DIR}"
        for n in "${HOST_LIST[@]}"; do
            on_host "$n" "mkdir -p ${KIMI_ROOT} ${LOGS} ${PROF_DIR} ${KIMI_ROOT}/.cache/{sparknet_cache,triton_cache,sglang_cache,flashinfer_cache}"
            if [ "$n" != "$LOCAL_HOST" ]; then
                rsync -a --delete --exclude logs --exclude prof --exclude triton_cache --exclude "dl_*.log" "${KIMI_ROOT}/" "${n}:${KIMI_ROOT}/"
            fi
        done
        echo "=== Launching Kimi-K3.1-Pro-CYBER-JANGT | profile=${PROFILE} | HEAD=${HEAD} (${MASTER}) | TP=${N} | NVFP4=${KIMI_ONLINE_NVFP4} | DFLASH2_NVFP4=${KIMI_DFLASH2_NVFP4} | CTX=${CTX} ==="
        start_node 0 "$HEAD"
        sleep 3
        for ((i = 1; i < N; i++)); do
            start_node "$i" "${HOST_LIST[$i]}"
        done
        echo "Master API: http://${MASTER}:${HTTP} | Master log: tail -F ${LOGS}/sglang_rank0.log"
        ;;
    *)
        echo "Usage: $0 {start [PROFILE]|stop|status}" >&2
        exit 1
        ;;
esac
