#!/usr/bin/env bash
set -eo pipefail
# Existing deployment, vLLM 0.10.2 / 4 x RTX A5000. Edit here only.
ROOT=/media/kemove/8T/ll/2
MODEL_PATH="$ROOT/models/Qwen2.5-VL-72B-Instruct-AWQ"
ENV_PATH="$ROOT/envs/qwen_teacher"
TENSOR_PARALLEL_SIZE=4
PIPELINE_PARALLEL_SIZE=1
MAX_NUM_SEQS=4
MAX_BATCHED_TOKENS=8192
GPU_MEMORY_UTILIZATION=0.90
MAX_MODEL_LEN=16384
MM_PROCESSOR_CACHE_GB=8
# Measured fastest configuration; edit these constants directly.
CUDA_GRAPH=0
QUANTIZATION=awq_marlin
PORT=8000

source /home/kemove/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PATH"
set -u
mkdir -p "$ROOT"/{logs,tmp,cache/{conda_pkgs,pip,huggingface,vllm,triton,cuda,xdg}}
export CONDA_PKGS_DIRS="$ROOT/cache/conda_pkgs"
export PIP_CACHE_DIR="$ROOT/cache/pip"
export HF_HOME="$ROOT/cache/huggingface"
export VLLM_CACHE_ROOT="$ROOT/cache/vllm"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export CUDA_CACHE_PATH="$ROOT/cache/cuda"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export TMPDIR="$ROOT/tmp"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
if [[ ! "$TENSOR_PARALLEL_SIZE" =~ ^(1|2|4)$ || ! "$PIPELINE_PARALLEL_SIZE" =~ ^(1|2|4)$ ]] || (( TENSOR_PARALLEL_SIZE * PIPELINE_PARALLEL_SIZE != 4 )); then
    echo "TP * PP must equal 4" >&2; exit 1
fi
[[ -d "$MODEL_PATH" ]] || { echo "Missing model: $MODEL_PATH" >&2; exit 1; }
if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "Port $PORT already has an active API. Stop the old Qwen service first." >&2
    exit 1
fi
extra=()
if [[ "$CUDA_GRAPH" == 0 ]]; then
    extra+=(--enforce-eager)
elif [[ "$CUDA_GRAPH" != 1 ]]; then
    echo 'CUDA_GRAPH must be 0 or 1' >&2; exit 1
fi
if [[ "$QUANTIZATION" != awq && "$QUANTIZATION" != awq_marlin ]]; then
    echo 'QUANTIZATION must be awq or awq_marlin' >&2; exit 1
fi
printf 'TP=%s PP=%s\n' "$TENSOR_PARALLEL_SIZE" "$PIPELINE_PARALLEL_SIZE"
printf 'MAX_NUM_SEQS=%s MAX_BATCHED_TOKENS=%s CUDA_GRAPH=%s QUANTIZATION=%s\n' "$MAX_NUM_SEQS" "$MAX_BATCHED_TOKENS" "$CUDA_GRAPH" "$QUANTIZATION"
vllm serve "$MODEL_PATH" \
    --served-model-name qwen-teacher \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --pipeline-parallel-size "$PIPELINE_PARALLEL_SIZE" \
    --distributed-executor-backend mp \
    --quantization "$QUANTIZATION" --dtype float16 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":4,"video":0}' \
    --mm-processor-kwargs '{"max_pixels":802816}' \
    --mm-processor-cache-gb "$MM_PROCESSOR_CACHE_GB" \
    --disable-custom-all-reduce \
    "${extra[@]}" \
    --host 127.0.0.1 --port "$PORT" \
    2>&1 | tee -a "$ROOT/logs/qwen_teacher_keyframes.log"
