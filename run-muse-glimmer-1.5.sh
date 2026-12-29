#!/usr/bin/env bash
# Serve Meta's Muse Glimmer 1.5 (30B dense multimodal) on the DGX Spark
# (GB10 / sm_121a) with DFlash2 speculative decoding.
#   https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4
#   https://vllm.ai/blog/2026-12-21-muse-glimmer-1-5
#   https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B?hardware=dgx_spark_gb10&variant=nvfp4
#   https://unsloth.ai/docs/models/muse-glimmer
#
# WHAT THIS CHECKPOINT IS
#   Dense 29.6B vision-language model (incl. ~1.8B ViT-G/14 perception encoder;
#   images + video in, text out; no audio), arch MuseGlimmerForConditionalGeneration
#   / model_type muse_glimmer: 52 decoder layers (three 2,048-token sliding-window
#   layers + one global layer, repeated 13x), 32 Q heads / 2 KV heads, gated
#   attention, 1M (1,048,576) native context. Only the 13 global layers retain
#   full-context KV (~13 KiB/token in BF16 -> ~1.6 GiB at 128K, ~13 GiB at 1M).
#   Default checkpoint is Meta's ModelOpt NVFP4 (17.4 GB) paired with its W4A16
#   NVFP4 DFlash2 drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant,
#   1.9 GB). Pass --bf16 for the 59.6 GB BF16 checkpoint + 5.5 GB BF16 drafter.
#   Note: meta-models/Muse-Glimmer-1.5-30B-INT4 is NOT loadable by vLLM.
#
# IMAGE / VERSION
#   Requires vLLM main >= PR #76086 (2026-12-23) for the optimized Muse Glimmer
#   1.5 decoder (fused kernels + CUDA graphs without torch.compile), dynamic
#   DFlash2 batch-size scheduling (num_speculative_tokens_per_batch_size), Rust
#   muse_glimmer parser, and humming-kernels 0.1.22 (v0.36.0 branched earlier
#   and does NOT contain Muse Glimmer 1.5). build.lock currently pins the
#   from-source nightly build:
#     ./build.sh --vllm-ref 5a75d5f1ae90e6fdc92997f247f6a850f01e6d12
#   (= the commit vllm/vllm-openai:nightly-aarch64 sha256:d58b84c3… was built
#   from -> exact base/source lockstep; torch 2.14.0+cu132, flashinfer 0.7.7,
#   humming-kernels 0.1.22, transformers 5.27.1).
#   IMAGE=vllm/vllm-openai:muse-glimmer-15 (arm64, CUDA 13.0) also works as an
#   official release-image fallback.
#
# MEASURED ON THIS BOX (image 5a75d5f1, NVFP4 + DFlash2 + Humming defaults)
#   load 18.45 GiB in 5.0s; ready in ~4 min (~2.5 min is profiling the 76,800-
#   token video encoder cache, normal — not hung). Backends selected:
#     target: 155 HummingNvFp4LinearKernel (attn + vision c_fc + lm_head),
#             104 FlashInferCutlassNvFp4LinearKernel (MLPs),
#             150 FlashInferCutlassMxfp8LinearKernel (vision attn/c_proj)
#     draft :  22 HummingNvFp4LinearKernel (DFlash2Qwen3ForCausalLM)
#   Auto-fit max_model_len=1,048,576 (full 1M native context): 58.97 GiB KV
#   cache = 4,563,725 tokens (4.35x concurrency at 1M!), 101 FULL + 55 PIECEWISE
#   + 32 DFlash2 FULL breakable CUDA graphs (no torch.compile). Host MemAvailable
#   ~30 GiB steady state. Single-stream decode: 35-46 tok/s greedy prose (3.54
#   tok/fwd accept len) and 32.6 tok/s sampled coding (temp=1.0, 2.68 tok/fwd).
#   Verified: default reasoning_effort=high vs per-request low override, `reasoning`
#   separation, multi-turn tool calling (`muse_glimmer`), and image vision input.
#
# FLAGS DELIBERATELY *NOT* PASSED
#   --quantization       : hf_quant_config.json (ModelOpt MIXED_PRECISION NVFP4)
#                          is auto-detected; forcing a scheme flattens exclusions.
#   --attention-backend  : multimodal + SWA + non-causal DFlash2 drafter; let
#                          vLLM auto-select.
#   --override-generation-config : --generation-config auto loads Meta's exact
#                          sampling defaults (temp=1.0, top_p=0.95, top_k=64) and
#                          stop tokens ([200001, 200008]) from generation_config.json.
#
# REASONING EFFORT
#   chat_template.jinja supports `low` (8), `medium` (32), `high` (256), and
#   `xhigh` (512), defaulting to `xhigh`. This preset defaults the server to
#   `high` (recommended by Meta & Unsloth for coding/agents without `xhigh`'s
#   heaviest thinking budget). Override globally with REASONING_EFFORT=medium|low|xhigh
#   (or REASONING_EFFORT= empty for template default xhigh), or per-request via
#   OpenAI top-level `"reasoning_effort"` / `"chat_template_kwargs"`.
#   Reasoning arrives on `message.reasoning` and tool calls on `message.tool_calls`.
#
# Run ./download-muse-glimmer-1.5.sh once first to populate the HF cache.
#
# Usage:
#   ./run-muse-glimmer-1.5.sh                   # foreground, NVFP4 + DFlash2 + tools
#   ./run-muse-glimmer-1.5.sh --no-spec         # disable DFlash2 drafter
#   ./run-muse-glimmer-1.5.sh --bf16            # serve BF16 checkpoint + BF16 drafter
#   ./run-muse-glimmer-1.5.sh --4bit-kv         # hybrid NVFP4 global / FP8 SWA KV cache
#   ./run-muse-glimmer-1.5.sh --no-humming      # skip Humming W4A16 linear backend
#   ./run-muse-glimmer-1.5.sh --no-tools        # drop tool-call parser
#   ./run-muse-glimmer-1.5.sh --enforce-eager   # smoke test (extra flags pass through)
#   DETACH=1 ./run-muse-glimmer-1.5.sh          # background server (RESTART=unless-stopped)
#
# Env: IMAGE, PORT, NAME, MODEL_REPO, DRAFTER_REPO, HF_TOKEN, HF_HOME,
#      GPU_MEM_UTIL, MAX_NUM_SEQS, MAX_MODEL_LEN, REASONING_EFFORT,
#      SPEC_TOKENS, SPEC_SCHEDULE, KV_CACHE_DTYPE, MAX_MEDIA_DECODE_BYTES,
#      CACHE_HOME, LOG_DIR, COMPILE_JOBS, MEM_LIMIT, RESTART,
#      VLLM_LOG_LEVEL, AUTOTUNE.
set -euo pipefail

IMAGE="${IMAGE:-vllm-spark:latest}"
PORT="${PORT:-8000}"
NAME="${NAME:-muse-glimmer-1.5}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
CACHE_HOME="${CACHE_HOME:-$HOME/.cache/vllm-spark}"
mkdir -p "$HF_HOME" "$CACHE_HOME" "$CACHE_HOME/humming"

# --- arg parsing -----------------------------------------------------------
BF16=0
SPEC=dflash
TOOLS=1
HUMMING=1
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
passthrough=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bf16)       BF16=1; shift ;;
    --dflash)     SPEC=dflash; shift ;;
    --no-spec)    SPEC=none; shift ;;
    --no-tools)   TOOLS=0; shift ;;
    --no-humming) HUMMING=0; shift ;;
    --4bit-kv)    KV_CACHE_DTYPE="nvfp4_swa_fp8"; shift ;;
    -h|--help)    sed -n '2,65p' "$0"; exit 0 ;;
    *)            passthrough+=("$1"); shift ;;
  esac
done

if [[ "$BF16" == 1 ]]; then
  MODEL="${MODEL_REPO:-meta-models/Muse-Glimmer-1.5-30B}"
  DRAFTER="${DRAFTER_REPO:-meta-models/Muse-Glimmer-1.5-30B-assistant}"
else
  MODEL="${MODEL_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
  DRAFTER="${DRAFTER_REPO:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
fi

# --- vllm serve options ----------------------------------------------------
# gpu-memory-utilization MUST be < 1.0 here: on CUDA the unset default is 1.0
# (extensible KV cache), which overshoots unified memory (CPU/OS share 121 GiB).
vllm_args=(
  "$MODEL"
  --port 8000
  # `auto` fits context length to the remaining KV budget (up to 1M native).
  # Only 13/52 layers are global attention (~13 KiB/tok BF16), so long context
  # is cheap. Override via MAX_MODEL_LEN (e.g. 131072, 262144, 1048576).
  --max-model-len "${MAX_MODEL_LEN:-auto}"
  --max-num-seqs "${MAX_NUM_SEQS:-64}"
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.70}"
  --generation-config auto
  --reasoning-parser muse_glimmer
)

if [[ "$TOOLS" == 1 ]]; then
  vllm_args+=(--enable-auto-tool-choice --tool-call-parser muse_glimmer)
fi

# Humming W4A16 NVFP4 linear backend (per vLLM DGX Spark blog command).
# Only applies to NVFP4 checkpoints; skip for BF16 or --no-humming.
if [[ "$BF16" == 0 && "$HUMMING" == 1 ]]; then
  vllm_args+=(--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming"}}')
fi

if [[ -n "$KV_CACHE_DTYPE" ]]; then
  vllm_args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
fi

# Server-side default reasoning effort (`high` default; `low`/`medium`/`high`/`xhigh`
# valid). Merged under per-request overrides, so clients still override cleanly.
# Set REASONING_EFFORT= (empty) to fall back to the checkpoint's `xhigh` default.
REASONING_EFFORT="${REASONING_EFFORT-high}"
if [[ -n "$REASONING_EFFORT" ]]; then
  vllm_args+=(--default-chat-template-kwargs "{\"reasoning_effort\":\"${REASONING_EFFORT}\"}")
fi

# See UNIFIED-MEMORY SAFETY below. Re-enable the flashinfer autotuner only at low
# util, where its uncounted GEMM workspace fits.
if [[ "${AUTOTUNE:-0}" != 1 ]]; then
  vllm_args+=(--no-enable-flashinfer-autotune)
fi

# DFlash2 speculative decoding with adaptive batch-size draft schedule tuned for
# DGX Spark (per vLLM blog: 15 drafts at bs 1-3, 7 at 4-15, 3 at 16-31, 2 at 32-64).
# Set SPEC_SCHEDULE= (empty) to use a fixed SPEC_TOKENS width across all batch sizes.
SPEC_TOKENS="${SPEC_TOKENS:-15}"
SPEC_SCHEDULE="${SPEC_SCHEDULE-[[1,3,15],[4,15,7],[16,31,3],[32,64,2]]}"
case "$SPEC" in
  dflash)
    if [[ -n "$SPEC_SCHEDULE" ]]; then
      spec_json="{\"method\":\"dflash\",\"model\":\"${DRAFTER}\",\"num_speculative_tokens\":${SPEC_TOKENS},\"num_speculative_tokens_per_batch_size\":${SPEC_SCHEDULE}}"
    else
      spec_json="{\"method\":\"dflash\",\"model\":\"${DRAFTER}\",\"num_speculative_tokens\":${SPEC_TOKENS}}"
    fi
    vllm_args+=(--speculative-config "$spec_json")
    ;;
  none) : ;;
esac

# !! UNIFIED-MEMORY SAFETY -- shared verbatim with the other presets: first-boot
# JIT compiles can drive the 121 GB shared pool into a host-wide OOM. Defences:
# capped compiler jobs, persistent /root/.cache & /root/.humming, container
# memory cap, flashinfer autotune off.
# --- docker run ------------------------------------------------------------
docker_flags=(--gpus all --ipc=host -p "${PORT}:8000"
              -e "HF_TOKEN=${HF_TOKEN:-}"
              # Select the Blackwell cute-DSL kernels (else ~2x slower).
              -e "CUTE_DSL_ARCH=sm_121a"
              # Lift vLLM's media decode byte cap so long/high-res videos work
              # (per recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B).
              -e "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=${MAX_MEDIA_DECODE_BYTES:-0}"
              -v "${CACHE_HOME}:/root/.cache"
              -v "${HF_HOME}:/root/.cache/huggingface"
              # Persist Humming's compiled kernel cache across container restarts.
              -v "${CACHE_HOME}/humming:/root/.humming"
              # Bound the first-boot JIT compiler so it can't OOM the unified pool.
              -e "MAX_JOBS=${COMPILE_JOBS:-2}"
              -e "FLASHINFER_NVCC_THREADS=1"
              # Persist flashinfer's fp4_gemm autotune tactics so the autotune (and
              # its uncounted GEMM workspace) runs once rather than every boot.
              -e "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/root/.cache/flashinfer_autotune"
              -e "VLLM_LOGGING_LEVEL=${VLLM_LOG_LEVEL:-INFO}")

# Hard memory backstop so a runaway is killed in the container cgroup, not as a
# host-wide global OOM that crashes the desktop. Set MEM_LIMIT= (empty) to disable.
MEM_LIMIT="${MEM_LIMIT:-112g}"
if [[ -n "$MEM_LIMIT" ]]; then
  docker_flags+=(--memory "$MEM_LIMIT" --memory-swap "$MEM_LIMIT")
fi

# --- logging ---------------------------------------------------------------
LOG_DIR="${LOG_DIR:-$(cd "$(dirname "$0")" && pwd)/logs}"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
VLLM_LOG="$LOG_DIR/${NAME}-${STAMP}.log"
MEM_LOG="$LOG_DIR/${NAME}-${STAMP}.mem.csv"

# Host-memory sampler — the single most useful artefact if the box OOMs during the
# first-boot compile. Records MemAvailable / SwapFree / summed compiler RSS every 2s,
# fsync'd each tick so the trace survives a hard crash. Runs until the container exits.
start_memtrace() {
  nohup bash -c '
    name="$1"; out="$2"
    echo "time,MemAvailable_kB,SwapFree_kB,compiler_rss_kB" > "$out"
    for _ in $(seq 60); do docker ps --format "{{.Names}}" | grep -qx "$name" && break; sleep 1; done
    while docker ps --format "{{.Names}}" | grep -qx "$name"; do
      ma=$(awk "/^MemAvailable:/{print \$2}" /proc/meminfo)
      sf=$(awk "/^SwapFree:/{print \$2}" /proc/meminfo)
      cc=$(ps -eo rss,comm 2>/dev/null | awk "/cicc|nvcc|ptxas|cudafe|c\\+\\+filt/{s+=\$1} END{print s+0}")
      printf "%s,%s,%s,%s\n" "$(date +%H:%M:%S)" "$ma" "$sf" "$cc" >> "$out"
      sync "$out" 2>/dev/null || true
      sleep 2
    done
  ' _ "$NAME" "$MEM_LOG" >/dev/null 2>&1 &
  disown
}

echo ">>> vLLM log:   $VLLM_LOG"
echo ">>> mem trace:  $MEM_LOG"
echo ">>> compile:    MAX_JOBS=${COMPILE_JOBS:-2}  mem-cap=${MEM_LIMIT:-none}  cache=$CACHE_HOME"

if [[ "${DETACH:-0}" == 1 ]]; then
  # RESTART defaults to "unless-stopped": run until explicitly stopped, surviving
  # crashes and host reboots. Set RESTART=no to disable auto-restart.
  docker_flags+=(-d --name "$NAME" --restart "${RESTART:-unless-stopped}")
  run=(docker run "${docker_flags[@]}" "$IMAGE" "${vllm_args[@]}" "${passthrough[@]+"${passthrough[@]}"}")
  set -x
  "${run[@]}"
  { set +x; } 2>/dev/null
  start_memtrace
  nohup docker logs -f --since 0m "$NAME" >>"$VLLM_LOG" 2>&1 & disown
  echo ">>> detached as '$NAME'. Follow: docker logs -f $NAME   (also streaming to $VLLM_LOG)"
else
  docker_flags+=(--rm -i --name "$NAME")     # no -t: stdout is piped to tee
  run=(docker run "${docker_flags[@]}" "$IMAGE" "${vllm_args[@]}" "${passthrough[@]+"${passthrough[@]}"}")
  start_memtrace
  set -x
  "${run[@]}" 2>&1 | tee "$VLLM_LOG"
fi
