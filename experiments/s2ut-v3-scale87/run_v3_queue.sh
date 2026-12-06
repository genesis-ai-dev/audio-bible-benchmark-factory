#!/usr/bin/env bash
# Resilient, VRAM-gated, detached GPU queue for Audio Bible S2ST v3 (87 languages: 79 Bible Brain + 8 LangQuest CC0).
# Leaves GPU 1 free; automatically waits until GPU 0 has >= MIN_FREE_MIB free VRAM before each stage.
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-18000}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_DIR="${AUDIO_FACTORY_DATA_DIR:-${REPO_DIR}/data}"
OUT_DIR="${DATA_DIR}/s2ut_v3_scale87"
STATUS_FILE="${OUT_DIR}/status.json"

mkdir -p "${OUT_DIR}"
cd "${REPO_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HOME="${DATA_DIR}/hf-cache"
export AUDIO_FACTORY_DATA_DIR="${DATA_DIR}"
export PYTHONPATH="${REPO_DIR}/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

PY_GPU="${HOME}/frontierrnd/ebible-benchmark-factory/.venv-gpu/bin/python"
PY_QWEN="${HOME}/frontierrnd/tts-service/.venv/bin/python"

write_status() {
  local stage="$1" state="$2"
  printf '{"stage":"%s","state":"%s","gpu":%s,"pid":%s,"updated_utc":"%s"}\n' \
    "$stage" "$state" "$GPU_ID" "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${STATUS_FILE}"
}

wait_for_gpu() {
  local stage="$1"
  while true; do
    local free_mib
    free_mib=$(nvidia-smi --id="${GPU_ID}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "${free_mib:-0}" -ge "${MIN_FREE_MIB}" ]; then
      echo "[$(date -u +%H:%M:%SZ)] GPU ${GPU_ID} ready (${free_mib} MiB free >= ${MIN_FREE_MIB} MiB) -> starting ${stage}"
      return 0
    fi
    write_status "${stage}" "queued_waiting_for_gpu_${free_mib}MiB_free"
    echo "[$(date -u +%H:%M:%SZ)] GPU ${GPU_ID} busy (${free_mib} MiB free < ${MIN_FREE_MIB} MiB); waiting 30s..."
    sleep 30
  done
}

echo "=== Audio Bible S2ST v3 (87-Language Scale) Queue Started (PID=$$, GPU=${GPU_ID}) ==="

# Stage 0: Build K=1024 Medoid + 3072 Speech-BPE Tokenizer across 87 Training Languages (CPU-only, ~90s)
write_status "stage0_speech_bpe" "running"
echo "=== [Stage 0/4] Building K=1024 Medoid + 3072 Speech-BPE Tokenizer (vocab=4096) ==="
"${PY_GPU}" experiments/s2ut-v3-scale87/v3_build_speech_bpe.py --k-clusters 1024 --num-merges 3072

# Stage 1: Arm 1 — 87-Language Frozen Meta NLLB-200 + 8-Layer Speech-BPE Decoder -> Studio CodeHiFiGAN
wait_for_gpu "stage1_arm1_nllb_bpe"
write_status "stage1_arm1_nllb_bpe" "running"
echo "=== [Stage 1/4] Training Arm 1: 87-Language NLLB-200 + Speech-BPE -> CodeHiFiGAN ==="
"${PY_GPU}" experiments/s2ut-v3-scale87/v3_arm1_nllb_bpe_s2ut.py --pretrain-epochs 8 --luke-epochs 18

# Stage 2: Arm 2 — 87-Language Hybrid Qwen3-4B bf16 LoRA + Speech-BPE Head -> Studio CodeHiFiGAN
wait_for_gpu "stage2_arm2_qwen_bpe"
write_status "stage2_arm2_qwen_bpe" "running"
echo "=== [Stage 2/4] Training Arm 2: 87-Language Qwen3-4B bf16 LoRA + Speech-BPE -> CodeHiFiGAN ==="
"${PY_QWEN}" experiments/s2ut-v3-scale87/v3_arm2_qwen_bpe_s2ut.py --base-steps 1000 --luke-steps 180

# Stage 3: Build interactive Playable Showdown HTML Inspector (all 4 unseen languages: btt, abi, asm, pap)
write_status "stage3_inspector" "running"
echo "=== [Stage 3/4] Building v3 87-Language Playable Showdown HTML Inspector ==="
"${PY_GPU}" experiments/s2ut-v3-scale87/v3_build_inspector.py

write_status "complete" "done"
echo "=== ALL V3 87-LANGUAGE STAGES COMPLETE! ==="
