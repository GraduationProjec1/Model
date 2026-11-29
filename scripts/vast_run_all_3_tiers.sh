#!/usr/bin/env bash
# Script trọn gói chạy 1 LƯỢT CẢ 3 NẤC trên 1 máy Vast.ai (1x RTX 4090, ~6–7 giờ, ~$2,5–3,0):
#   Nấc 1 (tier1_lora_roi)    : ~15–20p — ghép r4_lora (69,45%, falls=0) + roi_classifier.pth đã train sẵn
#   Nấc 2 (tier2_lora_all_g3) : ~3,5 giờ — train r4_lora_all_g3 + roi_classifier_pool (2.314 ảnh) + RoI-Refine
#   Nấc 3 (tier3_decoupled_cl): ~2,0 giờ — Decoupled CL (RT-DETR 1-class 960px + Continual Recognizer 5 task)
#
# Cách dùng trên máy Vast (trong tmux):
#   cd /workspace/AutoCheckout-CL
#   source /workspace/venv-pdp/bin/activate
#   export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9
#   export RCLONE_REMOTE="gdrive:AutoCheckout/ket_qua_gpu"
#   export VAST_API_KEY="<key>"        # tuỳ chọn: tự huỷ máy SAU KHI CẢ 3 NẤC ĐỀU QUA
#   export AUTO_DESTROY=1
#   bash scripts/vast_run_all_3_tiers.sh
set -uo pipefail

REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="${AC_DATA:-/workspace/autocheckout-data}"
BRANCH="${BRANCH:-feat/all-3-tiers}"
export TASKS="${TASKS:-tier1_lora_roi tier2_lora_all_g3 tier3_decoupled_cl}"
export BRANCH

# Bước 0: Cài đặt dữ liệu gốc + r3 + r4 (nếu chưa có)
if [[ "${1:-}" != "--run-only" ]]; then
    bash "$REPO/scripts/vast_setup_and_run_m_n.sh" --setup-only || exit 1
    # Tải sẵn checkpoint r4_lora và roi_classifier.pth từ Drive cho Nấc 1
    CAMP="$REPO/data/training/update-model/relearn-fix-v2"
    LORA_DST="$CAMP/runs/EXP-FB-FT-al_margin_k_B500_r4_lora/task_5"
    ROI_DST="$REPO/data/training/update-model/m6_roi"
    mkdir -p "$LORA_DST" "$ROI_DST"
    LORA_SRC="${LORA_SRC:-gdrive:AutoCheckout/ket_qua_gpu/r4_lora_20261128_213550/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r4_lora/task_5}"
    ROI_SRC="${ROI_SRC:-gdrive:AutoCheckout/ket_qua_gpu/m6_roi_20261128_044951/update-model/m6_roi/roi_classifier.pth}"
    echo ">> Tải checkpoint r4_lora và roi_classifier.pth từ Drive cho Nấc 1..."
    rclone copy "$LORA_SRC" "$LORA_DST" --include "task_final.pth" --include "run_info.json" --progress || exit 1
    rclone copy "$ROI_SRC" "$ROI_DST" --progress || exit 1
fi

if [[ "${1:-}" == "--setup-only" ]]; then
    echo "Đã cài xong dữ liệu cho 3 nấc. Chạy tiếp bằng: bash scripts/vast_run_all_3_tiers.sh --run-only"
    exit 0
fi

exec bash "$REPO/scripts/vast_setup_and_run_m_n.sh" --run-only
