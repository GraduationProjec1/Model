# Hướng Dẫn Chạy 1 Lượt Cả 3 Nấc Trên Vast.ai

Tài liệu này hướng dẫn chạy trọn gói **3 nấc tối ưu** trong **1 phiên Vast.ai duy nhất** trên nhánh `feat/all-3-tiers`:

| Nấc | Task name | Thời gian (1× RTX 4090) | Nội dung chính |
|---|---|---|---|
| **Nấc 1** | `tier1_lora_roi` | ~15–20 phút (0h train) | Ghép `r4_lora` (69.45%, `falls=0`) + `roi_classifier.pth` đã train sẵn |
| **Nấc 2** | `tier2_lora_all_g3` | ~3.5 giờ | Train `r4_lora_all_g3` (LoRA r=8 + N2 KD + 200 hàng + N3 g3) + RoI-Refine full Val-A pool (2.314 ảnh thật) |
| **Nấc 3** | `tier3_decoupled_cl` | ~2.0 giờ | Decoupled CL: RT-DETR-l 1-class @ 960px + Continual Crop Recognizer 5 task (`prototype` & `replay_kd`) |
| **Tổng** | **Cả 3 nấc** | **~6–7 giờ (~$2.5–3.0)** | Tự đồng bộ Google Drive sau mỗi nấc |

---

## 1. Cấu hình máy Vast.ai khuyên dùng
- **GPU:** 1× RTX 4090 (24 GB VRAM), CUDA 12.x (`TORCH_CUDA_ARCH_LIST=8.9`).
- **Ổ cứng (Disk):** Tối thiểu **120 GB** (khuyên dùng 150 GB để dư cho ảnh RPC + checkpoint 3 nấc).
- **RAM:** ≥ 32 GB.
- **Image:** `pytorch/pytorch:2.x-cuda12.x-cudnn8-devel` (hoặc template Vast.ai bạn đang dùng quen).

---

## 2. Bước 1 — Chuẩn bị máy (chạy 1 lần sau khi SSH vào Vast.ai)

1. Mở `tmux` để không bị ngắt khi rớt SSH:
```bash
tmux new -s run3tiers
```

2. Đảm bảo `rclone` đã cấu hình remote `gdrive:` (copy `~/.config/rclone/rclone.conf` từ máy Mac lên hoặc chạy `rclone config`):
```bash
rclone lsd gdrive:AutoCheckout/ket_qua_gpu
```

3. Clone nhánh `feat/all-3-tiers` (nếu đã có repo sẵn thì `git fetch && git checkout feat/all-3-tiers && git pull`):
```bash
git clone -b feat/all-3-tiers https://github.com/GraduationProjec1/Model.git /workspace/AutoCheckout-CL
cd /workspace/AutoCheckout-CL
```

---

## 3. Bước 2 — Chạy trọn gói cả 3 nấc (1 lệnh duy nhất)

Kích hoạt venv và chạy script tổng [vast_run_all_3_tiers.sh](../scripts/vast_run_all_3_tiers.sh):

```bash
cd /workspace/AutoCheckout-CL
source /workspace/venv-pdp/bin/activate

export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=8.9
export RCLONE_REMOTE="gdrive:AutoCheckout/ket_qua_gpu"

# Tuỳ chọn: tự động huỷ máy SAU KHI CẢ 3 NẤC ĐỀU PASS
# (Nếu có bất kỳ bước nào lỗi, script sẽ CHỈ STOP máy, KHÔNG huỷ để giữ log)
export VAST_API_KEY="<DÁN_VAST_API_KEY_VÀO_ĐÂY>"
export AUTO_DESTROY=1

bash scripts/vast_run_all_3_tiers.sh
```

> **Lưu ý:** Nếu bạn muốn tự kiểm tra kết quả xong rồi mới tắt máy bằng tay, chỉ cần đặt `export AUTO_DESTROY=0` (và không cần `VAST_API_KEY`).

### Script sẽ tự động làm các việc sau:
1. **Setup dữ liệu gốc:** Tải dữ liệu RPC + checkpoint `r3_real` + `r4` (nếu chưa có trong `/workspace/autocheckout-data`).
2. **Tải checkpoint cho Nấc 1:** Kéo `r4_lora` (`task_final.pth`, `run_info.json`) và `roi_classifier.pth` từ Google Drive.
3. **Chạy Nấc 1 (`tier1_lora_roi`)** → đồng bộ ngay lên Drive.
4. **Chạy Nấc 2 (`tier2_lora_all_g3`)** → đồng bộ ngay lên Drive.
5. **Chạy Nấc 3 (`tier3_decoupled_cl`)** (tự cài `ultralytics` nếu thiếu) → đồng bộ ngay lên Drive.

---

## 4. Các tuỳ chọn chạy lẻ / chạy tiếp

### Chỉ setup dữ liệu trước, kiểm tra xong mới chạy:
```bash
bash scripts/vast_run_all_3_tiers.sh --setup-only
# Sau đó chạy (bỏ qua bước tải lại):
bash scripts/vast_run_all_3_tiers.sh --run-only
```

### Chỉ chạy 1 hoặc 2 nấc cụ thể:
```bash
# Ví dụ chỉ chạy Nấc 1 và Nấc 2:
TASKS="tier1_lora_roi tier2_lora_all_g3" bash scripts/vast_run_all_3_tiers.sh

# Ví dụ chỉ chạy lại Nấc 3 (đã có sẵn dữ liệu):
TASKS="tier3_decoupled_cl" bash scripts/vast_run_all_3_tiers.sh --run-only
```

### Ghi đè đường dẫn checkpoint Drive cho Nấc 1 (nếu bạn đổi thư mục trên Drive):
```bash
export LORA_SRC="gdrive:AutoCheckout/ket_qua_gpu/<thu_muc_r4_lora>/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r4_lora/task_5"
export ROI_SRC="gdrive:AutoCheckout/ket_qua_gpu/<thu_muc_m6_roi>/update-model/m6_roi/roi_classifier.pth"
```

---

## 5. Theo dõi tiến độ & Xem kết quả

### Xem log trực tiếp trong khi chạy:
- Thoát khỏi `tmux` (giữ máy chạy nền): nhấn `Ctrl+B` rồi nhấn `D`.
- Quay lại xem tiến độ:
```bash
tmux attach -t run3tiers
```
- Xem file log chính của nấc đang chạy:
```bash
tail -f /workspace/AutoCheckout-CL/data/training/update-model/vast_logs_*/main.log
```

### Kết quả được đồng bộ lên `gdrive:AutoCheckout/ket_qua_gpu/`:
- **Nấc 1 (`tier1_lora_roi_<timestamp>/`):**
  - Điểm Val-B: `relearn/active/scored/m6_roi_r4_lora.json`
  - So sánh với mốc `m6_roi` cũ: **82.08%**.
- **Nấc 2 (`tier2_lora_all_g3_<timestamp>/`):**
  - Điểm detector `r4_lora_all_g3` (chưa RoI): `relearn/active/scored/al_margin_k_B500_r4_lora_all_g3.json` và `_robust.json`.
  - Phân tích lỗi: `update-model/error_breakdown_al_margin_k_B500_r4_lora_all_g3/`.
  - Điểm sau khi ghép RoI-Refine full pool: `relearn/active/scored/m6_roi_r4_lora_all_g3_pool.json`.
- **Nấc 3 (`tier3_decoupled_cl_<timestamp>/`):**
  - `update-model/decoupled_cl/stage1_det/weights/best.pt` (RT-DETR-l 960px 1 lớp).
  - `update-model/decoupled_cl/recognizer_prototype/cl_metrics.json` & `recognizer_replay_kd/cl_metrics.json` (`ACC`, `Forgetting`, `BWT`).
  - Điểm Val-B chuẩn (`al_score`): `relearn/active/scored/decoupled_prototype.json` và `decoupled_replay_kd.json`.

---

## 6. Xử lý sự cố thường gặp
- **Thiếu file `r4_lora` hoặc `roi_classifier.pth` (exit code 3):** Kiểm tra lại `rclone ls "$LORA_SRC"` và `rclone ls "$ROI_SRC"`.
- **OOM GPU ở Nấc 3 (`RT-DETR @ 960px`):** Hạ `DET_IMGSZ=800` khi gọi script:
  ```bash
  DET_IMGSZ=800 TASKS="tier3_decoupled_cl" bash scripts/vast_run_all_3_tiers.sh --run-only
  ```
- **Muốn thử thêm backbone DINOv2 ở Nấc 3:**
  ```bash
  ROI_ARCH=dinov2_vits14 TASKS="tier3_decoupled_cl" bash scripts/vast_run_all_3_tiers.sh --run-only
  ```
