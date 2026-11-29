# Hướng dẫn chạy 1 lượt cả 3 nấc (`tier1_lora_roi`, `tier2_lora_all_g3`, `tier3_decoupled_cl`) trên Vast.ai

Nhánh: `feat/all-3-tiers` (đã push lên `origin/feat/all-3-tiers`, bao gồm toàn bộ `feat/n1-n5` + `feat/decoupled-cl` + script 3 nấc).
Script tự động trọn gói: `scripts/vast_run_all_3_tiers.sh` (tải dữ liệu + checkpoint **1 lần duy nhất**, chạy tuần tự cả 3 nấc, tự đồng bộ Google Drive sau mỗi nấc).

Nhãn trong tài liệu: **\[MAC\]** gõ trên Terminal của Mac, **\[WEB\]** làm trên trình duyệt, **\[GPU\]** gõ trên máy Vast (sau `ssh vast2`). Mỗi bước có dòng **Đúng khi**; chưa đúng thì dừng.

---

## 0. Tóm tắt & Ước lượng thời gian (1× RTX 4090 24 GB)

| STT | Task | Nội dung | Thời gian ước tính | Chi phí ước tính (~$0,42/h) |
|---:|---|---|---:|---:|
| 0 | Cài máy + tải dữ liệu | Cài `venv-pdp`, tải `autocheckout-data.tar` (32 GB), `gpu_bundle_r3.zip`, `r3_real`, `r4`, **`r4_lora`** và **`roi_classifier.pth`** | **~0,5–0,8 giờ** | ~$0,3 |
| 1 | `tier1_lora_roi` | **Nấc 1 (0h train):** xuất `logits_val.npz` của `r4_lora` (69,45%, `falls=0`) + ghép `roi_classifier.pth` đã train sẵn + chấm Val-B (`m6_roi_r4_lora`) | **~15–20 phút** | ~$0,15 |
| 2 | `tier2_lora_all_g3` | **Nấc 2 (Full combo):** train `r4_lora_all_g3` (Decoder LoRA r=8 + N2 Logit KD + 200 hàng + N3 g3) → `robust-calib` + `error_breakdown` → dump logits → train `roi_classifier.pth` mới trên **full Val-A pool (2.314 ảnh thật)** → chấm Val-B (`m6_roi_r4_lora_all_g3_pool`) | **~3,5 giờ** | ~$1,5 |
| 3 | `tier3_decoupled_cl` | **Nấc 3 (Decoupled CL):** dựng dataset 1 lớp chống rò rỉ → train RT-DETR-l @ 960px → train Continual Crop Recognizer tuần tự 5 task (`prototype` 0% quên & `replay_kd` 20 crop/SKU + KD) → chấm Val-B chuẩn (`al_score`) + `cl_metrics.json` | **~2,0 giờ** | ~$0,85 |
| | **Tổng trọn gói (3 nấc)** | Chạy 1 lượt không cần tải lại dữ liệu | **~6–7 giờ** | **~$2,5–3,0** |

> **Lưu ý:** Nếu chỉ muốn kiểm Nấc 1 + Nấc 2 trước (~4,5 giờ, ~$1,9), dùng `TASKS="tier1_lora_roi tier2_lora_all_g3"` ở bước 4.

---

## 1. Kiểm tra trên Mac trước khi thuê máy **\[MAC\]**

Kiểm **7 nguồn bắt buộc** trên Google Drive (5 nguồn gốc + 2 checkpoint mới cho Nấc 1):

```bash
rclone lsl gdrive:AutoCheckout/ --max-depth 1 --include 'autocheckout-data.tar' --include 'gpu_bundle_r3.zip'
rclone lsl gdrive:AutoCheckout/gpu_bundle_r4/selections/ --include 'margin_k_B500_r3.json'
rclone lsl gdrive:AutoCheckout/ket_qua_gpu/al_r3_20261109_021108/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r3_real/task_5/ --include 'task_final.pth'
rclone lsl gdrive:AutoCheckout/ket_qua_gpu/al_r4_20261114_165406/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r4/task_5/ --include 'task_final.pth' --include 'run_info.json'
rclone lsl gdrive:AutoCheckout/ket_qua_gpu/al_r4_20261114_165406/relearn_active/scored/ --include 'al_margin_k_B500_r4.json'
rclone lsl gdrive:AutoCheckout/ket_qua_gpu/r4_lora_20261128_213550/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r4_lora/task_5/ --include 'task_final.pth' --include 'run_info.json'
rclone lsl gdrive:AutoCheckout/ket_qua_gpu/m6_roi_20261128_044951/update-model/m6_roi/ --include 'roi_classifier.pth'
```

**Đúng khi:** cả 7 lệnh đều liệt kê đủ file (không dòng nào trống).

Chuẩn bị sẵn để dán lên máy Vast:
- Nội dung mục `[gdrive]` trong `cat ~/.config/rclone/rclone.conf`.
- `VAST_API_KEY` (Vast web → Account → API Keys) để máy tự huỷ sau khi chạy xong hết cả 3 nấc.

---

## 2. Thuê máy & Kết nối **\[WEB\]** → **\[MAC\]**

1. Mở https://cloud.vast.ai/ → chọn **1× RTX 4090 24 GB**, RAM ≥ 32 GB, ≥ 16 CPU, reliability ≥ 99%, mạng ≥ 200 Mbps.
2. Template: **PyTorch (Vast)**, kiểu **SSH**.
3. **Disk: 160 GB** (không để mặc định 10 GB; cần đủ chỗ cho 32 GB data + checkpoint Nấc 1–2 + dataset YOLO/RT-DETR Nấc 3).
4. Thuê máy, copy lệnh SSH rồi chạy trên Mac:

```bash
cd ~/Desktop/Finalprpject && bash vast.sh
ssh-add --apple-use-keychain ~/.ssh/id_ed25519
ssh vast2
```

**Đúng khi:** vào được shell của máy GPU.

---

## 3. Cài môi trường Python & rclone **\[GPU\]**

```bash
tmux new -s training
nvidia-smi && df -h /workspace && ssh -T git@github.com
```

**Đúng khi:** thấy RTX 4090 24 GB, `/workspace` còn ≥ 140 GB, GitHub chào đúng tài khoản.

Cài `rclone`, `vastai` và dán cấu hình Drive:

```bash
curl https://rclone.org/install.sh | bash
pip install -U vastai
mkdir -p ~/.config/rclone && nano ~/.config/rclone/rclone.conf
rclone lsd gdrive:AutoCheckout
```

**Đúng khi:** `rclone lsd` hiện `ket_qua_gpu`, `gpu_bundle_r4`, ...

Clone repo nhánh `feat/all-3-tiers` và cài `venv-pdp`:

```bash
cd /workspace
git clone -b feat/all-3-tiers git@github.com:GraduationProjec1/Model.git AutoCheckout-CL
cd /workspace/AutoCheckout-CL
git log -n 2 --oneline
pip install -U uv
uv venv --seed -p 3.10 /workspace/venv-pdp
source /workspace/venv-pdp/bin/activate
uv pip install --index-strategy unsafe-best-match -r configs/environment/requirements-lock-cu121.txt
uv pip install --no-deps -e .
uv pip install ultralytics
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

**Đúng khi:** `git log` hiện commit `d308504` (hoặc mới hơn) trên `feat/all-3-tiers`, và Python in `2.2.2+cu121 True <phiên bản ultralytics>`.

---

## 4. Tải dữ liệu & Chạy toàn bộ 3 nấc **\[GPU\]**

### Cách 1: Chạy trọn gói cả 3 nấc (tải 1 lần + chạy hết + tự sync Drive + tự huỷ máy)

```bash
cd /workspace/AutoCheckout-CL
source /workspace/venv-pdp/bin/activate
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9
export RCLONE_REMOTE="gdrive:AutoCheckout/ket_qua_gpu"
export VAST_API_KEY="<DAN_VAST_API_KEY_CUA_BAN>"
export AUTO_DESTROY=1

bash scripts/vast_run_all_3_tiers.sh
```

- Khi thấy bắt đầu tải hoặc vào `tier1_lora_roi`, bấm `Ctrl-b` rồi `d` để thoát tmux; có thể đóng Terminal và tắt Mac.
- **Cơ chế an toàn:**
  - Đồng bộ lên Google Drive **ngay sau khi xong mỗi nấc** (`gdrive:AutoCheckout/ket_qua_gpu/<task>_<timestamp>/`).
  - Nấc 2 (`r4_lora_all_g3`) có **fail-fast**: nếu thiếu teacher hoặc `logit_kd` không chạy → báo lỗi ngay ở step 1 chứ không đốt GPU.
  - Nếu có bất kỳ nấc nào lỗi, script vẫn chạy tiếp các nấc còn lại, rồi cuối cùng chỉ **STOP** máy (không destroy) để giữ log/weights.
  - Chỉ **DESTROY** máy khi **cả 3 nấc đều qua** và đã sync Drive xong.

### Cách 2: Chạy tách 2 bước (kiểm setup trước khi tốn GPU)

```bash
# Bước A: chỉ tải dữ liệu + checkpoint r4_lora & roi_classifier.pth, kiểm md5 và dry-run (~30-45 phút)
bash scripts/vast_run_all_3_tiers.sh --setup-only

# Bước B: chạy chuỗi 3 nấc trên GPU
bash scripts/vast_run_all_3_tiers.sh --run-only
```

### Cách 3: Chạy riêng từng nấc hoặc tuỳ chỉnh

```bash
# Ví dụ chỉ chạy Nấc 1 + Nấc 2 (~4,5 giờ):
TASKS="tier1_lora_roi tier2_lora_all_g3" bash scripts/vast_run_all_3_tiers.sh

# Chỉ chạy lại Nấc 3 (khi đã tải dữ liệu trước đó):
TASKS="tier3_decoupled_cl" bash scripts/vast_run_all_3_tiers.sh --run-only

# Nấc 3 với backbone DINOv2 thay vì ConvNeXt-Tiny:
ROI_ARCH=dinov2_vits14 TASKS="tier3_decoupled_cl" bash scripts/vast_run_all_3_tiers.sh --run-only
```

---

## 5. Theo dõi tiến độ

**Trên Mac (không cần SSH):**
```bash
rclone lsd gdrive:AutoCheckout/ket_qua_gpu/ | grep -E "tier1_lora_roi|tier2_lora_all_g3|tier3_decoupled_cl"
```

**Trên máy GPU:**
```bash
ssh vast2
tmux a -t training
# Xem log chính trực tiếp:
tail -f /workspace/AutoCheckout-CL/data/training/update-model/vast_logs_*/master_execution.log
```

**Đúng khi:**
- **Nấc 1 (`tier1_lora_roi`):** `al_score` khớp `69.45%` của `r4_lora`, sau đó `roi_refine_eval` in `base=69.45% -> refined=...` (kỳ vọng > 82.08%).
- **Nấc 2 (`tier2_lora_all_g3`):** thấy cột **`LKD=...`** trên progress bar ngay từ Epoch 0; đến bước `roi_refine_train` thấy `selection=ALL Val-A pool` (~2.314 ảnh thật).
- **Nấc 3 (`tier3_decoupled_cl`):** thấy đủ 4 chặng `BƯỚC 1/4` (dataset 1 lớp, 0 overlap) → `BƯỚC 2/4` (RT-DETR @ 960px) → `BƯỚC 3/4` (`prototype` & `replay_kd` 5 task) → `BƯỚC 4/4` (`al_score`).

---

## 6. Lấy kết quả về Mac **\[MAC\]**

Liệt kê 3 thư mục mới trên Drive:
```bash
rclone lsd gdrive:AutoCheckout/ket_qua_gpu/ | grep -E "tier1_lora_roi|tier2_lora_all_g3|tier3_decoupled_cl"
```

Tải nhanh toàn bộ file kết quả, log, error breakdown (bỏ qua file `.pth`/`.ckpt`/`.npz`/`.pt` nặng):
```bash
RID=<RUN_ID>
rclone cat gdrive:AutoCheckout/ket_qua_gpu/$RID/logs/run_metadata.txt | grep 'KIỂM TRA\|CẢNH BÁO\|Exit Code'
rclone copy gdrive:AutoCheckout/ket_qua_gpu/$RID ~/Desktop/Finalprpject/ket_qua_gpu/$RID \
    --exclude '**/last.ckpt' --exclude '**/cache/**' --exclude '*.pth' --exclude '*.ckpt' --exclude '*.npz' --exclude '*.pt' --progress
```

*(Nếu cần tải checkpoint thắng về để triển khai ở quầy, chạy lại `rclone copy` bỏ `--exclude '*.pth'` / `--exclude '*.pt'` cho đúng thư mục đó.)*

**Các file kết quả quan trọng cần đọc:**
- **Nấc 1 (`tier1_lora_roi_*`):**
  - `update-model/tier1_lora_roi/m6_roi_r4_lora.json` (`base` vs `refined`, `sign_p`, `stable_halves`, `decision`)
  - `relearn_active/scored/m6_roi_r4_lora.json` (điểm Val-B so trực tiếp với `m6_roi` 82.08%)
- **Nấc 2 (`tier2_lora_all_g3_*`):**
  - `relearn_active/scored/al_margin_k_B500_r4_lora_all_g3.json` & `_robust.json` (điểm detector thuần)
  - `update-model/error_breakdown_al_margin_k_B500_r4_lora_all_g3/error_breakdown.json` (`miss`, `swap`, `falls`)
  - `update-model/tier2_lora_all_g3_roi/train_summary.json` (RoI-Refine train trên 2.314 ảnh thật)
  - `update-model/tier2_lora_all_g3_roi/m6_roi_r4_lora_all_g3_pool.json` (điểm cuối Nấc 2)
- **Nấc 3 (`tier3_decoupled_cl_*`):**
  - `update-model/decoupled_cl/recognizer_prototype/cl_metrics.json` (`ACC`, `Forgetting`, `BWT` — Mode A)
  - `update-model/decoupled_cl/recognizer_replay_kd/cl_metrics.json` (`ACC`, `Forgetting`, `BWT` — Mode B)
  - `relearn_active/scored/decoupled_prototype.json` & `decoupled_replay_kd.json` (điểm Val-B chuẩn qua `al_score`)

---

## 7. Xử lý sự cố nhanh

| Hiện tượng | Cách xử lý |
|---|---|
| Nấc 1 báo `[THIẾU] task_final.pth` hoặc `roi_classifier.pth` (exit code 3) | Kiểm lại 2 lệnh `rclone lsl` cuối ở Mục 1. Nếu tên thư mục trên Drive khác, ghi đè biến `LORA_SRC=...` / `ROI_SRC=...` trước khi chạy. |
| Nấc 2 báo `RuntimeError: --logit_kd > 0 ... requires a teacher` | Kiểm lại `git log -n 1` xem đang đúng nhánh `feat/all-3-tiers` (commit `2b2e55e` trở lên). |
| Nấc 3 bị CUDA OOM khi train RT-DETR @ 960px | Chạy lại riêng Nấc 3 với `DET_IMGSZ=800 TASKS="tier3_decoupled_cl" bash scripts/vast_run_all_3_tiers.sh --run-only`. |
| Máy bị Vast thu hồi giữa chừng | Thuê máy mới, chạy lại `TASKS="<các nấc chưa xong>" bash scripts/vast_run_all_3_tiers.sh`. Các nấc đã xong đã có sẵn trên Drive. |
| Máy không tự huỷ sau khi xong | Lên https://cloud.vast.ai/ bấm **Destroy** thủ công (Stop vẫn tính tiền ổ đĩa 160 GB). |
