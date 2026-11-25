---
phase: planning
title: Query và attention cho PDP — two-stage, cross-attn hai luồng, query từ SAM (bản 2)
description: Kế hoạch 3 ý tưởng lấy từ DAMM (arXiv 2508.04868), viết lại ngày 25/11 trên nền feat/attn-prompt (đã có A, B, C1)
---

# Plan Q (bản 2): Q1 two-stage, Q2 hai luồng, Q3 SAM

**Repo**: `AutoCheckout-CL-perf`. **Nhánh**: `feat/query-attn`, tạo từ `feat/attn-prompt` @ `1f74be8` (A, B, C1, lệnh `attn_e1..e5`).
**Lập**: 24/11/2026. **Viết lại**: 25/11/2026.
**Độ phức tạp**: Lớn. Q1 và Q2 đổi đường tính của decoder, nên phải chạy lại FSA → EXP-E1 (5 task).

## 0. Thay đổi so với bản 1, và lý do

| # | Bản 1 | Bản 2 | Lý do |
|---|---|---|---|
| 1 | Gốc `perf/two-pass-reuse` | Gốc `feat/attn-prompt` | A/B/C1 sửa đúng các file Q cần sửa (`modeling_deformable_detr.py`, `engine.py`, `runtime.py`, `two_pass.py`). Đi từ gốc cũ thì xung đột chắc chắn xảy ra |
| 2 | Số r4: swap 566, miss 654, extra 240 | **swap 564; miss 297 / miss_nms 85 / miss_threshold 246 (tổng 628); extra 214** (dup 6, shift 165, bg 43) | Lấy từ `ket_qua_gpu/_phan_tich/out/error_breakdown_r4/error_breakdown.md` (cAcc 0,6828) |
| 3 | "Mức E1" | **EXP-E1** (5 task, `configs/exp/E1.sh`) | Trùng tên với E1 của kế hoạch chạy (`attn_e1`, tức lượt FB-FT `_r4_pq`). Trong plan này, **E1 luôn viết là EXP-E1** |
| 4 | Task 1.3 chỉ nghi ngờ đầu objectness | **3 lỗi chặn Q1, đã xác minh** (§2, F-Q1..F-Q3) | Bật two-stage mà không sửa thì FSA crash, còn EXP-E1 không học được lớp mới |
| 5 | Q1: "proposal hai lượt giống nhau" | Chỉ đúng khi eval có P1. **Lúc train encoder chạy 2 lần (dropout)**, nên top-k có thể khác nhau | Như F7 của plan B/C1: phải truyền top-k từ lượt 1 sang lượt 2 |
| 6 | Q2 Task 2.2 tạo `prompts.cross_delta_*` | **Dùng lại B** (`prompts.xattn_*`, `--prompt_cross_attn`) | B đã làm đúng việc này (W = 0, β nhỏ, log `B: epoch`). Q2 chỉ còn việc tách luồng |
| 7 | Q3 **thay** 100 trong 300 query để `query_tf` giữ kích thước | Q3 **thêm** K query SAM sau 300 query, theo cơ chế của C1 (`given=`, lượt 2 dùng lại) | A đã bỏ `query_tf`. C1 cho thấy 300 + K chạy được. Q3 thành module ngoài `decoder`, nên **chạy được theo cách rẻ** (fine-tune từ r3_real, như r4), không cần FSA |
| 8 | Cổng G0-SAM đo trên "vật bị sót" | Đo trên **297 vật `miss`**. `miss_nms` / `miss_threshold` là lỗi chính sách đếm (việc của C0) | SAM chỉ cứu được vật mô hình không thấy |

## 1. Quan hệ với kế hoạch chạy `2026-11-25-ke-hoach-chay.md`

| Phần của plan Q | Cần chờ kết quả của kế hoạch chạy? | Chờ cái gì |
|---|---|---|
| Giai đoạn 0 (baseline EXP-E1, cổng G0-SAM) | **Không**. G0-SAM chạy CPU/MPS | — |
| Code Q1 (sửa 3 lỗi chặn, nối cờ, test) | **Không** | — |
| **Chạy GPU** Q1 (FSA_2S → EXP-E1_2S) | **Có**, theo quyết định 25/11 (plan B/C1 §7) | E4 (A + C1): `miss` có giảm không. Không giảm thì query từ đề xuất encoder không có ích, bỏ Q1 |
| Code Q2 (tách luồng) | **Không** | — |
| **Chạy GPU** Q2 | **Có** | E2 (A + B): swap có giảm không. B không có ích thì bỏ Q2 |
| Q3 (code và chạy) | Một phần | Cổng G0-SAM. Chạy theo cách rẻ nên cần nền A hay r4 đã chốt ở Điểm dừng 3 (đọc E1) |

Kết luận: **code và đo CPU làm song song với lượt GPU `attn_e*`**. Chỉ việc thuê GPU cho Q1/Q2 phải chờ E2/E4.
Hai lượt GPU khác nhau: `attn_e*` fine-tune task 5 từ r3_real (khoảng 3 giờ). Q1/Q2 chạy FSA + EXP-E1 5 task (lâu hơn nhiều). Không ghép chung chuỗi lệnh trên một máy khi chưa ước lượng thời gian.

## 2. Sự thật từ code (kiểm lại trên `1f74be8`)

| # | Sự thật | Vị trí | Hệ quả |
|---|---|---|---|
| F-Q1 | **Bật two-stage thì `class_embed` mang tên `model.decoder.class_embed.*`** (HF gán `self.model.decoder.class_embed = self.class_embed`, và `named_parameters` gặp `model` trước). Đã kiểm bằng tiny DETR. `--freeze backbone,encoder,decoder` của EXP-E1 sẽ **đóng băng cả đầu phân lớp**, lớp mới không học được. Với box refine, `bbox_embed` cũng thành `model.decoder.bbox_embed.*` | `modeling_deformable_detr.py:1909-1922`; luật freeze `engine.py:790-800` | Q1 phải xử lý. Cách nhỏ nhất: EXP-E1_2S thêm `--tune_after_task1 class_embed` (cơ chế M5 có sẵn, `engine.py:47-58`, `794`). Có test `requires_grad` |
| F-Q2 | Loss của `enc_outputs` được tính (nhãn nhị phân, đúng như HF; khóa `*_enc`), **nhưng không được cộng vào loss**: `weight_dict` không có khóa `_enc`, mà `loss = sum(... if k in weight_dict)` | `modeling_deformable_detr.py:2061-2072`; criterion `:2169+` (đoạn `enc_outputs`) | Thêm `{k + '_enc': v}` vào `weight_dict` khi `two_stage`. Không sửa thì đầu objectness của encoder không bao giờ học, top-k gần như ngẫu nhiên |
| F-Q3 | `training_step` log mọi khóa của `loss_dict` qua `short_map[k]`; `short_map` không có `loss_ce_enc`, `loss_bbox_enc`, `loss_giou_enc` | `engine.py:600-603` | **KeyError ở bước train đầu tiên** khi bật two-stage. Thêm khóa vào `short_map` |
| F-Q4 | `--two_stage`, `--with_box_refine` có trong parser nhưng không đi vào config | `pdp/main.py:114-117`; `runtime.model_config` `:72-95` | Như bản 1 Task 1.1 |
| F-Q5 | `on_after_backward` xóa gradient hàng `[:PREV_INTRODUCED_CLS]` của **mọi** đầu `class_embed`, kể cả đầu encoder (`class_embed[-1]`) | `engine.py:621-630` | Từ task 2, cột 0 (objectness) của đầu encoder được giữ nguyên. Đây là điều ta muốn. Các cột khác của đầu này học vô ích nhưng không dùng tới. Không cần tách đầu objectness riêng, chỉ cần test khẳng định |
| F-Q6 | `QueryProposals` (C1) chặn `two_stage` | `modeling_deformable_detr.py:1536-1538` | Q1 và C1 loại trừ nhau. Đúng ý: Q1 là bản đầy đủ của C1 |
| F-Q7 | Nhánh two-stage không tạo `query_position_embeddings`. A (`per_query_prompt`) và `local_query` có thể giả định có nó | `:1533-1534` | Task 1.4 phải chạy test A với two-stage. Hỏng thì ghi rõ tổ hợp nào bị chặn |
| F-Q8 | Train: encoder của student chạy 2 lần. Top-k two-stage của lượt 2 có thể khác lượt 1 | `two_pass.py`, `engine.common_step` | Truyền `topk_proposals` của lượt 1 sang lượt 2, cùng cách `given=` của C1 |
| F-Q9 | Deformable cross-attn: offset và trọng số đều sinh từ `hidden_states + position_embeddings`; B cộng thêm `xattn_delta` | `:658-690` | Q2 tách luồng phải giữ đường `xattn_delta` của B |
| F-Q10 | `error_breakdown.json` chỉ lưu lỗi theo (loại, nhãn, số lượng) mỗi ảnh, **không có box** của vật bị sót. Box nằm trong `explain_image` (vòng `for g, label in enumerate(gt_labels)`) | `tools/error_breakdown.py:63-87`, `breakdown` `:98-131` | Cần thêm cách xuất box GT của vật `miss` (§4 Task 0.3) |
| F-Q11 | Freeze theo phần tên; `--new_params` chỉ đổi lr | `engine.py:790-800`, `851` | Module mới đặt ngoài `decoder`/`encoder` (như bản 1) |
| F-Q12 | Kết quả FSA/EXP-E1 cũ chỉ còn **metrics** (`results/experiments/{FSA,E1}/metrics_*.json`). File dự đoán và checkpoint nằm ở `/data/runs/` trên máy GPU cũ, **không còn** (không có trên máy local, không có trên Drive) | §4.0 | Baseline EXP-E1 chỉ gồm các chỉ số đã tính. Không phân rã lỗi được ở mức EXP-E1 nếu không chạy lại |
| F-Q13 | `SamSegmenter` **chỉ có chế độ box làm prompt** (`self.model(img, bboxes=[box])`), không có chế độ tự sinh mask. Trên Mac chưa môi trường nào cài `ultralytics` | `data/archive/scripts/02_extract_objects.py:109-141` (ở thư mục gốc `Finalprpject`) | Không dùng lại được `SamSegmenter`. Gọi thẳng `ultralytics.SAM(...)` không prompt; cài `ultralytics` vào venv riêng |

## 3. Mẫu code

Như bản 1: cờ kiểu `pdp/main.py` (mã đứng đầu help), lỗi cấu hình bằng `raise ValueError`, log `print(f'<MÃ>: ...', file=args.log_file)`, test `tests/test_pdp_<mã>_<tên>.py` dùng `pdp_helpers` (`TINY_DETR`, `make_trainer`, `pdp_args`, `make_batch`), so `torch.equal`. Chuyển checkpoint theo `engine.migrated_state` và `runtime.UPGRADES` (cách A/B/C1 đã làm).

## 4. Giai đoạn 0: đo và cổng (không đổi kiến trúc, không chờ GPU)

### Task 0.1: Nhánh ✅
`feat/query-attn` từ `feat/attn-prompt` @ `1f74be8`.

### 4.0 Kiểm tra dữ liệu (25/11) ✅

| Cần cho | File | Trạng thái |
|---|---|---|
| G0-SAM | `pred_val.npz` của r4 (`EXP-FB-FT-al_margin_k_B500_r4/task_5`) | ✅ Đã tải từ Drive về `../ket_qua_gpu/al_r4_20261114_165406/update-model/relearn-fix-v2/runs/EXP-FB-FT-al_margin_k_B500_r4/task_5/pred_val.npz` (7,0 MB) |
| G0-SAM | Ngưỡng của r4 (`al_score`) | ✅ `../ket_qua_gpu/al_r4_20261114_165406/relearn_active/scored/al_margin_k_B500_r4.json` |
| G0-SAM | Task config | ✅ `../ket_qua_gpu/al_r4_20261114_165406/logs/config_snapshot/relearn/task_config_relearn.json` |
| G0-SAM | Nhãn Val-B | ✅ `.../relearn-fix-v2/inputs/val_b/val_full.json`, md5 `9ead40f5…` trùng `_phan_tich/data/relearn/meta/val_b.json`. 2897 ảnh, 35582 vật |
| G0-SAM | Ảnh Val-B | ✅ `../data/archive/val2019/` (ảnh gốc 1847×1847, cùng hệ tọa độ với nhãn) |
| G0-SAM | Trọng số SAM | ✅ `../AutoCheckout-CL/sam2.1_b.pt`, `sam2.1_l.pt` |
| G0-SAM | `ultralytics` | ✅ (25/11) `/tmp/venv-sam`: `ultralytics==8.4.218 --no-deps` + file `.pth` trỏ vào site-packages của `../AutoCheckout-CL/.venv` (torch 2.2.2, opencv, pycocotools), khỏi tải lại torch qua mạng chậm. **MPS cho mask sai** (torch 2.2.2: 0-1 mask/ảnh, box 600×600 ra mask 1,9 triệu px), **phải chạy `--device cpu`**: khoảng 26,5 s/ảnh, 11 mask/ảnh. Thử 5 ảnh: recall 2/2 vật `miss`, 19/19 vật đối chứng |
| Kiểm lại đầu vào | `python -m tools.error_breakdown` trên 4 file trên (chạy trong `AutoCheckout-CL-perf`, venv `../AutoCheckout-CL/.venv`, nạp `autocheckout` của repo perf) | ✅ **Khớp từng số với r4**: cAcc 0,6828; swap 564; miss_nms 85; miss_threshold 246; miss 297; extra 6/165/43. **258 ảnh** có ít nhất một vật `miss` |
| Baseline EXP-E1 | `results/experiments/E1/metrics_cl_{val,test}.json`, `metrics_count_test*.json`; `results/experiments/FSA/...` | ✅ Còn metrics. ❌ Không còn dự đoán, checkpoint (F-Q12) |

Số EXP-E1 cũ (test, sau task 5): mAP@A AP50 **0,6807**, AP 0,5818; mAP@C AP50 0,9472; mAP@P AP50 0,6450; quên trung bình **0,2446**; trung bình hàng cuối của ma trận 0,7651. FSA (task 1): AP50 0,9815.
**cAcc đếm của EXP-E1 sụp từ task 2** (test cAcc 0,0250 ở task 2, 0,0023 ở task 5; mCCS lớp mới 5,7). Vì vậy **không dùng cAcc làm chỉ số ở mức EXP-E1**.
EXP-E1 dùng bộ chia `tasks_100-4x25_seed0` (ảnh RPC, 225 lớp), khác dữ liệu AL r4. Val-B/`al_score` không áp dụng được.

### Task 0.2: Baseline EXP-E1
- **Làm**: gom số cũ vào `results/query_attn/EXP-E1_baseline.json` (đọc từ `results/experiments/{FSA,E1}`, không tính lại): mAP@C/P/A, M2, ma trận AP50, quên; ghi md5 của nhãn test/val trong file metrics để các lượt Q so cùng nhãn.
- Tham số (`tools/count_params.py`) và FPS (`pdp/benchmark.py`) chỉ phụ thuộc kiến trúc: đo trên chính máy GPU chạy FSA_2S, cho cả cấu hình gốc và cấu hình Q, với trọng số ngẫu nhiên.
- **Kiểm tra**: `tools/eval_cl.py` trên run mới (EXP-E1_2S) ra đúng các khóa như file cũ, cùng md5 nhãn.

### Task 0.3: Cổng G0-SAM
Tách làm hai bước, vì phần ghép cần `autocheckout` (venv perf), còn SAM cần `ultralytics` (venv riêng):

1. **`tools/miss_boxes.py`** (venv perf). Dùng lại `breakdown` của `tools/error_breakdown.py`, với một thay đổi nhỏ không đổi kết quả: `explain_image` trả thêm box GT của mỗi lỗi `miss*` (hoặc một hàm riêng gọi cùng `_match`/`_on`). Xuất `results/query_attn/r4_miss_boxes.json`: `{image_id, file_name, kind, label, box_xyxy}` cho mọi vật `miss`, `miss_nms`, `miss_threshold`.
   - **Kiểm tra**: đếm theo loại phải ra đúng 297 / 85 / 246, trên 258 ảnh có `miss`.
2. **`tools/sam_recall.py`** (venv SAM: `uv venv /tmp/venv-sam -p 3.10 && uv pip install ultralytics`, dùng torch MPS). Chạy `ultralytics.SAM('sam2.1_b.pt')` **không prompt** (chế độ tự sinh mask) trên 258 ảnh có `miss`, cộng 200 ảnh Val-B ngẫu nhiên (seed 0) để đo recall chung. Đổi mỗi mask thành box, lọc theo diện tích, rồi đo:
   - Recall (IoU box ≥ 0,5) trên 297 vật `miss` (chính) và trên mọi vật của 200 ảnh ngẫu nhiên (đối chứng).
   - Số mask mỗi ảnh; giây/ảnh trên MPS.
   - Lưu box SAM theo ảnh (`npz`) để Task 3.1 dùng lại nếu đạt.
   - **Trước khi chạy hết**: thử 5 ảnh để xác nhận chế độ không prompt của SAM 2.1 trong `ultralytics` hoạt động và ước lượng thời gian. Nếu không hoạt động, dùng lưới điểm làm prompt (32×32) qua `points=`.
- **Test** `tests/test_sam_recall.py` (không cần `ultralytics`): mask → box; lọc diện tích; recall trên ca dựng tay; `miss_boxes` trên một ảnh dựng tay ra đúng loại lỗi và box.
- **Cổng**: recall trên 297 vật `miss` **< 70% thì bỏ Q3**. Ghi thêm recall chung để biết SAM yếu riêng ở vật bị sót hay yếu nói chung.

## 5. Giai đoạn 1 — Q1: two-stage + box refine

Code làm ngay. **Chạy GPU chỉ khi E4 cho thấy `miss` giảm** (§1).

### Task 1.1: Nối cờ (F-Q4)
- `runtime.model_config`: không có snapshot thì đặt `config.two_stage`, `config.with_box_refine` từ cờ; có snapshot mà cờ khác thì báo lỗi (như `validate_runtime`).
- `two_stage` mà thiếu `with_box_refine` thì `raise ValueError`. `two_stage` cùng `--query_proposals > 0` đã bị chặn (F-Q6), thêm test.
- **Test** (`tests/test_pdp_q1_two_stage.py`): cờ vào config; snapshot cũ không đổi; tổ hợp sai bị chặn.

### Task 1.2: Sửa 3 lỗi chặn (F-Q1, F-Q2, F-Q3)
- `weight_dict` thêm khóa `_enc` khi `two_stage`; `short_map` thêm 3 khóa `_enc`.
- `configs/exp/E1_2S.sh`: `--tune_after_task1 class_embed`. Kiểm `bbox_embed` (bị khóa theo `decoder`) có đúng ý ở EXP-E1 không. EXP-E1 gốc không có `bbox_embed` trong `decoder`, nên so cùng điều kiện thì `bbox_embed` cũng phải theo đúng chính sách của EXP-E1 gốc.
- **Test**:
  - Một bước train với tiny two-stage: không KeyError; `loss` có phần `_enc` (đổi hệ số `_enc` thì `loss` đổi).
  - Task 2 với `--freeze backbone,encoder,decoder --tune_after_task1 class_embed`: `class_embed` có `requires_grad=True`; hàng lớp cũ và cột 0 của đầu encoder không đổi sau một bước (F-Q5).

### Task 1.3: Trọng số khởi đầu
- FSA_2S dùng `--repo_name SenseTime/deformable-detr-with-box-refine-two-stage`. `tools/download_pdp_pretrained.py` nhận `--repo-id` (hiện cố định `REPO_ID`, dòng 19).
- **Kiểm tra**: nạp checkpoint không thiếu/thừa khóa ngoài `class_embed`.

### Task 1.4: Hai lượt và prompt (F-Q7, F-Q8)
- Truyền `topk_proposals` của lượt 1 sang lượt 2 (eval có P1 và train), theo `given=` của C1.
- **Test**: top-k hai lượt giống hệt khi train có dropout (`torch.equal`); test P1 (`test_pdp_p1_reuse_features.py`) và test A (`test_pdp_a_per_query_prompt.py`) chạy được với cấu hình two-stage, hoặc tổ hợp không hỗ trợ bị chặn có thông báo.

### Task 1.5: Cấu hình và chạy
- `configs/exp/FSA_2S.sh`, `E1_2S.sh`: khác bản gốc ở `--two_stage --with_box_refine`, `--repo_name`, `--tune_after_task1 class_embed`.
- **Cổng G1** (so với số cũ ở §4.0, cùng nhãn test): mAP@A AP50 không giảm (≥ 0,6807), mAP@C AP50 không giảm (≥ 0,9472), quên tăng không quá 1 điểm (≤ 0,2546), FPS giảm không quá 15%. Không đạt thì Q2 dùng nền Deformable gốc.
- **Chưa đo được `miss` ở mức EXP-E1**, vì baseline không còn dự đoán (F-Q12). Có hai cách: (a) chỉ dùng AP và quên ở G1, còn `miss` đo ở Giai đoạn 4 (chuỗi r4, có `error_breakdown`); (b) chạy lại thêm FSA + EXP-E1 gốc trên cùng máy để có dự đoán baseline (tốn gấp đôi giờ GPU). **Mặc định (a)**. Run EXP-E1_2S vẫn lưu `pred_test.npz` để sau này so được.

## 6. Giai đoạn 2 — Q2: tách hai luồng trong cross-attn của decoder

Code làm ngay. **Chạy GPU chỉ khi E2 cho thấy B giảm swap** (§1).

| Luồng | Đầu vào | Sinh ra | Học khi nào |
|---|---|---|---|
| Vị trí | `position_embeddings` của query | `sampling_offsets` | FSA, sau đó đóng băng (nằm trong `decoder`) |
| Nội dung | `hidden_states` (đã qua self-attn có prompt) | `attention_weights` | FSA, sau đó đóng băng |
| Hiệu chỉnh prompt | **B** (`prompts.xattn_*`) | `Δoffset`, `Δweight` | Theo B |

### Task 2.1: Tách luồng
- `config.dual_stream`: bật thì `sampling_offsets(position_embeddings)`, `attention_weights(hidden_states)`; giữ nguyên đường cộng `xattn_delta` của B (F-Q9). Chỉ cross-attn của decoder. Khởi tạo từ hai lớp Linear cũ.
- **Test** (`tests/test_pdp_q2_dual_stream.py`): tắt thì giống hệt (`torch.equal`); bật thì đổi `position_embeddings` làm đổi offset mà không đổi trọng số, và ngược lại; bật cùng B với W = 0 thì giống hệt chỉ tách luồng.

### Task 2.2: Prompt chỉ ở luồng nội dung (ablation, tùy chọn)
- Thiết kế gốc của Q2 muốn prompt chỉ chỉnh **trọng số**. B chỉnh cả offset lẫn trọng số. Nếu cần đúng thiết kế: thêm cờ `--xattn_offset 0` để B bỏ `Δoffset`. Chỉ làm khi ablation cần.

### Task 2.3: Cấu hình và chạy
- `FSA_DS.sh`, `E1_DS.sh` (`--dual_stream 1`, cộng `--prompt_cross_attn 1` cho ablation b), trên nền thắng ở G1.
- **Ablation**: (a) chỉ tách luồng; (b) tách luồng + B.
- **Chỉ số thêm**: swap tách theo ảnh 1 task và ảnh nhiều task.
- **Cổng G2**: swap giảm, quên tăng không quá 1 điểm, cAcc không giảm.

## 7. Giai đoạn 3 — Q3: K query từ SAM (chỉ khi G0-SAM đạt)

Theo cách của C1: module ngoài `decoder`, thêm K query sau 300 query. **Chạy theo cách rẻ** (fine-tune task 5 từ r3_real, tên lượt chạy mới trong `R4_TAGS`, lệnh `attn_e*` mới), so trực tiếp với r4 và E4.

### Task 3.1: Cache đề xuất SAM
- `tools/sam_proposals.py`: SAM-B tự sinh mask trên train/val/test, lọc diện tích, lấy box (và đa giác K = 16 đỉnh nếu dùng), lưu `npz` theo `image_id` kèm hash tham số.
- **Không dùng box GT làm prompt SAM.**
- **Test**: mask chữ nhật ra đúng box/4 góc; đọc lại cache khớp.

### Task 3.2: Đưa vào mô hình
- Dataset trả `sam_boxes` (đệm đến K, có mặt nạ hợp lệ); collate ghép batch.
- Module `sam_query` (ngoài `decoder`), dùng lại `get_proposal_pos_embed` + `pos_trans` như C1: `query_pos, target` từ box SAM; điểm tham chiếu là tâm box (2 chiều, F4 của plan B/C1).
- Ghép sau 300 query (và sau K query C1 nếu bật cả hai). Hai lượt nhận cùng `sam_boxes` (truyền từ batch, nên tự giống nhau).
- `migrated_state`/`UPGRADES`: cho thiếu khóa `sam_query.*`.
- **Test**: không có `sam_boxes` thì giống hệt; ảnh không có mask hợp lệ không lỗi; `sam_query` có gradient, `decoder` `requires_grad=False`.

### Task 3.3: Chạy và đo chi phí thật
- Lượt chạy `_r4_pqs` (A + SAM). **FPS tính cả thời gian SAM** (từ Task 0.3).
- **Cổng G3**: `miss` giảm so với r4 và E4; ghi tổng thời gian mỗi ảnh.

### Task 3.4 (tùy chọn): chưng cất để bỏ SAM lúc suy luận
Như bản 1. Lập plan riêng.

## 8. Giai đoạn 4: so với r4 bằng cả chuỗi
- Q1/Q2 (đổi kiến trúc decoder): phương án thắng ở mức EXP-E1 chạy lại FB-FT → AL r2 → r3_real → r4, cùng `selections/margin_k_B500_r*.json`, rồi tính cAcc calib Val-B.
- Q3: đã so trực tiếp với r4 ở Task 3.3.
- **Báo cáo**: swap / miss (3 loại) / extra so với 564 / 297-85-246 / 214; quên; tham số; FPS; phần tăng do kiến trúc và phần do chuỗi AL.

## 9. Quyết định

| # | Câu hỏi | Chốt (25/11) |
|---|---|---|
| 1 | Baseline EXP-E1 | Dùng metrics cũ còn lại (§4.0). G1 so theo AP và quên; `miss` đo ở Giai đoạn 4 (§5 Task 1.5, cách a) |
| 2 | Thứ tự code | **G0-SAM trước** (Task 0.3), rồi Task 0.2, rồi Q1 (Task 1.1-1.4), rồi Q2 (Task 2.1). Không thuê GPU cho Q đến khi có E2/E4 |
| 3 | Q3 chạy theo cách rẻ (từ r3_real) thay vì FSA → EXP-E1 | Đồng ý |

### Thứ tự công việc

| Bước | Việc | Máy | Điểm dừng |
|---|---|---|---|
| 1 | Test `tests/test_sam_recall.py` (đỏ) → `tools/miss_boxes.py` → kiểm 297/85/246 | CPU | — |
| 2 | Venv SAM, thử 5 ảnh (chế độ không prompt, thời gian) | MPS | Báo thời gian ước lượng trước khi chạy hết |
| 3 | `tools/sam_recall.py` trên 258 + 200 ảnh | MPS | **Cổng G0-SAM**: báo recall, bạn quyết Q3 |
| 4 | Task 0.2: gom baseline EXP-E1 | CPU | — |
| 5 | Q1 Task 1.1 → 1.4 (test trước), toàn bộ test PDP | CPU | — |
| 6 | Q2 Task 2.1 (test trước), toàn bộ test PDP | CPU | — |
| 7 | Commit, push nhánh `feat/query-attn` | — | **Chờ E2/E4** trước khi thuê GPU cho Q1/Q2 |

## 10. Lệnh kiểm tra

```bash
python -m pytest tests -q -m "not slow"
python -m pytest tests/test_pdp_q1_two_stage.py tests/test_pdp_q2_dual_stream.py tests/test_sam_recall.py -q
# hồi quy: cờ mới tắt thì mọi test PDP (gồm A, B, C1, P1) phải xanh
python -m pytest tests/test_pdp_*.py tests/test_p1_check.py -q
```

## 11. Rủi ro

| Rủi ro | Khả năng | Giảm thiểu |
|---|---|---|
| Two-stage chạy không lỗi nhưng đầu phân lớp/objectness không học (F-Q1, F-Q2) | **Chắc chắn nếu không sửa** | Task 1.2 và test `requires_grad`, test loss có `_enc` |
| Top-k khác nhau giữa hai lượt khi train, làm hỏng ghép query của A | Cao | Task 1.4 |
| Chạy Q1/Q2 trước khi có E2/E4, phí giờ GPU | Trung bình | §1: chỉ code, không thuê GPU |
| Tách luồng làm lệch khỏi checkpoint, FSA cần nhiều epoch hơn | Trung bình | Khởi tạo từ Linear cũ; so loss FSA với bản gốc |
| SAM chậm | Cao | Đo ở Task 0.3; SAM-B; chưng cất |
| SAM không bắt được vật bị sót (che khuất, dính nhau) | Chưa biết | Cổng G0-SAM |
| Chọn cấu hình theo Val-B, kết quả lạc quan | Trung bình | Chọn trên Val-A-calib; Val-B chỉ báo cáo |
| Mức tăng nằm trong dao động giữa các seed | Trung bình | Phương án thắng chạy thêm 1-2 seed |

## 12. Tiêu chí hoàn thành
- [x] Kiểm dữ liệu cho G0 (§4.0)
- [ ] G0: `r4_miss_boxes.json` khớp 297/85/246; kết quả G0-SAM; `EXP-E1_baseline.json`
- [ ] Q1: cờ nối, 3 lỗi chặn sửa, test xanh; chạy GPU khi E4 đạt; quyết định G1
- [ ] Q2: tách luồng, test xanh; chạy GPU khi E2 đạt; quyết định G2
- [ ] Q3 (nếu G0-SAM đạt): cache SAM, lượt `_r4_pqs`, FPS gồm SAM, quyết định G3
- [ ] Giai đoạn 4 cho phương án thắng
- [ ] Mọi test PDP xanh khi tắt cờ mới
