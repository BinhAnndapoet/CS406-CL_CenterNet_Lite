# ĐỀ XUẤT PHƯƠNG PHÁP CL-CenterNet-Lite

> **Contrast-enhanced Lesion-aware Lightweight CenterNet**  
> **Bài toán:** Phát hiện và định vị vùng mờ nghi ngờ viêm phổi (lung opacity) trên ảnh X-quang ngực.  
> **Dataset:** RSNA Pneumonia Detection Challenge / phiên bản RSNA Preprocessed Dataset được mô tả trong `CS406_Report.pdf`.  
> **Ràng buộc:** **Không sử dụng pretrained weights**, huấn luyện toàn bộ mô hình từ khởi tạo ngẫu nhiên; ưu tiên chi phí tính toán và thời gian huấn luyện thấp.  
> **Tình trạng:** Đề xuất kỹ thuật và kế hoạch kiểm chứng; **chưa phải kết quả thực nghiệm đã đạt được**.

---

## 0. Tóm tắt điều hành

### 0.1. Mục tiêu

Xây dựng một object detector nhẹ, có thể huấn luyện **từ đầu** trên cùng nguồn dữ liệu RSNA, đồng thời hướng tới ba mục tiêu:

1. **Chất lượng:** hướng tới vượt mAP = **0.3167** của Faster R-CNN và F1 = **0.6554** của Anchor-Free Detector được trình bày trong báo cáo cũ, **nếu quy trình đánh giá có thể so sánh trực tiếp**.
2. **Hiệu quả:** giảm tổng thời gian huấn luyện, bộ nhớ GPU và số tham số so với kiến trúc Dual-Stream ResNet50 + Attention; đo bằng số liệu thực tế, không suy diễn từ số epoch.
3. **Tính học thuật:** có baseline, ablation, phân tích lỗi, kiểm tra tổng quát hóa và demo đúng yêu cầu môn CS406.

### 0.2. Hướng đề xuất

**CL-CenterNet-Lite** sử dụng:

- **Early fusion hai kênh:** ảnh gốc grayscale + ảnh được tăng tương phản bằng CLAHE.
- **Một backbone CNN nhỏ:** huấn luyện từ đầu, không dùng ResNet50 pretrained hoặc teacher model.
- **Lightweight FPN:** hợp nhất đặc trưng từ nhiều độ phân giải.
- **Center-based detection head:** dự đoán heatmap tâm tổn thương, kích thước hộp và độ lệch tâm; không cần anchor hay RPN.
- **Localization loss cải tiến:** kết hợp các loss cơ bản với GIoU, nếu thực nghiệm chứng minh có lợi.

**Giả thuyết nghiên cứu:** Đối với ảnh X-quang có vùng bệnh tương phản thấp, ghép hai cách biểu diễn độ tương phản tại đầu vào và sử dụng center-based detector với backbone nhẹ có thể tạo cân bằng tốt hơn giữa chất lượng phát hiện và chi phí huấn luyện so với kiến trúc hai luồng có attention phức tạp.

> **Quan trọng:** Không thể cam kết phương pháp mới chắc chắn tốt hơn trước khi chạy và đo trên cùng dữ liệu, evaluator và thiết lập. Hơn nữa, kết quả cũ có thể dùng pretrained weights; kết quả từ-scratch của phương pháp mới cần được trình bày trung thực như một điều kiện thực nghiệm khác.

---

## 1. Căn cứ từ hai tài liệu đã cung cấp

### 1.1. Đồ án CS406 yêu cầu những gì?

Theo `CS406_Yeu_cau_do_an_Xu_ly_anh_va_Ung_dung(4).docx`, đồ án cần:

- Phát biểu bài toán theo chuỗi **Input → Processing/Model → Output → Evaluation**.
- Mô tả nguồn dataset, thống kê dữ liệu, cách gán nhãn và chia **Train/Validation/Test**; tránh **data leakage**.
- Giải thích pipeline, thuật toán, kiến trúc, loss, optimizer và các hyperparameter.
- Có ít nhất một **baseline** và so sánh thực nghiệm trên test chưa dùng để chọn mô hình.
- Phân tích trường hợp đúng/sai, nguyên nhân và hạn chế.
- Có demo thật, source code có thể tái lập, README và báo cáo kỹ thuật.
- Để đạt mức tốt, nên có cải tiến hợp lý, **ablation study** và đánh giá generalization.

### 1.2. Kết quả tham chiếu trong báo cáo CS406 cũ

Nguồn: `CS406_Report.pdf`, mục **5.4**, Bảng **5.8** (trang PDF 31).

| Mô hình | ROC-AUC | F1-score | mAP được báo cáo, IoU 0.4–0.75 |
|---|---:|---:|---:|
| Faster R-CNN + ResNet50-FPN | 0.8713 | 0.6358 | **0.3167** |
| RetinaNet | 0.8415 | 0.5954 | 0.2475 |
| Anchor-Free Detector | **0.8867** | **0.6554** | 0.3065 |
| Dual-Stream Parallel Attention Fusion | 0.8681 | 0.6291 | 0.2876 |

Các kết quả cho thấy:

1. **Mô hình phức tạp hơn không mặc nhiên tốt hơn:** Dual-Stream PAFM thấp hơn baseline Faster R-CNN về mAP.
2. **Anchor-free đáng thử:** đạt AUC và F1 tốt nhất trong bảng cũ.
3. **Bài toán khó ở cả nhận diện lẫn định vị:** mô hình tốt nhất theo F1 không nhất thiết tốt nhất theo mAP.

**Cảnh báo về độ đo:** Trong mục 5.1.2 của báo cáo cũ, công thức được gọi là “Precision” chứa cả **FN** ở mẫu số: `TP/(TP+FP+FN)`. Biểu thức đó **không phải precision chuẩn** `TP/(TP+FP)`, và việc lấy trung bình nó qua các ngưỡng IoU không giống định nghĩa COCO mAP. Do đó, **không được mặc định** rằng mAP = 0.3167 có thể so trực tiếp với kết quả `torchmetrics.detection.MeanAveragePrecision` hoặc COCO evaluator. Phải xác định/chạy lại **đúng evaluator đã sinh ra các số cũ**, hoặc báo riêng hai hệ metric.

### 1.3. Những gì chưa thể kết luận từ PDF

Báo cáo ghi **30.227** mẫu training, **3.000** mẫu test, ảnh 512×512 và có `patientId`, bounding box, masks. Tuy nhiên, tài liệu không đủ để xác nhận:

- 30.227 là **số ảnh riêng biệt** hay số dòng annotation/record sau tiền xử lý.
- 3.000 ảnh test có ground truth phù hợp và công khai để đánh giá hay không.
- Tất cả baseline có cùng train/val/test split, số seed, quy trình threshold và evaluator hay không.
- Chi tiết đầy đủ của code cũ để tái lập các điểm mAP/F1/AUC.

Đây là **các việc phải kiểm tra bằng file dataset và code** trước khi phát biểu kết luận về mức cải thiện.

---

## 2. Phát biểu bài toán

### 2.1. Input

Một ảnh X-quang ngực grayscale:

\[
I\in\mathbb{R}^{H\times W\times 1}.
\]

Đầu vào sau tiền xử lý là hai kênh:

\[
X=\operatorname{Concat}\big(I_{\mathrm{norm}},\operatorname{CLAHE}(I)_{\mathrm{norm}}\big)
\in\mathbb{R}^{H\times W\times 2}.
\]

Cả hai kênh đi qua **một backbone duy nhất**, không phải hai mạng song song.

### 2.2. Output

Danh sách không hoặc nhiều dự đoán:

\[
\mathcal{D}=\{(x_1,y_1,x_2,y_2,s)_k\}_{k=1}^{N},
\]

trong đó `(x1, y1, x2, y2)` là bounding box, `s` là confidence score.

Một ảnh không có tổn thương có thể trả về danh sách rỗng.

### 2.3. Giới hạn lâm sàng

Ground truth của RSNA Pneumonia Detection Challenge chủ yếu mô tả **lung opacities**, không tự nó xác nhận một chẩn đoán viêm phổi trên mọi trường hợp. Trong báo cáo/demo, nên dùng cụm **“vùng mờ nghi ngờ viêm phổi”** và ghi rõ hệ thống là công cụ nghiên cứu, **không thay thế bác sĩ**.

### 2.4. Chuỗi xử lý

```text
Chest X-ray
   │
   ├── Original grayscale ────────────┐
   └── CLAHE-enhanced grayscale ──────┤
                                      ▼
                          Concatenate (2 channels)
                                      │
                                      ▼
                         Lightweight CNN Backbone
                                      │
                                      ▼
                            Lightweight FPN
                                      │
                                      ▼
                          Center-based Detection
                           ├── Center Heatmap
                           ├── Box Width/Height
                           └── Center Offset
                                      │
                                      ▼
                      Decode + Threshold + Top-K
                                      │
                                      ▼
                          Bounding Boxes + Scores
```

---

## 3. Vì sao không dùng Dual-Stream/Transformer?

| Khía cạnh | Dual-Stream PAFM trong PDF | CL-CenterNet-Lite đề xuất |
|---|---|---|
| Tiền xử lý | Hai view | Hai view nhưng ghép đầu vào |
| Backbone | Hai luồng qua ResNet50 | **Một** CNN nhỏ |
| Pretrained | Báo cáo dùng transfer learning từ ImageNet | **Không** dùng pretrained weights |
| Feature fusion | Cross-Attention/Parallel Attention | Convolution + FPN |
| Detection | Faster R-CNN, RPN, RoI head | Center heatmap + box regression |
| Anchor generator | Có | Không |
| Độ phức tạp triển khai | Cao | Thấp–trung bình |
| Khả năng huấn luyện nhanh hơn | — | **Giả thuyết cần đo** |
| Khả năng chính xác hơn | Không thể kết luận theo kiến trúc | **Cần kiểm chứng** |

**Lý do chọn mô hình nhẹ:** Không có pretrained weights, mạng quá sâu có thể cần nhiều tài nguyên/dữ liệu/lần điều chỉnh hơn để hội tụ. Tuy nhiên, CNN nhỏ cũng có rủi ro **underfitting**; cần kiểm tra train/validation curves thay vì suy ra trước.

---

## 4. Kiến trúc chi tiết CL-CenterNet-Lite

### 4.1. A — Contrast-enhanced early fusion

**Đầu vào ban đầu:** ảnh 1 kênh. Tạo thêm một view bằng CLAHE (Contrast Limited Adaptive Histogram Equalization).

\[
I_c=\operatorname{CLAHE}(I),\qquad
X=\operatorname{Concat}(I,I_c).
\]

Cấu hình thử ban đầu:

- `clipLimit`: 2.0 (thử ablation ở 1.0/2.0/3.0 nếu cần).
- `tileGridSize`: `(8, 8)`.
- Giữ nguyên tỉ lệ hình học giữa hai view.
- Resize ảnh về **384×384** ở thí nghiệm tiết kiệm thời gian.
- Dùng normalization tính trên **training set**, không lấy thống kê từ validation/test.

**Lưu ý:** CLAHE có thể khuếch đại nhiễu; không nên giả định ảnh được tăng tương phản luôn tốt hơn ảnh gốc. So sánh riêng `grayscale-only`, `CLAHE-only` và `early fusion` khi tài nguyên cho phép.

**Tối ưu thời gian:** Nếu dataset cố định, có thể cache hai view đã resize/CLAHE để giảm xử lý CPU trong mỗi epoch. **Chỉ cache phần xử lý cố định**; geometric augmentation ngẫu nhiên được áp dụng sau đó và phải đồng bộ với bounding boxes.

### 4.2. B — Lightweight CNN backbone từ đầu

Bắt đầu bằng CNN dạng residual nhỏ, khoảng 5 mức biểu diễn; không sử dụng checkpoint từ ImageNet, COCO hoặc mô hình y tế khác.

| Tầng | Đầu ra dự kiến | Kênh | Gợi ý khối |
|---|---|---:|---|
| Input | 384×384 | 2 | Original + CLAHE |
| Stem | 192×192 | 24 | `3×3 Conv, stride 2` |
| C2 | 96×96 | 32 | 2 residual blocks, downsample |
| C3 | 48×48 | 64 | 2 residual blocks, downsample |
| C4 | 24×24 | 128 | 2 residual blocks, downsample |
| C5 | 12×12 | 192 | 2 residual blocks, downsample |

Quy tắc thiết kế:

1. Sử dụng Conv-BN-SiLU hoặc Conv-GN-SiLU, tùy kích thước batch.
2. Có residual connections để hỗ trợ tối ưu từ-scratch.
3. Chỉ đưa **depthwise separable convolution** vào nếu benchmark cho thấy nhanh hơn trên GPU thực tế. FLOPs thấp hơn **không đảm bảo** latency thấp hơn.
4. Dùng `Kaiming initialization` cho convolution, không tải checkpoint.
5. Không làm backbone quá nhỏ khi mAP/F1 giảm rõ vì thiếu khả năng biểu diễn.

**Đây là blueprint kiến trúc**, chưa phải số parameters/FLOPs đã được đo.

### 4.3. C — Lightweight FPN

Dùng feature maps `{C2, C3, C4, C5}` từ backbone:

\[
P_5=\mathrm{Conv}_{1\times 1}(C_5),
\]
\[
P_i=\mathrm{Conv}_{1\times 1}(C_i)+\operatorname{Upsample}(P_{i+1}),\quad i=4,3,2.
\]

- Số kênh hợp nhất đề xuất: **96**.
- Dùng `3×3 Conv` sau fusion để giảm aliasing.
- Bản đầu tiên sử dụng **P2, stride 4** làm feature map detection duy nhất, giúp code nhỏ và dễ benchmark.
- Nếu nhiều vùng tổn thương lớn bị xử lý kém, có thể thử thêm head đa tỷ lệ; nhưng chỉ sau khi baseline đơn giản đã chạy ổn định.

### 4.4. D — Center-based detection head

Từ `P2` với kích thước `H/4 × W/4`, detector có **ba nhánh**:

1. **Heatmap head:** 1 kênh cho xác suất tâm tổn thương.
2. **Size head:** 2 kênh dự đoán `(w, h)` của bounding box.
3. **Offset head:** 2 kênh dự đoán offset `(Δx, Δy)` để khắc phục sai số lượng tử hóa do stride 4.

Các head gồm các convolution nhỏ và không cần RPN hoặc anchor generator.

#### Mã hóa nhãn

Với bounding box `(x1, y1, x2, y2)`:

\[
c_x=\frac{x_1+x_2}{2},\qquad c_y=\frac{y_1+y_2}{2},\qquad
w=x_2-x_1,\quad h=y_2-y_1.
\]

Trên feature map stride `s=4`, tọa độ tâm thực là:

\[
u=\frac{c_x}{s},\quad v=\frac{c_y}{s},\qquad
(i,j)=(\lfloor u\rfloor,\lfloor v\rfloor).
\]

Tạo Gaussian heatmap tại `(i,j)`:

\[
H(x,y)=\exp\left(-\frac{(x-i)^2+(y-j)^2}{2\sigma^2}\right).
\]

Nên tính `σ` (hoặc Gaussian radius) theo kích thước box, không dùng một giá trị cố định cho mọi tổn thương. Với nhiều box, lấy max của các Gaussian heatmap.

Tại tâm dương tính, target size có thể đặt là `w/s, h/s` (đơn vị feature-map cell) và offset là `u−i, v−j`.

**Trường hợp đặc biệt cần xử lý:**

- Ảnh âm tính: heatmap toàn 0; không tính size/offset/GIoU loss khi không có positive center.
- Box nhỏ, box sát biên, box bị cắt sau augmentation.
- Hai box có tâm rơi vào **cùng một cell**: cần quy tắc gán nhãn và ghi số trường hợp va chạm; cân nhắc tăng độ phân giải/head đa tỷ lệ nếu va chạm đáng kể.
- Nhiều tổn thương trên cùng ảnh: hỗ trợ nhiều peak.

#### Giải mã dự đoán

Với peak tại `(i,j)`, dự đoán `o=(o_x,o_y)` và `q=(q_w,q_h)`:

\[
\hat c_x=s(i+o_x),\qquad \hat c_y=s(j+o_y),
\]
\[
\hat w=sq_w,\qquad \hat h=sq_h.
\]

Khôi phục box:

\[
\hat B=\big(\hat c_x-\hat w/2,\;\hat c_y-\hat h/2,\;
\hat c_x+\hat w/2,\;\hat c_y+\hat h/2\big).
\]

Đặt ràng buộc `q_w, q_h > 0` bằng `softplus`, `exp` hoặc cơ chế phù hợp; kiểm soát numeric stability. Sau đó clamp box về giới hạn ảnh, lọc theo score, chọn Top-K. NMS có thể là tùy chọn và cần ablation vì center-based predictions đôi khi vẫn trùng lặp.

---

## 5. Hàm mất mát

### 5.1. Baseline loss

\[
\mathcal{L}_{\text{base}}
=\mathcal{L}_{\text{heatmap}}
+\lambda_s\mathcal{L}_{\text{size}}
+\lambda_o\mathcal{L}_{\text{offset}}.
\]

- `L_heatmap`: modified focal loss cho dense center heatmap.
- `L_size`: L1 hoặc Smooth L1 tại các vị trí tâm GT.
- `L_offset`: L1 hoặc Smooth L1 tại các vị trí tâm GT.
- Chỉ chuẩn hóa size/offset bằng **số positive centers**, dùng `max(1, N_pos)` để tránh chia cho 0.

### 5.2. Localization cải tiến với GIoU

\[
\mathcal{L}_{\text{total}}
=\mathcal{L}_{\text{heatmap}}
+\lambda_s\mathcal{L}_{\text{size}}
+\lambda_o\mathcal{L}_{\text{offset}}
+\lambda_g\mathcal{L}_{\text{GIoU}}.
\]

Tại các **GT-positive centers**, giải mã hộp từ size/offset dự đoán để tạo `B_pred` và so với `B_gt`:

\[
\mathcal L_{\mathrm{GIoU}}=1-\mathrm{GIoU}(B_{pred},B_{gt}).
\]

Dùng GT center cell để lấy prediction trong train giúp gradient lan truyền qua box regression; khi inference, center lấy từ heatmap dự đoán.

**Giá trị thử ban đầu, không phải tối ưu:** `λs = 0.1`, `λo = 1.0`, `λg = 0.2`. Tinh chỉnh dựa trên validation, báo rõ việc chỉnh siêu tham số. Đặc biệt, ablation **phải có bản không GIoU** để thấy thành phần này có thực sự giúp không.

### 5.3. Tránh lỗi phổ biến

- Không tính GIoU trên ảnh không có positive box.
- Không sử dụng segmentation Dice/IoU pixel-level trên mask sinh từ bbox để tuyên bố đã phân đoạn ranh giới bệnh lý.
- Không áp loss với `NaN/Inf` boxes; kiểm tra `x1 < x2`, `y1 < y2`.
- Ghi riêng từng loss, không chỉ tổng loss.

---

## 6. Dữ liệu và quy trình kiểm toán dataset

### 6.1. Nguồn dữ liệu

Chỉ sử dụng nguồn RSNA Preprocessed Dataset đã dùng trong báo cáo, **không trộn thêm dataset khác**.

Báo cáo cũ mô tả cấu trúc gần như sau:

```text
DatasetRoot/
├── Training/
│   ├── Images/
│   └── Masks/
├── Test/
├── stage2_train_metadata.csv
└── stage2_test_metadata.csv
```

Tuy nhiên, tên thư mục, số file và cách gán nhãn phải kiểm tra lại trên dataset thực tế.

### 6.2. Kiểm toán bắt buộc trước train

Tạo `data_audit.csv` và log với các thống kê:

1. Số **file ảnh duy nhất**, số `patientId` duy nhất, số annotation rows, số box.
2. Số ảnh dương/âm, số box mỗi ảnh; tỷ lệ mỗi lớp.
3. Phân phối box area, aspect ratio, vị trí tâm, box nhỏ/vừa/lớn.
4. Kích thước ảnh, các ảnh hỏng, dữ liệu trùng (hash nếu cần).
5. Khớp `patientId` giữa `Training/Images` và file metadata; kiểm tra ảnh không có box.
6. Khả năng lấy **ground truth** cho test. Nếu test không có nhãn, không thể tính metric định vị trên đó.
7. Kiểm tra masks trong bản processed là **hình chữ nhật sinh từ bounding box** hay mask phân đoạn thực sự.

### 6.3. Chia Train/Validation/Test không leakage

Nếu có test có nhãn hợp lệ và độc lập: giữ nguyên test, chỉ chia train/validation từ phần huấn luyện.

Nếu không có test có nhãn phù hợp: tạo held-out test từ các ảnh có nhãn **trước mọi augmentation** (ví dụ 70% train / 15% validation / 15% test), **group theo patientId**.

- Không để cùng patient xuất hiện ở hơn một split.
- Nếu có nhiều ảnh cùng series/study, cân nhắc group theo mức series/study mạnh hơn nếu metadata hỗ trợ.
- Nếu cần cân bằng tỷ lệ dương/âm, dùng **stratified-group splitting** hoặc thử nhiều lần chia có seed cố định, sau đó kiểm tra lại giao giữa các nhóm bằng mã.
- Augmentation **chỉ áp dụng trong training**.
- Test chỉ dùng để báo kết quả cuối, không chỉnh threshold/hyperparameter.

**Tuyệt đối tránh:** Trộn các patches, view augment hoặc ảnh của cùng patient qua train và test.

### 6.4. Định dạng nhãn

Chuẩn hóa về `xyxy` pixel coordinates sau resize:

```python
{
    "image_id": "patient_or_image_id",
    "boxes": [[x1, y1, x2, y2], ...],
    "labels": [1, ...]
}
```

Không tạo box giả cho ảnh âm tính; dùng `boxes` rỗng.

---

## 7. Preprocessing và data augmentation

### 7.1. Training pipeline

```text
Read X-ray + original GT boxes
        │
        ▼
Validate geometry / remove invalid annotations
        │
        ▼
Resize (384 × 384) + transform boxes correctly
        │
        ▼
Synchronized geometric augmentation (image + boxes)
        │
        ├── Original grayscale
        └── CLAHE view (same geometry)
        │
        ▼
Normalize using training-set statistics
        │
        ▼
Build center heatmap / size / offset targets
        │
        ▼
Model input: [2, 384, 384]
```

### 7.2. Các augmentation nên thử

| Kỹ thuật | Cấu hình khởi đầu | Lưu ý |
|---|---|---|
| Horizontal Flip | p = 0.5 | Có thể làm đảo trái/phải giải phẫu; ablation nếu cần |
| Rotation | ±5° | Giới hạn nhỏ, update bbox |
| Shift | ±3% | Tránh cắt mất vùng bệnh |
| Scale | ±5% | Kiểm tra bbox bị cắt |
| Brightness/Contrast | Mức nhẹ | Không phá đặc trưng chẩn đoán |
| CLAHE | `clipLimit=2.0` | Dùng riêng một view, không tự nhận là luôn có lợi |

Không dùng CutMix/Mosaic ngay từ đầu vì có thể tạo ngữ cảnh giải phẫu không hợp lý cho X-quang ngực.

### 7.3. Validation/Test

Chỉ resize, tạo CLAHE và normalize **deterministic**, không augmentation ngẫu nhiên. Phải quy đổi tọa độ box dự đoán từ ảnh resize về kích thước gốc khi hiển thị hoặc khi evaluator yêu cầu.

---

## 8. Cấu hình huấn luyện từ đầu

### 8.1. Ràng buộc no-pretrained tuyệt đối

- Khởi tạo toàn bộ `backbone`, `FPN`, `detection heads` bằng random initialization.
- Không tải weights từ ImageNet, COCO, ChestX-ray, RSNA hoặc model foundation khác.
- Không dùng teacher checkpoint, self-supervised pretrained model hay frozen pretrained encoder.
- Có thể sử dụng **thuật toán/thư viện/cấu trúc mạng có sẵn** (PyTorch, OpenCV, CenterNet-style loss), miễn toàn bộ **trọng số được học từ scratch**.
- Không dùng pretrained normalization statistics nếu muốn chuẩn hóa hoàn toàn dựa trên dataset; tính mean/std từ training split.
- Lưu cờ `pretrained: false` và in log danh sách checkpoint đã/không được load.

### 8.2. Hyperparameter khởi đầu

| Thuộc tính | Cấu hình thử nghiệm | Ghi chú |
|---|---|---|
| Image size | 384×384 | Đối chứng 512×512 nếu cần |
| Batch size | 8 hoặc 16 | Điều chỉnh theo VRAM |
| Initialization | Kaiming / random | Không pretrained |
| Optimizer | AdamW | Huấn luyện từ đầu |
| Learning rate | 1e-3 | Cần kiểm tra ổn định loss |
| Weight decay | 1e-4 | Khởi điểm để tìm kiếm |
| Epoch budget | 30–50 | Ngân sách thử, không phải bảo đảm hội tụ |
| Early stopping | Patience 8–10 | Theo validation metric |
| LR scheduler | Cosine Annealing | Warmup ngắn nếu cần |
| AMP | BF16/FP16 | Tùy GPU |
| Gradient clip | 1.0 | Nếu loss/gradient thiếu ổn định |
| Detection stride | 4 | Head tại P2 |
| FPN channels | 96 | Blueprint |
| Input channels | 2 | Grayscale + CLAHE |
| Seeds | 42, 123, 3407 | Đánh giá lại nếu có ngân sách |

**Lưu ý:** 30–50 epoch ở mô hình nhỏ **không nhất thiết** tốn ít thời gian hơn 15 epoch của mô hình lớn. Chỉ số cần tối ưu là **thời gian GPU đến checkpoint tốt nhất** và chất lượng đạt được ở cùng ngân sách thời gian.

### 8.3. Chiến lược tiết kiệm thời gian

**Giai đoạn A — Sanity checks**

1. Chạy overfit thử **10–30 ảnh** để chắc chắn model học được heatmap, size và offset.
2. Chạy forward/backward với ảnh **không có box**, ảnh có nhiều box, box sát biên.
3. Kiểm tra khả năng decode box và hiển thị chồng lên ảnh.
4. So sánh thời gian một step của backbone `standard convolution` và `depthwise convolution` trên chính GPU đang dùng.

**Giai đoạn B — Pilot rẻ**

- Chạy E0 và E1 trên một training subset **lấy theo patient**, giữ nguyên validation cố định.
- Dùng số bước/epoch bằng nhau, tránh “chọn mô hình tốt” dựa trên số giờ không đồng nhất.
- Nếu E1 không cải thiện validation một cách đáng tin cậy, không bắt buộc đưa CLAHE vào E3.

**Giai đoạn C — Full train**

- Chạy các phương án hứa hẹn trên full training split.
- Điều chỉnh LR, image size và loss weights **trên validation**.
- Chỉ dùng test sau khi chốt cấu hình.

### 8.4. Kỹ thuật tối ưu tốc độ hệ thống

- `torch.cuda.amp` / `torch.autocast` nếu phần cứng hỗ trợ.
- `pin_memory=True`, `num_workers` phù hợp, `persistent_workers=True` khi ổn định.
- Cache preprocessing cố định sau khi kiểm tra dung lượng ổ đĩa.
- Dùng `channels_last` nếu benchmark có lợi.
- Hạn chế xuất ảnh/log quá thường xuyên mỗi step.
- Kiểm tra DataLoader bottleneck và GPU utilization.
- Không lạm dụng `torch.compile` nếu overhead compile vượt thời gian tiết kiệm của thử nghiệm ngắn.

---

## 9. Kế hoạch ablation và so sánh công bằng

### 9.1. Bốn thực nghiệm cốt lõi

| ID | Model | CLAHE early fusion | GIoU phụ trợ | Mục đích |
|---|---|:---:|:---:|---|
| **E0** | Lightweight CenterNet (1-channel) | ✗ | ✗ | Baseline từ scratch |
| **E1** | E0 + two-channel early fusion | ✓ | ✗ | Đo đóng góp CLAHE |
| **E2** | E0 + GIoU localization | ✗ | ✓ | Đo đóng góp loss |
| **E3** | E0 + CLAHE + GIoU | ✓ | ✓ | Phương pháp đầy đủ |

**Nếu đủ ngân sách:** thêm E4 `CLAHE-only` để phân biệt tác dụng của tăng cường tương phản so với ghép hai view; thêm E5 độ phân giải 512×512.

**Nguyên tắc:** Dùng cùng patient split, training budget, optimizer selection, augmentations, threshold-search procedure và evaluator. Báo cả sai số giữa các seed nếu đủ điều kiện.

### 9.2. Các đối chứng cần báo

- **Đối chứng nội bộ công bằng:** E0 (từ scratch) so với E1/E2/E3 (từ scratch).
- **Tham chiếu từ PDF:** Faster R-CNN 0.3167 mAP, Anchor-Free 0.6554 F1 chỉ để đối chiếu **có điều kiện**; không trình bày như so sánh kiểm soát nếu protocol và evaluator khác nhau.
- **Tùy chọn:** một baseline phát hiện nhẹ khác khởi tạo ngẫu nhiên, nếu thời gian cho phép.

### 9.3. Template bảng kết quả

| Method | Params (M) | Epoch tốt nhất | Train time (h) | Latency (ms/img) | ROC-AUC | F1 | RSNA-style score | COCO AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E1 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E2 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E3 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

`TBD` là kết quả chưa đo, **không được điền số ước đoán thành số thực nghiệm**.

---

## 10. Evaluation protocol chính xác

### 10.1. Metric chính: detection

Ưu tiên đánh giá trên **bounding box ground truth**:

- **RSNA-style score** tại IoU thresholds `0.40, 0.45, …, 0.75`, nếu muốn đối chiếu với các con số trong báo cáo cũ. Cần kiểm tra chính xác thuật toán matching và xử lý ảnh âm tính.
- **mAP@0.5**, **mAP@0.5:0.95** theo evaluator chuẩn (ví dụ COCO/torchmetrics), báo dưới nhãn riêng.
- **Recall** ở một số confidence thresholds; đặc biệt quan tâm bỏ sót tổn thương.

### 10.2. Metric bổ sung: image-level

Từ các boxes dự đoán, quy định một image score, ví dụ:

\[
S_{\mathrm{image}}=\max_{k} s_k,
\]

với score = 0 khi không có box. So sánh với image-level label có/không có lung opacity để tính **ROC-AUC**. Quy tắc quy đổi image score phải giống nhau cho tất cả các model.

Để báo **F1**:

1. Chọn confidence threshold **bằng validation**.
2. Cố định threshold trên test.
3. Nêu rõ F1 được tính **theo ảnh** hay **theo detection** và tiêu chí matching IoU.

Không trộn lẫn image-level F1 với detection-level F1.

### 10.3. Đo tốc độ và tài nguyên

Đo ít nhất:

1. **Parameter count** và **FLOPs/MACs** (nếu có tool phù hợp).
2. **Peak GPU memory** khi training.
3. **Training wall-clock time**: tổng giờ đến checkpoint tốt nhất, gồm forward/backward/optimizer, ghi rõ có/không gồm data preprocessing.
4. **Inference latency**: sử dụng warm-up, đồng bộ CUDA, batch size = 1 và thống nhất độ phân giải/GPU.
5. **Throughput** theo số ảnh/giây trong điều kiện định nghĩa rõ.

Mỗi phép đo nên lặp lại nhiều lần và báo trung bình/độ lệch thay vì một lần đo ngẫu nhiên.

### 10.4. Tiêu chí thành công

**Thành công mức 1 — Kỹ thuật:** Train từ scratch ổn định, demo đúng, có evaluator chính xác và không data leakage.

**Thành công mức 2 — Phương pháp:** E3 hoặc một biến thể cải tiến có metric tốt hơn E0, với cùng protocol và ngân sách; kèm bằng chứng ablation.

**Thành công mức 3 — Mục tiêu tham vọng:** Vượt điểm tham chiếu cũ **mAP 0.3167** và **F1 0.6554**, đồng thời rút ngắn thời gian huấn luyện đo được, **sau khi xác minh so sánh là hợp lệ**.

**Nếu không vượt được:** Không sửa số liệu. Phân tích nguyên nhân như thiếu pretrained, ảnh 384×384 mất chi tiết, backbone quá nhỏ, tổn thương có kích thước lớn/không rõ biên, giới hạn ngân sách hoặc sai khác evaluator. Báo cáo khoa học vẫn có giá trị nếu so sánh và lý giải rõ ràng.

---

## 11. Failure Case Analysis

Phân tích tối thiểu các nhóm:

| Nhóm trường hợp | Biểu hiện | Giả thuyết nguyên nhân | Phân tích cần làm |
|---|---|---|---|
| False Negative | Bỏ sót vùng mờ nhỏ | 384×384 mất chi tiết, heatmap yếu | Recall theo box size |
| False Negative | Vùng mờ độ tương phản thấp | Trích xuất đặc trưng chưa đủ | So sánh E0/E1 |
| False Positive | Dự đoán xương sườn/tim thành tổn thương | Tín hiệu tương phản tương tự | Xem top confidence FP |
| Localization Error | Box lệch tâm/kích thước | Quantization, offset/size regression | IoU theo scale, so sánh E0/E2 |
| Duplicate Boxes | Một tổn thương có nhiều box | Heatmap nhiều peak, postprocess | Thử Top-K/NMS |
| Domain Shift | Ảnh từ nguồn khác kém hơn | Khác thiết bị và preprocessing | Test ngoài dataset nếu được phép |

Nên tạo hình minh họa `Original / Ground truth / Prediction`, chọn ví dụ **tốt, sai nhẹ, sai nghiêm trọng**, kèm confidence và IoU. Không chỉ đăng hình dự đoán đẹp.

---

## 12. Cấu trúc project gợi ý

```text
cl-centernet-lite/
├── README.md
├── requirements.txt
├── configs/
│   ├── e0_centernet.yaml
│   ├── e1_early_fusion.yaml
│   ├── e2_giou.yaml
│   └── e3_full.yaml
├── data/
│   └── README.md                 # link dữ liệu, không commit dataset lớn
├── src/
│   ├── dataset.py               # patient-level split, load boxes
│   ├── preprocessing.py         # resize, CLAHE, normalization
│   ├── transforms.py            # augmentation đồng bộ box
│   ├── targets.py               # center heatmap, size, offset
│   ├── models/
│   │   ├── backbone.py
│   │   ├── fpn.py
│   │   ├── detection_head.py
│   │   └── cl_centernet_lite.py
│   ├── losses.py
│   ├── decode.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── scripts/
│   ├── audit_dataset.py
│   ├── make_splits.py
│   ├── overfit_small_batch.py
│   ├── benchmark_speed.py
│   └── run_ablations.sh
├── demo/
│   └── app.py                   # Streamlit/Gradio
├── results/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
└── checkpoints/                 # không commit weights lớn
```

### 12.1. Ví dụ cấu hình `configs/e3_full.yaml`

```yaml
project: cl-centernet-lite
experiment: e3_full
seed: 42

model:
  name: cl_centernet_lite
  pretrained: false
  load_external_weights: false
  input_channels: 2
  backbone_channels: [24, 32, 64, 128, 192]
  fpn_channels: 96
  detection_stride: 4
  num_classes: 1

image:
  size: 384
  use_clahe: true
  clahe_clip_limit: 2.0
  clahe_tile_grid: [8, 8]
  normalization: train_split_statistics

training:
  batch_size: 8
  max_epochs: 50
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.0001
  scheduler: cosine
  mixed_precision: true
  early_stopping_patience: 10

loss:
  lambda_size: 0.1
  lambda_offset: 1.0
  use_giou: true
  lambda_giou: 0.2

evaluation:
  select_checkpoint_by: validation_detection_score
  rsna_iou_thresholds: [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
  report_coco_ap: true
```

**Ghi chú:** File YAML là **cấu hình gợi ý**, chưa phải triển khai đã được chạy thử. Tên biến cần đồng bộ với code thực tế.

### 12.2. Pseudocode huấn luyện

```python
# PSEUDOCODE: mô tả luồng, không phải mã chạy hoàn chỉnh.
set_seed(config.seed)
train_set, val_set, test_set = split_by_patient(metadata)

model = CL_CenterNet_Lite(config)   # random weights only
model.apply(init_weights_kaiming)
optimizer = AdamW(model.parameters(), lr=config.lr)

for epoch in range(config.max_epochs):
    model.train()
    for batch in train_loader:
        images, targets = batch
        # images: B x C x H x W, C=1 (E0/E2) or 2 (E1/E3)
        pred_heatmap, pred_size, pred_offset = model(images)
        loss = compute_heatmap_size_offset_loss(preds, targets)
        if config.loss.use_giou:
            loss += giou_loss_at_gt_centers(preds, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    val_metrics = evaluate(model, val_loader)
    save_if_best(model, val_metrics)
    if early_stopping(val_metrics):
        break

# Chỉ sau khi chốt model/hyperparameters bằng validation:
test_metrics = evaluate(load_best_checkpoint(), test_loader)
```

Trong code thật, bổ sung `autocast`, `GradScaler` nếu dùng FP16, scheduler, gradient clipping, logging, resume checkpoint, đo thời gian, valid/invalid boxes và định nghĩa evaluator rõ ràng.

---

## 13. Kế hoạch triển khai ưu tiên thời gian

### Mốc 1 — Kiểm toán dữ liệu và evaluator

**Deliverables:** `audit_dataset.py`, `data_audit.csv`, bảng split, ảnh minh họa, unit test cho matching metric.

**Điều kiện qua mốc:** Có thể xác minh image count, patient split, boxes đúng và metric đánh giá phù hợp.

### Mốc 2 — E0 chạy được từ scratch

**Deliverables:** Backbone + FPN + CenterNet heads + loss + decode + training loop; kết quả overfit 10–30 ảnh; validation curves.

**Điều kiện qua mốc:** Loss giảm, predicted centers/boxes gần GT trên tập sanity check; chạy inference ảnh âm tính và đa tổn thương an toàn.

### Mốc 3 — Benchmark E0/E1

**Deliverables:** Bảng tốc độ per-step, GPU memory, detection metrics cho no-CLAHE vs CLAHE.

**Điều kiện qua mốc:** Xác định CLAHE mang lại lợi ích thật hay làm tăng false positives.

### Mốc 4 — Thử GIoU và full method

**Deliverables:** E2/E3, ablation table, threshold chọn từ validation, 3 seeds nếu đủ ngân sách.

**Điều kiện qua mốc:** Có kết luận khách quan về từng thành phần, dù kết quả tích cực hay tiêu cực.

### Mốc 5 — Đánh giá cuối và demo

**Deliverables:** Test results, failure cases, biểu đồ, demo tải ảnh X-quang và vẽ boxes; README và báo cáo.

**Điều kiện qua mốc:** Người khác có thể chạy lại bằng hướng dẫn và biết chính xác checkpoint/dataset/split/evaluator được sử dụng.

**Không đưa ra dự đoán số giờ chạy** nếu chưa biết GPU, lưu trữ dữ liệu, tốc độ I/O và cài đặt framework. Sau sanity benchmark có thể ước tính bằng `thời gian/step × số step` (cộng overhead validation và preprocessing).

---

## 14. Demo/Application

Đề xuất dùng **Gradio** hoặc **Streamlit**:

```text
Upload Chest X-ray
       │
       ▼
Preprocess: Resize + optional CLAHE
       │
       ▼
CL-CenterNet-Lite inference
       │
       ▼
Score threshold / Top-K / optional NMS
       │
       ▼
Output image with boxes
       └── Box coordinates, scores, inference time
```

Giao diện nên có:

- Ảnh gốc và ảnh sau dự đoán.
- Danh sách box kèm confidence.
- Confidence threshold do người dùng điều chỉnh để trực quan hóa; **không dùng việc chỉnh demo threshold để chọn metric test**.
- Thời gian inference, model version, ghi chú “research use only”.
- Một số case mẫu từ **val/test được phép trình diễn**, không làm rò rỉ nhãn test vào training.

---

## 15. Dàn ý báo cáo đáp ứng CS406

1. **Introduction:** bài toán, khó khăn vùng mờ, động lực lightweight no-pretrained.
2. **Related Work:** Faster R-CNN, anchor-free, CenterNet, CLAHE, GIoU và giới hạn của chúng.
3. **Dataset:** audit, thống kê, train/val/test, chống leakage.
4. **Proposed Method:** hai-channel early fusion, CNN backbone, FPN, CenterNet head, loss.
5. **Experimental Setup:** GPU/software, random init, epochs/batch/LR, evaluator.
6. **Results & Discussion:** ablation, biểu đồ, tốc độ, memory, accuracy–efficiency tradeoff.
7. **Failure Case Analysis:** FP, FN, localization errors, ca ảnh khó.
8. **Demo/Application:** giao diện, ảnh kết quả, hướng dẫn chạy.
9. **Conclusion & Future Work:** điều đạt được/chưa đạt được, giới hạn và hướng nâng cấp.
10. **References:** cite đầy đủ tài liệu và repo/thư viện dùng.

### 15.1. Phát biểu đóng góp trung thực

Có thể trình bày **đóng góp triển khai/thiết kế** (nếu đã kiểm chứng):

1. Xây dựng detector nhẹ từ random initialization chuyên cho RSNA lung-opacity localization.
2. Đánh giá ảnh hưởng của early fusion giữa ảnh gốc và CLAHE mà không cần dual-stream backbone.
3. Kiểm định tác động của GIoU loss đối với center-based bounding box regression.
4. So sánh định lượng quality–training-cost tradeoff và phân tích các dạng thất bại.

**Không khẳng định** CLAHE, CenterNet, lightweight FPN hay GIoU là những thuật toán mới do nhóm phát minh. Cũng chưa đủ căn cứ gọi tổ hợp này là novelty ở cấp công bố khoa học nếu không tổng quan tài liệu sâu và chứng minh đóng góp mới thực sự.

---

## 16. Rủi ro và phương án dự phòng

| Rủi ro | Tác động | Phương án |
|---|---|---|
| Không pretrained → hội tụ chậm | Chất lượng thấp, nhiều epoch | Warmup, điều chỉnh LR, tăng nhẹ channels, kiểm tra train curves |
| 384×384 mất đặc trưng tổn thương nhỏ | Recall thấp | Thử 512×512 cho model tốt nhất |
| CLAHE làm nổi bật nhiễu | False positive tăng | E1/E3 ablation, điều chỉnh clipLimit hoặc bỏ CLAHE |
| GIoU không cải thiện | Tốn triển khai | Giữ E0/E1, báo kết quả âm một cách trung thực |
| Split có patient leakage | Metric bị thổi phồng | Group split + assertions + audit |
| Test không có nhãn | Không tính detection metric | Held-out test từ phần có nhãn, quy định split trước train |
| Metric cũ tính sai/khác định nghĩa | Không so trực tiếp được 0.3167 | Phân biệt `legacy score`, `RSNA-style`, `COCO AP` |
| GPU yếu hoặc thiếu VRAM | OOM / huấn luyện kéo dài | Batch nhỏ, AMP, channels thấp hơn, cache CPU phù hợp |
| Depthwise conv không nhanh hơn | Mất mục tiêu tốc độ | Benchmark rồi dùng standard conv nếu nhanh hơn |
| Không vượt số cũ | Không đạt mục tiêu tham vọng | Báo kết quả có kiểm soát, giá trị efficiency, failure analysis |

---

## 17. Checklist nghiệm thu

### Dữ liệu

- [ ] Có bảng số ảnh **duy nhất** và `patientId`, không nhầm annotation rows thành số ảnh.
- [ ] Xác định rõ ground truth test có tồn tại hay không.
- [ ] Split theo patient, không overlap giữa train/val/test.
- [ ] Augmentation đồng bộ image/box, chỉ thực hiện train.
- [ ] Chứng minh masks, nếu có, có phải box-derived hay không.

### Mô hình

- [ ] Không tải bất kỳ pretrained weights nào.
- [ ] E0 train/infer được từ random initialization.
- [ ] Xử lý đúng ảnh không tổn thương và nhiều box.
- [ ] Early fusion có đúng **1 backbone** và 2 kênh input.
- [ ] Heatmap/size/offset decode thành boxes hợp lệ.

### Thực nghiệm

- [ ] E0, E1, E2, E3 dùng split và evaluator thống nhất.
- [ ] Confidence threshold chọn trên validation.
- [ ] Không đánh tráo RSNA-style score với COCO mAP.
- [ ] Báo mAP/Recall/F1/AUC đúng đơn vị và định nghĩa.
- [ ] Báo train time, GPU memory và inference latency.
- [ ] Có ablation và failure case analysis.
- [ ] Không khẳng định đạt mục tiêu khi chưa đo.

### Nộp đồ án

- [ ] README chỉ dẫn cài đặt, data, train, evaluate, demo.
- [ ] Có file yêu cầu môi trường, seed, version và cấu hình.
- [ ] Có link dataset/checkpoint (nếu cần) và license hợp lệ.
- [ ] Demo sử dụng model thật, không mock-up.
- [ ] Báo cáo có ảnh dự đoán, bảng kết quả và thảo luận hạn chế.

---

## 18. Tài liệu nền và nguồn tham khảo

**Tài liệu do người dùng cung cấp**

1. `CS406_Report.pdf`, đặc biệt Chương 3–5, bảng 5.8 và cấu hình huấn luyện.
2. `CS406_Yeu_cau_do_an_Xu_ly_anh_va_Ung_dung(4).docx`, các yêu cầu về dataset, phương pháp, thực nghiệm, so sánh, failure analysis, demo và báo cáo.

**Công trình nền để đọc/cite khi viết Related Work**

3. Zhou, X., Wang, D., Krähenbühl, P. (2019). *Objects as Points* (CenterNet). arXiv:1904.07850. https://arxiv.org/abs/1904.07850
4. Rezatofighi, H. et al. (2019). *Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression*. arXiv:1902.09630. https://arxiv.org/abs/1902.09630
5. Lin, T.-Y. et al. (2017). *Focal Loss for Dense Object Detection*. arXiv:1708.02002. https://arxiv.org/abs/1708.02002
6. Lin, T.-Y. et al. (2017). *Feature Pyramid Networks for Object Detection*. arXiv:1612.03144. https://arxiv.org/abs/1612.03144
7. RSNA Pneumonia Detection Challenge (2018), trang cuộc thi/dataset gốc. https://www.kaggle.com/c/rsna-pneumonia-detection-challenge

**Phân biệt rõ:** các công trình 3–7 là nguồn nền cho các thành phần đã biết; CL-CenterNet-Lite là **tên và tổ hợp phương pháp được đề xuất trong tài liệu này**, chưa phải mô hình đã công bố hoặc benchmark đã kiểm định.

---

## 19. Khuyến nghị cuối cùng

**Lựa chọn mặc định:** Bắt đầu với **E0 — Lightweight CenterNet từ scratch**, vì đây là nền tảng đơn giản nhất để kiểm tra tính đúng đắn, chi phí huấn luyện và khả năng định vị. Sau đó chỉ thêm **CLAHE early fusion** và **GIoU** khi ablation cho thấy lợi ích đủ rõ.

Nếu phải ưu tiên một thứ trước mọi cải tiến khác: **làm đúng patient-level split và evaluator**. Một mô hình nhẹ có đo lường đáng tin cậy, phân tích lỗi tốt và demo hoàn chỉnh có giá trị học thuật cao hơn một kiến trúc phức tạp với kết quả không tái lập được.

**Quyết định được chốt sau benchmark**, không phải trước benchmark: chọn mô hình có detection score/recall tốt nhất trong giới hạn thời gian và tài nguyên thực tế, đồng thời báo cáo minh bạch trade-off với mô hình cũ.
