# Kết quả thực nghiệm — Hệ thống Định giá Bất động sản (Zero-Leakage & Group-Isolated)

## 1. Quy trình Đánh giá & Kiểm soát Rò rỉ Dữ liệu (P0 + P1 Verified)

Toàn bộ thí nghiệm được chuẩn hóa theo kỷ luật phương pháp luận nghiêm ngặt nhất để bảo đảm khả năng tái lập và bảo vệ trước hội đồng:

1. **Cách ly nhóm tuyệt đối giữa các tháng (Zero Group Overlap)**:
   - Ở cả 3 khung thời gian tăng trưởng (`Fold 1: T8 -> T9`, `Fold 2: T8–T9 -> T10`, `Fold 3: T8–T10 -> T11`), toàn bộ tin trong tập validation thuộc các `candidate_group_id` đã từng xuất hiện trong lịch sử train đều bị loại bỏ (loại lần lượt `61 / 147 / 168` dòng validation thuộc `49 / 113 / 148` nhóm trùng; kiểm định `train_groups ∩ val_groups = ∅` và `max(train_date) < min(val_date)`).
   - *Giới hạn đã công bố*: `candidate_group_id` là nhóm ứng viên nghi trùng theo địa chỉ/diện tích/số phòng, không phải mã định danh pháp lý tuyệt đối của từng căn hộ.
2. **Loại bỏ 100% Self-Leakage ở Spatial KNN & Group Leakage ở OOF**:
   - Toàn bộ đặc trưng phụ thuộc nhãn (**Spatial KNN** cả toàn cục và cùng loại nhà, **Target Encoding**, và **Coordinate Centroids**) được tính hoàn toàn **Out-of-Fold bằng `GroupKFold(groups=candidate_group_id)`** trong `fit_transform()`.
   - Kiểm chứng thực nghiệm bằng unit test: thay đổi nhãn của bất kỳ dòng train nào (kể cả các dòng `muaban` trùng tọa độ tâm quận và nhóm nhiều dòng) gây sai khác ở đặc trưng KNN và Target Encoding của chính dòng đó và cả nhóm của nó bằng đúng **`0.0000000000`**.
   - `candidate_group_id` chỉ dùng để chia fold nội bộ, tuyệt đối không đưa vào làm biến dự đoán.
3. **Báo cáo 3 tầng phạm vi minh bạch (Không giấu lỗi bằng lọc giá thật của test)**:
   - **Bảng chính (`full_unfiltered`)**: Toàn bộ tập Holdout Tháng 11 hợp lệ sau cách ly nhóm (**N = 2.220**, độ phủ **100%**, bao gồm cả biệt thự/mặt phố siêu sang lên tới 1.250 tỷ và 10.000 m²).
   - **Bảng phụ 1 (`area_scoped`, triển khai được trong thực tế)**: Lọc theo **tiêu chí đầu vào biết trước** `area <= 225 m²` (không lọc theo giá thật; **N = 1.979**, độ phủ **89.1%**).
   - **Bảng phụ 2 (`iqr_reference`, đối chiếu lịch sử)**: Ngưỡng IQR sau lọc (`price <= 39 tỷ & area <= 225 m²`; **N = 1.839**, độ phủ **82.8%**), chỉ dùng làm tham chiếu phân khúc phổ thông, không dùng để gọi là sai số toàn thị trường.
4. **Một Artifact duy nhất đồng bộ 100% Model – App – Báo cáo**:
   - Chọn mô hình bằng MAE trên 2 fold phát triển (`Fold 1 & Fold 2`, toàn bộ tập không lọc).
   - Mô hình thắng cuộc (`SmartRealEstateEnsemble`) huấn luyện trên `T8–T10` (`N = 7.306`, **chưa từng thấy Tháng 11**) được lưu nén tại `modelling/model.joblib` (**19.27 MB**), phục vụ trực tiếp cho `streamlit_app.py` và kiểm định khớp bit-for-bit với `reports/test_predictions.csv`.

---

## 2. Kết quả So sánh Mô hình trên Holdout Độc lập Tháng 11 (`N = 2.220` tin mới)

### Bảng chính — Toàn thị trường không lọc giá (`full_unfiltered`, 100% coverage)

| Mô hình | Dev CV MAE (F1–F2) | Test MAE (tỷ) | Test RMSE (tỷ) | Test $R^2$ (Giá gốc) | Test Log-$R^2$ | Median AE (tỷ) | MdAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline median | 15.00 | 16.63 | 51.45 | -0.065 | -0.029 | 5.37 | 67.59% |
| Ridge (10 core features) | 519.46 | 14.30 | 104.03 | -3.355 | 0.669 | 2.91 | 36.80% |
| Random Forest (10 core features) | 8.29 | 8.44 | 36.39 | 0.467 | 0.819 | 1.82 | 23.49% |
| **SmartRealEstateEnsemble (Zero-Leakage)** | **6.74** | **6.16** | **24.75** | **0.7535** | **0.8876** | **1.33** | **17.15%** |

### Bảng phụ 1 (Triển khai thực tế: `area <= 225 m²`, độ phủ 89.1%) & Bảng phụ 2 (Đối chiếu IQR `<=39 tỷ, <=225 m²`, độ phủ 82.8%)

| Mô hình | Area $\le 225\text{ m}^2$: MAE | Area $\le 225\text{ m}^2$: MedAE | Area $\le 225\text{ m}^2$: MdAPE | IQR Ref: MAE | IQR Ref: $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline median | 9.98 tỷ | 5.04 tỷ | 65.30% | 6.38 tỷ | -0.049 |
| Ridge (10 core features) | 6.29 tỷ | 2.57 tỷ | 34.85% | 4.10 tỷ | 0.334 |
| Random Forest (10 core features) | 4.48 tỷ | 1.52 tỷ | 21.53% | 2.95 tỷ | 0.645 |
| **SmartRealEstateEnsemble (Zero-Leakage)** | **3.32 tỷ** | **1.17 tỷ** | **15.94%** | **2.19 tỷ** | **0.7971** |

---

## 3. Diễn biến qua 3 Khung Thời gian Tăng trưởng (`SmartRealEstateEnsemble`)

| Fold | Train $\rightarrow$ Val (Unseen Groups) | Full MAE | Full MedAE | Full MdAPE | Full Log-$R^2$ | Area-Scoped MedAE | IQR Ref MAE / $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** (`T8 -> T9`) | 1.454 $\rightarrow$ 2.400 | 6.85 tỷ | 1.63 tỷ | 20.1% | 0.8583 | 1.43 tỷ | 2.46 tỷ / 0.7781 |
| **Fold 2** (`T8–T9 -> T10`) | 3.915 $\rightarrow$ 3.244 | 6.64 tỷ | 1.48 tỷ | 18.9% | 0.8575 | 1.27 tỷ | 2.26 tỷ / 0.7832 |
| **Fold 3** (`T8–T10 -> T11`) | 7.306 $\rightarrow$ 2.220 | **6.16 tỷ** | **1.33 tỷ** | **17.1%** | **0.8876** | **1.17 tỷ** | **2.19 tỷ / 0.7971** |

*(Lưu ý lịch sử: Phiên bản thử nghiệm trước `0cc5b8f` đạt IQR MAE `1.99 tỷ` / $R^2$ `0.836` do chưa cách ly 158 dòng trùng nhóm ở Tháng 11, train trên tập cắt IQR và còn self-leakage ở KNN trên tọa độ trùng. Kết quả trong báo cáo này đã khắc phục triệt để toàn bộ các vấn đề trên và là cơ sở khoa học chính thức của đồ án.)*

---

## 4. Artifact & Kiểm thử Tự động

- **Production Artifact duy nhất**: `modelling/model.joblib` (19.27 MB, nén `compress=3`, đồng bộ trực tiếp với `streamlit_app.py`).
- **Báo cáo chi tiết**: `reports/metrics.csv`, `reports/monthly_fold_scope_summary.csv`, `reports/segment_errors.csv`, `reports/largest_errors.csv`, `reports/test_diagnostics.png`, `reports/monthly_fold_diagnostics.png`.
- **Unit tests**: Kiểm định đầy đủ preprocessing (14 tests), zero self/group leakage, artifact-to-app prediction parity và Streamlit UI.
