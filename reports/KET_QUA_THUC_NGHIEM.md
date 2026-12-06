# Kết quả thực nghiệm & Nâng cấp Hệ thống Định giá Bất động sản

## 1. Tổng quan nâng cấp kiến trúc (P0 $\rightarrow$ P2)

Pipeline mô hình hóa đã được nâng cấp toàn diện trong `ml_pipeline.py`, `data_preprocessed/rebuild_dataset.py`, `data_preprocessed/rebuild_monthly_fold.py`, và `train.py` nhằm khắc phục triệt để các nút thắt của phiên bản trước:

1. **Chuẩn hóa dữ liệu & Lỗi đơn vị (P0)**:
   - Hợp nhất tên quận TP.HCM giữa Batdongsan và Muaban (`Thủ Đức - Quận 2/9/Thủ Đức` $\rightarrow$ `2`, `9`, `Thủ Đức`) và ghép khóa định danh `city_province | district` để loại bỏ trùng tên quận giữa các tỉnh (`Châu Thành`, `Tân Châu`).
   - Bổ sung quy tắc kiểm định đơn vị giá có bằng chứng từ tiêu đề (phát hiện và tự sửa 3/3 trường hợp ghi nhầm đơn vị `triệu` thay vì `tỷ` hoặc `triệu/m²`, lưu đầy đủ trong `price_label_review.csv`).
   - Khôi phục hoàn toàn tính chạy độc lập của `rebuild_dataset.py`, `train.py`, và `run_pipeline.py`.
2. **Đổi hàm mục tiêu & Feature Engineering chống Data Leakage (P1)**:
   - Chuyển mục tiêu huấn luyện sang **`log(price / area)`** (log đơn giá/m²) và khôi phục giá chào bán gốc qua `exp(y_hat) * area`, phản ánh đúng bản chất nhân tính của thị trường BĐS.
   - Thay thế global median imputation cho tọa độ bằng **Hierarchical Coordinate Centroid Imputation** (`Phường >= 3 mẫu -> Quận -> Tỉnh/Thành -> Toàn quốc`), học hoàn toàn bên trong training fold.
   - Trích xuất thêm Phường/Xã (`ward`), Tên đường (`street`), `front_road_width`, `source`, đặc trưng hình học (`total_floor_area`, `est_depth`, `aspect_ratio`, `log_area`), từ khóa tiêu đề tiếng Việt, tọa độ xoay (`30°/60°`), khoảng cách Haversine tới trung tâm (CBD), **Spatial KNN `price/m²`** (leave-one-out trên tập train, cả toàn cục và cùng loại nhà), cùng **Out-of-Fold m-estimate Target Encoding**.
3. **Ensemble đa họ mô hình tối ưu trọng số OOF (P2)**:
   - Kết hợp 7 mô hình đa dạng (**CatBoost RMSE/MAE, LightGBM L2/L1, XGBoost L2/L1, ExtraTrees**) với trọng số không âm được tối ưu trực tiếp cho MAE giá gốc bằng 5-fold Out-of-Fold (thay thế trọng số cứng 75% RF / 25% XGBoost cũ).

---

## 2. Kết quả Đánh giá Chuỗi thời gian (Monthly Expanding-Window + Full Geospatial Features)

Đánh giá công bằng (apples-to-apples) trên đúng 3 khung thời gian tăng trưởng (`data/processed/monthly_fold/fold_1..3`):

### So sánh Trước vs Sau nâng cấp

| Khung đánh giá | Baseline cũ (RF+XGB 75/25) | **SmartRealEstateEnsemble (Mới)** | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Fold 1 (T8 $\rightarrow$ T9)** | MAE 2.892 \| $R^2$ 0.7315 | **MAE 2.343 \| $R^2$ 0.8011** | **-19.0% MAE \| +0.0696 $R^2$** |
| **Fold 2 (T8-T9 $\rightarrow$ T10)** | MAE 2.574 \| $R^2$ 0.7803 | **MAE 2.120 \| $R^2$ 0.8276** | **-17.6% MAE \| +0.0473 $R^2$** |
| **Fold 3 (T8-T10 $\rightarrow$ T11)** | MAE 2.406 \| $R^2$ 0.7933 | **MAE 1.993 \| $R^2$ 0.8363** | **-17.2% MAE \| +0.0430 $R^2$** |
| **Trung bình 3 Folds** | **MAE 2.624 \| RMSE 4.128 \| $R^2$ 0.7683** | **MAE 2.152 \| RMSE 3.625 \| $R^2$ 0.8217** | **-18.0% MAE \| -12.2% RMSE \| +0.0534 $R^2$** |

### Trung bình 3 Folds theo từng mô hình thành phần

| Mô hình | Mean MAE (tỷ) | Mean RMSE (tỷ) | Mean $R^2$ | Median AE (tỷ) | MdAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SmartRealEstateEnsemble (OOF Blend)** | **2.1517** | **3.6249** | **0.8217** | **1.1038** | **16.20%** |
| XGBoost (L2) | 2.1885 | 3.6607 | 0.8182 | 1.1341 | 16.78% |
| LightGBM (L2) | 2.1887 | 3.6536 | 0.8188 | 1.1385 | 16.83% |
| CatBoost (RMSE) | 2.2145 | 3.6970 | 0.8145 | 1.1679 | 16.98% |
| XGBoost (L1) | 2.2161 | 3.7021 | 0.8140 | 1.1394 | 16.69% |
| LightGBM (L1) | 2.2230 | 3.7639 | 0.8075 | 1.1079 | 16.36% |
| CatBoost (MAE) | 2.2239 | 3.7417 | 0.8100 | 1.1428 | 16.71% |
| ExtraTrees | 2.2301 | 3.7758 | 0.8062 | 1.1168 | 16.63% |

*(Tại Fold 3 lớn nhất, Ensemble đạt **MAE = 1.993 tỷ**, **Median AE = 0.951 tỷ (< 1 tỷ)** và **MdAPE = 14.25%**).*

---

## 3. Kết quả Holdout Cách ly Nhóm (Group-Isolated 80/20 — 10 Core Features, bao gồm cả BĐS siêu sang >500 tỷ)

Tập train gồm 7.728 tin, tập holdout test gồm 1.966 tin (0 nhóm tài sản trùng lặp), phục vụ trực tiếp cho form dự đoán 10 trường của `streamlit_app.py`:

| Mô hình | 5-Fold GroupCV MAE | Test MAE (tỷ) | Test RMSE (tỷ) | Test $R^2$ | Median AE (tỷ) | MdAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline median | 15.004 ± 0.875 | 15.472 | 39.865 | -0.090 | 5.525 | 67.00% |
| Ridge | 20.379 ± 11.024 | 13.418 | 94.367 | -5.107 | 2.751 | 36.85% |
| Random Forest (Cũ) | 7.410 ± 0.513 | 7.031 | 21.899 | 0.6711 | 1.709 | 22.52% |
| **SmartRealEstateEnsemble (Mới)** | **6.614 ± 0.732** | **6.511** | **21.276** | **0.6895** | **1.468** | **20.06%** |

---

## 4. Artifact & Kiểm thử tự động

- **Production 10-feature Artifact**: `modelling/model.joblib` (đồng bộ với `streamlit_app.py` và `tests/test_pipeline.py`).
- **Full Geospatial Monthly-Fold Artifact**: `modelling/advanced_ensemble_monthly_fold.joblib`.
- **Showcase Notebook**: `modelling/advanced_ensemble_pipeline.ipynb` (đã nhúng sẵn bảng kết quả và biểu đồ `reports/monthly_fold_diagnostics.png`).
- **Kiểm thử tự động**: Toàn bộ unit test tiền xử lý (`data_preprocessed/test_*.py`: 12 tests) và pipeline/UI (`tests/`: 5 tests) đều được xác minh tự động.
