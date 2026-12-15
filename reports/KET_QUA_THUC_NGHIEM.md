# Kết quả thực nghiệm - Hệ thống định giá bất động sản

## 1. Phương pháp đánh giá

- Dữ liệu được chia theo thời gian: T8 -> T9, T8-T9 -> T10, và T8-T10 -> T11.
- Các nhóm tài sản nghi trùng được giữ trong cùng một phía của mỗi fold.
- Các đặc trưng phụ thuộc giá được tạo từ dữ liệu train của từng fold; `candidate_group_id` không được dùng làm feature.
- Mô hình được chọn theo MAE trên hai fold phát triển và đánh giá trên holdout T11.
- Kết quả được báo cáo theo ba phạm vi:
  - Tất cả tin hợp lệ trong holdout: N = 2.220.
  - Phạm vi diện tích `area <= 225 m²`: N = 1.979, độ phủ 89.1%.
  - Tham chiếu IQR `price <= 39 tỷ` và `area <= 225 m²`: N = 1.839, độ phủ 82.8%.

Phạm vi IQR chỉ dùng để đối chiếu với các thử nghiệm trước; không được gọi là sai số toàn thị trường.

## 2. Kết quả holdout Tháng 11

| Mô hình | Dev CV MAE (F1-F2) | Test MAE (tỷ) | Test RMSE (tỷ) | Test R² | Test Log-R² | Median AE (tỷ) | MdAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline median | 15.00 | 16.63 | 51.45 | -0.065 | -0.029 | 5.37 | 67.59% |
| Ridge | 519.46 | 14.30 | 104.03 | -3.355 | 0.669 | 2.91 | 36.80% |
| Random Forest | 8.29 | 8.44 | 36.39 | 0.467 | 0.819 | 1.82 | 23.49% |
| **SmartRealEstateEnsemble** | **6.74** | **6.16** | **24.75** | **0.7535** | **0.8876** | **1.33** | **17.15%** |

Mô hình ensemble kết hợp CatBoost, LightGBM, XGBoost và ExtraTrees với trọng số được tối ưu trên các fold phát triển. So với Random Forest, mô hình giảm MAE khoảng 27%, giảm RMSE khoảng 32% và tăng R² từ 0.467 lên 0.7535 trên tập holdout đầy đủ.

## 3. Kết quả theo phạm vi

| Mô hình | Area <= 225 m²: MAE | Area <= 225 m²: MedAE | Area <= 225 m²: MdAPE | IQR reference: MAE | IQR reference: R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline median | 9.98 tỷ | 5.04 tỷ | 65.30% | 6.38 tỷ | -0.049 |
| Ridge | 6.29 tỷ | 2.57 tỷ | 34.85% | 4.10 tỷ | 0.334 |
| Random Forest | 4.48 tỷ | 1.52 tỷ | 21.53% | 2.95 tỷ | 0.645 |
| **SmartRealEstateEnsemble** | **3.32 tỷ** | **1.17 tỷ** | **15.94%** | **2.19 tỷ** | **0.7971** |

## 4. Kết quả qua ba fold

| Fold | Train -> Validation | MAE | Median AE | MdAPE | Log-R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fold 1 (T8 -> T9) | 1.454 -> 2.400 | 6.85 tỷ | 1.63 tỷ | 20.1% | 0.8583 |
| Fold 2 (T8-T9 -> T10) | 3.915 -> 3.244 | 6.64 tỷ | 1.48 tỷ | 18.9% | 0.8575 |
| Fold 3 (T8-T10 -> T11) | 7.306 -> 2.220 | **6.16 tỷ** | **1.33 tỷ** | **17.1%** | **0.8876** |

## 5. Artifact và kiểm thử

- Production artifact: `modelling/model.joblib`.
- Báo cáo: `reports/metrics.csv`, `reports/monthly_fold_scope_summary.csv`, `reports/segment_errors.csv`, `reports/largest_errors.csv`.
- Biểu đồ: `reports/test_diagnostics.png`, `reports/monthly_fold_diagnostics.png`.
- Kiểm thử: preprocessing, chia fold, model-to-report prediction parity và Streamlit UI.
