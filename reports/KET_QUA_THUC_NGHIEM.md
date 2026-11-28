# Kết quả mô hình ước lượng giá chào bán

App dùng một mô hình tổ hợp. Random Forest (160 cây) và XGBoost (800 cây, độ sâu 5, learning rate 0,03) cùng học log1p(giá) từ 10 thuộc tính. Sau khi đổi từng dự đoán về tỷ đồng, app lấy 75% dự đoán Random Forest cộng 25% dự đoán XGBoost.

## So sánh trước và sau

Cùng 7.728 tin train, 5 fold tách theo nhóm tài sản và 1.966 tin test. Các hàng đối chứng lưu kết quả của các lần chạy trước.

| Mô hình | MAE validation (tỷ) | MAE test (tỷ) | RMSE test (tỷ) | Test trong ±20% |
|---|---:|---:|---:|---:|
| Random Forest ban đầu | 7,434 | 7,063 | 21,923 | 45,5% |
| Random Forest tinh chỉnh | 7,121 | 6,859 | 21,134 | 47,0% |
| XGBoost | 6,971 | 7,321 | 24,259 | 44,4% |
| **Tổ hợp 75/25** | **6,944** | **6,810** | **21,294** | **47,4%** |

Trong các cấu hình phối hợp, chọn tỷ lệ dự đoán validation trong ±20% cao nhất với điều kiện MAE toàn bộ và MAE nhóm 3–10 tỷ đều không cao hơn Random Forest tinh chỉnh. Bản 75/25 đạt 49,12% trên validation và cải thiện cả MAE lẫn tỷ lệ trong ±20% ở cả 5 fold so với Random Forest tinh chỉnh. Trên test, RMSE tăng nhẹ so với Random Forest tinh chỉnh. Tập test đã được xem qua nhiều vòng, nên các chỉ số phản ánh kết quả trên bộ dữ liệu này.

Baseline theo đơn giá khu vực, Ridge với log diện tích, Random Forest hiệu chỉnh theo giá khu vực và các tỷ trọng phối hợp khác đã được thử. Phường/xã chỉ giúp tăng thêm 0,34 điểm phần trăm trên validation và giảm MAE ở 2/5 fold; app dùng 10 thuộc tính ban đầu.

Chạy `python train.py` để huấn luyện lại cấu hình cuối, tạo `modelling/model.joblib` và cập nhật [chỉ số](metrics.csv), [dự đoán từng tin](test_predictions.csv) và [sai số theo phân khúc](segment_errors.csv).
