# Bản sửa sau review TestNewMethod 3222d81

## Thay đổi

- Streamlit và EDA cùng đọc `monthly_fold/canonical_all_cleaned.csv`, gồm 3 nhãn giá đã sửa từ trước.
  Không sửa raw/canonical đầu vào và không thay tập train/validation/test.
- EDA được dựng lại bằng `build_audited_eda.py`: giữ đủ loại nhà và địa phương,
  tính số mẫu/thống kê từ file, tính thiếu cả nhãn Chưa rõ, khảo sát quan hệ/outlier trên train.
  Phần thời gian mô tả mẫu, không suy ra mùa vụ hay biến động giá cùng một tài sản.
- So sánh 11 ứng viên: baseline, Ridge, RF, 7 thành phần và ensemble.
  Chọn bằng MAE toàn tập trung bình fold 1–2, không dùng chỉ số T11 để chọn.
- Train lại cả 3 fold, lưu artifact và tính lại toàn bộ báo cáo.
  Cấu hình tâm vị trí được lưu trong trạng thái feature engineer đã fit.
- Kiểm tra parity đủ 2.220 dòng sau khi tải lại artifact thay vì head(8).
  Đối chiếu phiên bản thư viện trước khi load model; cache phụ thuộc phiên bản file.
- Hash dữ liệu bao gồm cleaned snapshot và các CSV monthly thực sự dùng huấn luyện.
  Notebook mô hình hiện tại đọc trực tiếp reports; notebook thí nghiệm cũ có nhãn lịch sử.

## Kết quả lần chạy này

Model phục vụ: **CatBoost MAE (engineered features)**, chọn bằng validation T9–T10.

- MAE validation trung bình: 6.804440 tỷ.
- MAE toàn bộ test T11: 6.426614 tỷ.
- RMSE toàn bộ test: 27.834757 tỷ.
- R² toàn bộ test: 0.688256.
- MedAE: 1.425140 tỷ; MdAPE: 17.285%.
- Phạm vi diện tích: MAE 3.358410 tỷ.
- Phạm vi IQR dùng giá thật: MAE 2.255660 tỷ, chỉ tham chiếu sau dự đoán.

Ensemble có thể tốt hơn model được chọn trên riêng T11. Không dùng lợi thế đó để chọn lại sau khi xem test.
Khác biệt lần chạy/môi trường có thể làm thứ hạng thay đổi; đây là kết quả đo lại, không bảo đảm giảm mọi sai số.
Sai số lớn, đơn vị giá dữ liệu kế thừa và độ tin cậy tọa độ vẫn cần rà soát nghiệp vụ.

## Kiểm chứng

- 14/14 kiểm thử tiền xử lý và 14/14 kiểm thử pipeline/Streamlit: PASS.
- Artifact khớp tất cả 2.220 dự đoán test, rtol=1e-6; xem `artifact_parity.json`.
- EDA: 13 code cells, 13 hình; notebook mô hình cũng đã thực thi.
- Notebook kiểm chứng không thay đổi 35 CSV đầu vào; xem `eda_review/notebook_checks.json`.
- Không commit, push hoặc merge tự động. Thư mục original và checkout chính không bị chỉnh sửa.

## Chạy lại

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Muốn rebuild + train lại + EDA + test: `python run_pipeline.py` bằng môi trường đã cài đúng requirements.
