# Phạm vi bản sửa EDA

Đã khôi phục model, training, Streamlit, requirements và toàn bộ báo cáo ML
về commit 3222d81. Model phục vụ là SmartRealEstateEnsemble như bản cũ.
Đã đối chiếu binary model bằng SHA256 và các file ML bằng Git diff.

Chỉ giữ notebook EDA, helper dựng EDA, bảng/hình trong thư mục này, hướng dẫn
EDA và requirements-eda.txt. Dữ liệu raw, cleaned và các tập chia không bị sửa.
Notebook đã chạy 13 code cells, tạo 13 hình; kiểm tra hash 43 file dữ liệu/ML
trước và sau đều không đổi. Phần phân tích lỗi chỉ đọc dự đoán lịch sử đã lưu,
không train lại, không chọn lại model và không xác nhận lại parity của model cũ.

Số liệu báo cáo cũ trên toàn T11: MAE 6.159748809 tỷ, RMSE 24.751183489 tỷ,
R² 0.753501020. Đây là số liệu giữ nguyên từ báo cáo gốc.
