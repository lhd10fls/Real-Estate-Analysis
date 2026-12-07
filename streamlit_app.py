from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ml_pipeline import EXTENDED_OPTIONAL_COLUMNS, FEATURES
from project_data import ANALYSIS_DATA, load_analysis_data
from model_runtime import validate_artifact_runtime
from eda_helpers import missing_by

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed'
REPORT = ROOT / 'reports'
ALL_INPUT_COLS = FEATURES + EXTENDED_OPTIONAL_COLUMNS


@st.cache_data
def _cached_data(revision):
    return load_analysis_data(ROOT)


@st.cache_resource
def _cached_artifact(revision):
    validate_artifact_runtime(ROOT / 'modelling' / 'metadata.json')
    return joblib.load(ROOT / 'modelling' / 'model.joblib')


def data():
    stat = (ROOT / ANALYSIS_DATA).stat()
    return _cached_data((stat.st_mtime_ns, stat.st_size))


def artifact():
    paths = [ROOT / 'modelling' / name for name in ('model.joblib', 'metadata.json')]
    revision = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
    return _cached_artifact(revision)


def predict(model, frame):
    if model.get('baseline', False):
        return model['model'].predict(np.zeros((len(frame), 1)))
    expected = model.get('input_columns', FEATURES)
    cols = [c for c in expected if c in frame.columns]
    if not set(FEATURES).issubset(cols):
        cols = FEATURES
    return model['model'].predict(frame[cols])


def main():
    st.set_page_config(page_title='Bất động sản Việt Nam', layout='wide')
    st.title('Bất động sản Việt Nam')
    if not (DATA / 'canonical_all.csv').exists() or not (ROOT / 'modelling' / 'model.joblib').exists():
        st.error('Chưa có dữ liệu hoặc mô hình đã huấn luyện. Vui lòng chạy train.py trước.')
        st.stop()

    try:
        d = data()
        model = artifact()
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()
    st.caption('Giá chào bán · Đơn vị: tỷ VND · Dữ liệu lịch sử từ tin đăng (08/2026 – 11/2026)')

    cities = sorted(d.city_province.dropna().unique())
    selected_city = st.sidebar.multiselect('Tỉnh / thành phố', cities)
    selected_type = st.sidebar.multiselect('Loại nhà', sorted(d.property_type.dropna().unique()))
    month_labels = {8: 'Tháng 8/2026', 9: 'Tháng 9/2026', 10: 'Tháng 10/2026', 11: 'Tháng 11/2026'}
    selected_months = st.sidebar.multiselect(
        'Tháng đăng tin',
        list(month_labels.keys()),
        format_func=lambda m: month_labels.get(m, str(m)),
    )

    filtered = d.copy()
    if selected_city:
        filtered = filtered[filtered.city_province.isin(selected_city)]
    if selected_type:
        filtered = filtered[filtered.property_type.isin(selected_type)]
    if selected_months:
        filtered = filtered[filtered.posting_month.isin(selected_months)]
    filter_key = (tuple(sorted(selected_city)), tuple(sorted(selected_type)), tuple(sorted(selected_months)))
    if st.session_state.get('batch_filter_key') != filter_key:
        st.session_state.pop('batch', None)
    st.session_state['batch_filter_key'] = filter_key

    a, b, c = st.columns(3)
    a.metric('Tin đăng', f'{len(filtered):,}')
    b.metric('Giá trung vị (tỷ VND)', f'{filtered.price.median():.2f}' if filtered.price.notna().any() else '—')
    c.metric('Diện tích trung vị (m²)', f'{filtered.area.median():.1f}' if filtered.area.notna().any() else '—')

    tab_data, tab_eda, tab_model, tab_predict = st.tabs(['Dữ liệu', 'Phân tích', 'Đánh giá', 'Dự đoán'])

    with tab_data:
        cols_show = [
            'record_id', 'source', 'posted_date', 'city_province', 'district',
            'property_type', 'area', 'price', 'price_status', 'eligible_for_model',
        ]
        st.dataframe(filtered[[c for c in cols_show if c in filtered.columns]], hide_index=True)
        st.download_button(
            'Tải dữ liệu lọc',
            filtered.to_csv(index=False).encode('utf-8-sig'),
            'listings_filtered.csv',
            'text/csv',
        )
        st.caption('Thiếu/chưa rõ theo nguồn (%), trên toàn bộ dữ liệu cleaned; Không nội thất là thông tin đã biết.')
        st.dataframe(missing_by(d, 'source').reset_index(), hide_index=True)

    with tab_eda:
        if filtered.empty:
            st.info('Không có tin phù hợp bộ lọc.')
        else:
            st.subheader(f'Phân bố Giá & Loại hình BĐS (Phạm vi: {len(filtered):,} tin canonical đang lọc)')
            st.plotly_chart(px.histogram(filtered, x='price', nbins=60, labels={'price': 'Giá chào bán (tỷ VND)'}), width='stretch')
            counts = filtered.groupby('property_type').size().rename('Số tin').reset_index()
            st.plotly_chart(px.bar(counts, x='property_type', y='Số tin', labels={'property_type': 'Loại nhà'}), width='stretch')

            st.subheader('Phân bố theo thời gian đăng tin (08/2026 – 11/2026)')
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                month_counts = filtered.groupby('posting_month').size().rename('Số tin').reset_index()
                month_counts['Tháng'] = month_counts['posting_month'].map(month_labels)
                st.plotly_chart(px.bar(month_counts, x='Tháng', y='Số tin', title='Khối lượng tin đăng theo tháng', color='Tháng'), width='stretch')
            with col_t2:
                price_trend = filtered.groupby('posting_month')['price'].median().rename('Giá trung vị (tỷ)').reset_index()
                price_trend['Tháng'] = price_trend['posting_month'].map(month_labels)
                st.plotly_chart(px.line(price_trend, x='Tháng', y='Giá trung vị (tỷ)', title='Biến động giá trung vị theo tháng', markers=True), width='stretch')

            dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_vn = {
                'Monday': 'Thứ 2', 'Tuesday': 'Thứ 3', 'Wednesday': 'Thứ 4',
                'Thursday': 'Thứ 5', 'Friday': 'Thứ 6', 'Saturday': 'Thứ 7', 'Sunday': 'Chủ Nhật',
            }
            if 'day_of_week' in filtered.columns and filtered['day_of_week'].notna().any():
                dow_df = filtered.groupby('day_of_week').size().reindex(dow_order).dropna().rename('Số tin').reset_index()
                dow_df['Thứ'] = dow_df['day_of_week'].map(dow_vn)
                st.plotly_chart(px.bar(dow_df, x='Thứ', y='Số tin', title='Mật độ đăng tin theo ngày trong tuần', color='Thứ'), width='stretch')

            coords = filtered[['latitude', 'longitude']].dropna()
            if not coords.empty:
                st.caption('Tọa độ từ nguồn tin, chưa xác minh vị trí thực tế. Muaban chưa bổ sung tọa độ.')
                st.map(coords.rename(columns={'latitude': 'lat', 'longitude': 'lon'}))

        with st.expander('Phân tích đã kiểm chứng: dữ liệu thiếu, giá và quan hệ thuộc tính'):
            st.caption('Các hình tổng hợp dưới đây dùng toàn bộ dữ liệu cleaned hoặc train T8–T10 theo tiêu đề; không thay đổi theo bộ lọc bên trái.')
            for name in ('01_missingness', '05_price_by_type', '07_train_correlations', '09_outlier_sensitivity'):
                figure = REPORT / 'eda_review' / f'{name}.png'
                if figure.exists():
                    st.image(str(figure))

    with tab_model:
        st.subheader(f"Mô hình đang phục vụ ứng dụng: {model['name']}")
        st.caption(
            model.get(
                'evaluation_protocol',
                'Huấn luyện trên T8–T10, đánh giá độc lập trên T11 đã cách ly nhóm tài sản (0% trùng nhóm, 0% self-leakage).',
            )
        )
        st.markdown('**Bảng chính và các phạm vi đối chiếu: test theo thời gian T11, 2.220 tin đã cách ly nhóm.**')
        st.caption('Model được chọn bằng MAE trung bình T9–T10. T11 đã được xem trong quá trình phát triển; đây không phải kiểm định trên một bộ dữ liệu bên ngoài mới.')
        st.dataframe(pd.read_csv(REPORT / 'metrics.csv'), hide_index=True)
        st.image(str(REPORT / 'test_diagnostics.png'))

        scope_path = REPORT / 'monthly_fold_scope_summary.csv'
        if scope_path.exists():
            st.markdown('**Chi tiết 3 khung thời gian tăng trưởng (Expanding-Window, 3 tầng phạm vi minh bạch):**')
            st.dataframe(pd.read_csv(scope_path), hide_index=True)

        monthly_diag_path = REPORT / 'monthly_fold_diagnostics.png'
        if monthly_diag_path.exists():
            st.image(str(monthly_diag_path))

        st.markdown('**Sai số theo phân khúc trên toàn bộ Holdout Tháng 11 (không lọc giá thật):**')
        st.dataframe(pd.read_csv(REPORT / 'segment_errors.csv'), hide_index=True)
        st.warning(
            'Giá chào bán không phải giá giao dịch. Chỉ số IQR chỉ là bảng tham chiếu phân khúc phổ thông (<=39 tỷ, <=225 m²), '
            'không đại diện cho toàn thị trường chứa bất động sản siêu sang >100 tỷ.'
        )

    with tab_predict:
        st.caption(f"Dự đoán trực tiếp bằng artifact thống nhất: `{model['name']}` (tự động suy luận tâm Phường/Quận nếu để trống tọa độ).")
        city_value = st.selectbox('Thành phố', cities)
        district_values = sorted(d.loc[d.city_province.eq(city_value), 'district'].dropna().unique())
        district_value = st.selectbox('Quận / huyện', district_values or ['Chưa rõ'])
        with st.form('prediction'):
            ptype = st.selectbox('Loại bất động sản', sorted(d.property_type.dropna().unique()))
            col_a, col_b = st.columns(2)
            with col_a:
                area = st.number_input('Diện tích (m²)', min_value=1.0, max_value=100000.0, value=80.0)
                width = st.number_input('Mặt tiền (m)', min_value=0.0, max_value=1000.0, value=5.0)
                width_unknown = st.checkbox('Chưa rõ mặt tiền', value=False)
            with col_b:
                road_width = st.number_input('Độ rộng đường trước nhà (m)', min_value=0.0, max_value=200.0, value=6.0)
                road_unknown = st.checkbox('Chưa rõ độ rộng đường', value=True)
                address_input = st.text_input('Địa chỉ / Phường / Đường (tùy chọn)', value='')

            rooms = {}
            defaults = {'n_bedrooms': 3, 'n_bathrooms': 2, 'n_floors': 3}
            col_r1, col_r2, col_r3 = st.columns(3)
            for col_ui, (column, label) in zip(
                (col_r1, col_r2, col_r3),
                [('n_bedrooms', 'Phòng ngủ'), ('n_bathrooms', 'Phòng tắm'), ('n_floors', 'Số tầng')],
            ):
                with col_ui:
                    val = st.number_input(label, min_value=0, max_value=200, value=defaults[column], step=1)
                    unknown = st.checkbox('Chưa rõ ' + label.lower(), value=(ptype == 'Chung cư' and column == 'n_floors'))
                    rooms[column] = np.nan if unknown else val

            legal = st.selectbox('Pháp lý', sorted(d.legal.unique()))
            interior = st.selectbox('Nội thất', sorted(d.interior.unique()))
            submit = st.form_submit_button('Ước lượng giá')

        if submit:
            row = {
                'area': area,
                'front_width': np.nan if width_unknown else width,
                'front_road_width': np.nan if road_unknown else road_width,
                **rooms,
                'city_province': city_value,
                'district': district_value,
                'property_type': ptype,
                'legal': legal,
                'interior': interior,
                'address': address_input.strip() if address_input.strip() else np.nan,
                'latitude': np.nan,
                'longitude': np.nan,
                'title': np.nan,
                'source': 'Unknown',
            }
            input_df = pd.DataFrame([row])
            value = float(predict(model, input_df)[0])
            if np.isfinite(value) and value > 0:
                st.success(f'Giá chào bán ước lượng: {value:,.2f} tỷ VND (~{value * 1000 / area:,.1f} triệu/m²)')
                with st.expander('Xem thông tin đầu vào đã truyền cho mô hình'):
                    st.dataframe(input_df, hide_index=True)
            else:
                st.error('Mô hình không trả giá hợp lệ cho thông tin này.')

        if st.button('Dự đoán các tin đang lọc', disabled=filtered.empty):
            eligible = filtered[filtered.area.gt(0)].copy()
            if eligible.empty:
                st.info('Không có tin với diện tích hợp lệ.')
            else:
                eligible['predicted_price_billion'] = predict(model, eligible)
                st.session_state['batch'] = eligible[['record_id', 'price', 'predicted_price_billion']]
        if 'batch' in st.session_state:
            st.dataframe(st.session_state['batch'], hide_index=True)
            st.download_button(
                'Tải dự đoán',
                st.session_state['batch'].to_csv(index=False).encode('utf-8-sig'),
                'predictions.csv',
                'text/csv',
            )


if __name__ == '__main__':
    main()
