"""Web dự báo chậm tiến độ – dùng nguyên mô hình từ Mục 14."""
from pathlib import Path
from io import BytesIO
import joblib
import numpy as np
import pandas as pd
import sklearn

MODEL_PATH = Path(__file__).resolve().parent / 'mo_hinh_random_forest_final.joblib'
THRESHOLD = 0.5
OUTPUT_COLS = ['XacSuat_Cham', 'XacSuat_Dung', 'KetQua_AI', 'DuBao_AI']


def load_model(path):
    # Chỉ đọc mô hình do chính bạn tạo, không tải joblib từ nguồn lạ.
    obj = joblib.load(path)
    model, features = obj['model'], list(obj['bien'])
    if not features or len(set(features)) != len(features):
        raise ValueError('Danh sách biến trong mô hình không hợp lệ.')
    if set(model.classes_) != {0, 1}:
        raise ValueError('Mô hình phải có hai lớp nội bộ 0 và 1.')
    if hasattr(model, 'feature_names_in_') and list(model.feature_names_in_) != features:
        raise ValueError('Danh sách biến không khớp mô hình.')
    labels = obj.get('metadata', {}).get('label')
    if labels != {0: 'Dung', 1: 'Cham'}:
        raise ValueError('Quy ước nhãn không khớp code DoAn_RF_3GiaiDoan_Recall.py.')
    return obj, model, features


def predict_table(model, features, df):
    if df.empty:
        raise ValueError('File không có dòng dữ liệu.')
    if 'KetQua' in df.columns:
        raise ValueError('Hãy bỏ cột KetQua khỏi bản Excel dùng để dự báo độc lập.')
    if any(c in df.columns for c in OUTPUT_COLS):
        raise ValueError('Hãy dùng file đầu vào chưa có các cột dự báo AI.')
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError('Thiếu cột: ' + ', '.join(missing))
    X = df[features].apply(pd.to_numeric, errors='raise')
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError('Có giá trị vô cực trong các biến đầu vào.')
    if X.isna().all(axis=1).any():
        raise ValueError('Có dòng bị trống toàn bộ các biến bắt buộc. Hãy kiểm tra lại.')
    if X.isna().any().any():
        imp = getattr(model, 'named_steps', {}).get('imp')
        if imp is None or getattr(imp, 'strategy', None) != 'median' or not hasattr(imp, 'statistics_'):
            raise ValueError('Dữ liệu có ô trống nhưng mô hình không có bộ điền khuyết median đã huấn luyện.')
    # Pipeline tự điền giá trị thiếu theo median đã học từ Train.
    # Không tính median trên tập kiểm chứng, không huấn luyện lại.
    p = model.predict_proba(X)[:, list(model.classes_).index(1)]
    late = p >= THRESHOLD
    out = df.copy()
    out['XacSuat_Cham'] = p
    out['XacSuat_Dung'] = 1 - p
    # Code gốc: KetQua=0 là chậm; KetQua=1 là đúng.
    out['KetQua_AI'] = np.where(late, 0, 1)
    out['DuBao_AI'] = np.where(late, 'Chậm tiến độ', 'Đúng tiến độ')
    return out


def excel_bytes(df, sheet='DuBao'):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name=sheet)
        ws = writer.sheets[sheet]
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        for col in ('XacSuat_Cham', 'XacSuat_Dung'):
            if col in df.columns:
                j = df.columns.get_loc(col) + 1
                for i in range(2, len(df)+2):
                    ws.cell(i, j).number_format = '0.00%'
        for cells in ws.columns:
            ws.column_dimensions[cells[0].column_letter].width = max(14, min(35, len(str(cells[0].value)) + 4))
    return buf.getvalue()


def main():
    import streamlit as st
    st.set_page_config(page_title='AI dự báo chậm tiến độ', page_icon='🏗️', layout='wide')
    st.title('HỆ THỐNG AI DỰ BÁO CHẬM TIẾN ĐỘ XÂY DỰNG')
    st.caption('Random Forest | Phiên bản V3 - hỗ trợ ô trống (median Train) | Chỉ suy luận, không huấn luyện lại')
    if not MODEL_PATH.is_file():
        st.error('Chưa tìm thấy ' + MODEL_PATH.name + '. Hãy đặt file mô hình cạnh file Python.')
        st.stop()

    @st.cache_resource
    def cached_model(path, modified):
        return load_model(path)

    try:
        payload, model, features = cached_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception as e:
        st.error(f'Không đọc được mô hình: {e}')
        st.stop()
    metadata = payload.get('metadata', {})
    saved_version = metadata.get('sklearn_version')
    if saved_version and saved_version != sklearn.__version__:
        st.error(f'Mô hình lưu bằng scikit-learn {saved_version}; môi trường đang dùng {sklearn.__version__}. Hãy chạy bằng môi trường huấn luyện gốc.')
        st.stop()
    st.success('Đã tải mô hình Random Forest chính thức.')
    c1, c2, c3 = st.columns(3)
    c1.metric('Số biến đầu vào', len(features))
    c2.metric('Số mẫu huấn luyện', metadata.get('n_train', '—'))
    c3.metric('Số cây', payload.get('tham_so', {}).get('n_estimators', '—'))
    with st.expander('Các biến đầu vào bắt buộc'):
        st.write(', '.join(features))
        st.caption('Sử dụng đúng tên cột, đơn vị và quy ước như dữ liệu huấn luyện. Ngưỡng dự báo chậm: 0,5.')
    st.caption('Mô hình phát triển từ dữ liệu mô phỏng; xác suất là điểm dự báo của mô hình, chưa được xác nhận hiệu chuẩn trên công trường thực tế.')
    batch, single = st.tabs(['Dự báo hàng loạt', 'Dự báo từng trường hợp'])
    with batch:
        st.subheader('Tải dữ liệu cần dự báo')
        st.download_button('Tải mẫu Excel đầu vào', excel_bytes(pd.DataFrame(columns=['ID']+features), 'DuLieu'), 'Mau_du_lieu.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        uploaded = st.file_uploader('Chọn file Excel (.xlsx)', type=['xlsx'])
        if uploaded is not None:
            try:
                book = pd.ExcelFile(uploaded, engine='openpyxl')
                sheet = st.selectbox('Chọn sheet dữ liệu', book.sheet_names, index=book.sheet_names.index('DuLieu') if 'DuLieu' in book.sheet_names else 0)
                df = pd.read_excel(book, sheet_name=sheet)
                st.dataframe(df.head(10), use_container_width=True)
                st.caption(f'Tổng số dòng đầu vào: {len(df)}. Giữ nguyên MaDuAn, Ngay, ID (nếu có) và thứ tự dòng.')
                if set(features).issubset(df.columns):
                    n_missing = int(df[features].isna().sum().sum())
                    if n_missing:
                        st.warning(f'Có {n_missing} ô trống trong các biến mô hình cần dùng. Pipeline sẽ xử lý bằng median đã học từ tập Train, nếu bộ điền khuyết đã được lưu cùng mô hình.')
                # Tính lại với file/sheet đang chọn, không giữ kết quả cũ.
                if st.checkbox('Thực hiện dự báo hàng loạt'):
                    out = predict_table(model, features, df)
                    n_late = int((out['KetQua_AI'] == 0).sum())
                    a,b,c = st.columns(3)
                    a.metric('Tổng số mẫu', len(out))
                    b.metric('Chậm tiến độ', n_late)
                    c.metric('Đúng tiến độ', len(out)-n_late)
                    st.dataframe(out.style.format({'XacSuat_Cham':'{:.2%}', 'XacSuat_Dung':'{:.2%}'}), use_container_width=True)
                    st.download_button('Tải Excel kết quả dự báo', excel_bytes(out), 'Ket_qua_AI_du_bao.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
            except Exception as e:
                st.error(str(e))
    with single:
        st.subheader('Nhập thông số của một trường hợp')
        with st.form('single_form'):
            cols = st.columns(2)
            values = {name: cols[i%2].text_input(name, placeholder='Nhập giá trị theo đơn vị gốc') for i,name in enumerate(features)}
            submitted = st.form_submit_button('Dự báo tiến độ')
        if submitted:
            try:
                out = predict_table(model, features, pd.DataFrame([values]).replace(r'^\s*$', np.nan, regex=True))
                row = out.iloc[0]
                if row['KetQua_AI'] == 0:
                    st.warning(row['DuBao_AI'])
                else:
                    st.success(row['DuBao_AI'])
                st.metric('Xác suất chậm theo mô hình', f"{row['XacSuat_Cham']:.2%}")
            except Exception as e:
                st.error(str(e))

if __name__ == '__main__':
    main()
