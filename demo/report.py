"""Read-only viewer for DT049 evidence and locally computed examples."""
from pathlib import Path
import pandas as pd
import streamlit as st

root=Path(__file__).resolve().parents[1]
docs=root/'docs/report'
cases=root/'build/cases'
st.set_page_config(page_title="DT049 · HAI 21.03",layout="wide")
st.caption("DT049    /    HAI 21.03     •     KẾT QUẢ TỪ CSV     /     NGUYỄN NGỌC TÚ VY")
st.title("Phát hiện bất thường trong hệ thống công nghiệp")
st.write("Dữ liệu ghi mỗi giây. GRU và LSTM dự báo bước kế tiếp từ 30 mẫu trước. USAD tái tạo cửa sổ chứa mẫu đang xét.")
views=st.tabs(["So sánh mô hình","Năm phiên kiểm tra","Dự báo GRU42","Thống kê ghép cặp"])
with views[0]:
    f=pd.read_csv(docs/'tables/family.csv').query("level_2=='event_f1'")
    counts=pd.read_csv(docs/'tables/overlap.csv').iloc[-1]
    for col,label,key in zip(st.columns(4),['Số sự kiện','Đích ban đầu','Hàng trùng train','Đích còn lại'],['events','targets','duplicate_rows','retained']):
        col.metric(label,f"{int(counts[key]):,}".replace(',','.'))
    st.subheader("Event F1 trước và sau khi loại cửa sổ trùng")
    comp=f.pivot(index="family",columns="scenario",values="mean").rename(columns={"full":"Gốc","overlap_filtered":"Đã lọc"})
    comp.index=comp.index.str.upper()
    a,b=st.columns([1.6,1])
    a.bar_chart(comp,stack=False,color=['#168778','#27557D'],height=310)
    b.dataframe(comp.style.format('{:.5f}'),width='stretch')
    b.caption("Trung bình ba seed 42–44 cho mạng học sâu. Giữ nguyên Q99,9. Loại cửa sổ nếu một trong 31 hàng trùng train theo thời gian và 79 giá trị.")
with views[1]:
    st.subheader("Kết quả GRU42 theo phiên")
    frame=pd.read_csv(docs/'tables/per_session.csv').query("model_id=='gru_seed42' and scenario=='full'").drop(columns=['scenario','model_id'])
    frame['FA/h']=3600*frame.normal_fa_events/frame.normal_seconds
    st.dataframe(frame,hide_index=True,width='stretch')
    st.caption("FA/h dùng thời lượng bình thường trong từng phiên. Một sự kiện thật chỉ được ghép một lần.")
with views[2]:
    if (cases/'summary.csv').exists():
        s=pd.read_csv(cases/'summary.csv')
        chosen=st.radio("Trường hợp",["Phát hiện","Bỏ sót","Báo giả"],horizontal=True)
        key=dict(zip(["Phát hiện","Bỏ sót","Báo giả"],["hit","miss","false_alarm"]))[chosen]
        item=s[s['case']==key].iloc[0]
        st.subheader(f"{item.session} · {item.event} · {item.time}")
        for column,label,value in zip(st.columns(4),["RMSE","Q99,9","Nhãn thật","Cảnh báo"],[f"{item.rmse:.6f}",f"{item.q999:.6f}",str(item.attack),"Có" if item.alarm else "Không"]):
            column.metric(label,value)
        window=pd.read_csv(cases/(key+'_window.csv'),index_col=0)
        detail=pd.read_csv(cases/(key+'_signals.csv'))
        a,b=st.columns([1.3,1])
        with a:
            signal=st.selectbox("Tín hiệu chuẩn hóa · 30 giây trước đích",window.columns,index=int(detail.error.abs().argmax()))
            st.line_chart(window[[signal]],height=240,color='#168778')
        with b:
            st.write("Dự báo và giá trị thực của 79 tín hiệu tại đích")
            st.dataframe(detail,hide_index=True,height=320,width='stretch')
        st.caption("Với sự kiện bỏ sót, hiển thị điểm cao nhất trong khoảng có nhãn. Báo giả là một điểm vượt ngưỡng khi nhãn bằng 0.")
        with st.expander("Ma trận 30 × 79"):
            st.dataframe(window)
    else:
        st.info("Chạy python scripts/show_cases.py sau khi tải dữ liệu, rồi tải lại trang.")
with views[3]:
    st.subheader("Chênh lệch LSTM − GRU")
    st.write("3.125 cách lấy mẫu lại có thứ tự trên năm phiên. Giữ cặp seed, lấy trung bình hiệu. Khoảng 95% của Event F1 chứa 0.")
    st.dataframe(pd.read_csv(docs/'statistics/paired_session_bootstrap_3125.csv').iloc[:,[0,2,3,4]],hide_index=True,width='stretch')
    st.write("McNemar exact và hiệu chỉnh Holm")
    st.dataframe(pd.read_csv(docs/'statistics/mcnemar_exact_holm.csv'),hide_index=True,width='stretch')

