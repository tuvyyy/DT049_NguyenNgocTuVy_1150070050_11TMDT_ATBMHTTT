> **Tài liệu lịch sử.** Để kiểm tra bản cuối kỳ, dùng [README hiện hành](../../README.md). Một số lệnh bên dưới yêu cầu commit, nhật ký, thư mục làm việc hoặc môi trường cũ. Không chạy lệnh huấn luyện vào thư mục đã đóng băng. Các báo cáo liên kết là trích yếu công khai.

# USAD đối chứng trên HAI 21.03

Run `dt049-final-01` dùng encoder chung và hai decoder. Với cửa sổ phẳng `w`, định nghĩa `w1=D1(E(w))`, `w2=D2(E(w))` và `w3=D2(E(w1))`. Hai Adam lần lượt cập nhật encoder+D1 và encoder+D2. Ở epoch `n`, loss thứ nhất cộng sai số vòng lặp với trọng số `1−1/n`; loss thứ hai trừ sai số vòng lặp với trọng số đó. Các bước forward được tính lại sau cập nhật thứ nhất. [Bài USAD](https://doi.org/10.1145/3394486.3403392), [mã tác giả](https://github.com/manigalati/usad)

DT049 dùng 79 biến chuẩn hóa bằng scaler đã đóng băng và decoder đầu ra tuyến tính để dự đoán được giá trị z âm và dương. Mạng MLP hai tầng 96/48, latent 16 và 703.876 tham số. Cửa sổ trượt gồm 30 hàng quan sát kết thúc tại timestamp chấm. Scoring bỏ row 29 để bảo toàn mốc target đầu tiên row 30. Loss checkpoint là trung bình score tái tạo trên train3 stride 5. Điểm bất thường là `0.5*MSE(w,w1)+0.5*MSE(w,w3)` trên cả cửa sổ, dùng `score > Q99.9` của train3 stride 1 để mở alarm. Cùng timeline và evaluator sự kiện DT049.

| Seed | Điểm validation tốt nhất | Epoch tốt nhất/dừng | Q99.9 | Event F1 | FA/h |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0,284290 | 1/4 | 1,1744651794433594 | 0,71304 | 0,36650 |
| 43 | 0,254311 | 1/4 | 1,0127644538879395 | 0,70085 | 0,39399 |
| 44 | 0,268818 | 1/4 | 1,018087387084961 | 0,71930 | 0,37566 |

Ba seed đều phát hiện 41/50 và mỗi seed dùng 88.550 cửa sổ train, 95.755 cửa sổ validation stride 5, 478.771 giá trị calibration. Validation tăng mạnh sau epoch đầu. Các epoch này được giữ trong CSV. Kết quả phản ánh checkpoint do validation chọn, chưa chứng minh giai đoạn đối kháng ổn định. Cùng khoảng thời gian chấm giúp đối chiếu sự kiện. USAD quan sát cả tín hiệu tại `t` trong cửa sổ tái tạo, trong khi GRU/LSTM chỉ dùng 30 tín hiệu quá khứ khi dự báo tại `t`.

Tham số và quy tắc score nằm trong [config](config.json). Run có [manifest](runs/dt049-final-01/file_inventory.csv), [metrics](runs/dt049-final-01/metrics.csv), ba checkpoint, history, calibration và score archive từng phiên. Entrypoint `run_usad.py` nhận `--run-id` mới và `--etapr` trỏ vào checkout eTaPR đã khóa. [Tái lập và phương pháp](../../final_verification/REPRODUCIBILITY.md)
