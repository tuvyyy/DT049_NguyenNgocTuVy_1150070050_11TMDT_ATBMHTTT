> **Tài liệu lịch sử.** Để kiểm tra bản cuối kỳ, dùng [README hiện hành](../../README.md). Một số lệnh bên dưới yêu cầu commit, nhật ký, thư mục làm việc hoặc môi trường cũ. Không chạy lệnh huấn luyện vào thư mục đã đóng băng. Các báo cáo liên kết là trích yếu công khai.

# Đối chứng LSTM W30 H54

Thực nghiệm dùng nhánh full-project tại commit 8f2e35f9bc4b8e1683cc2d7fdb3616ec90567eca, tám CSV HAI 21.03 đã khóa và toàn bộ hồ sơ audit_final của lần kiểm toán. Mã và đầu ra LSTM nằm trong thư mục này. Các cấu hình, mô hình và benchmark tham chiếu được kiểm SHA-256 trước và sau thí nghiệm.

## Môi trường

Tạo môi trường Python 3.14, cài requirements-lock.txt và PyTorch CPU theo hướng dẫn repo. Trong lần chạy này dùng Windows, Python 3.14.10 và PyTorch 2.14.0+cpu. Nếu clone sạch, chuẩn bị đủ tám file ghi vào manifest và phục hồi hồ sơ audit_final của commit nêu trên. [Hướng dẫn repo](../../README.md), [audit](../../audit_final/AUDIT_REPORT.md)

Từ thư mục gốc repo, chạy lần lượt bằng Python của môi trường đã cài.

~~~text
python -B experiments/lstm_w30_h54/train_lstm.py preflight
python -B -m unittest discover -s experiments/lstm_w30_h54/tests -p test_lstm.py -v
python -B experiments/lstm_w30_h54/run_legacy_tests.py
python -B -u experiments/lstm_w30_h54/train_lstm.py train
python -B -u experiments/lstm_w30_h54/evaluate_lstm.py
python -B -u experiments/lstm_w30_h54/verify_lstm.py
python -B experiments/lstm_w30_h54/report_lstm.py
~~~

Bộ test cũ chạy trên Git archive vào thư mục tạm. Lỗi môi trường được giữ trong log và có thể chạy lại cùng lệnh. Quá trình huấn luyện dùng tuần tự seed 42, 43, 44. Nếu gián đoạn sau khi đã lưu checkpoint trạng thái epoch, dùng lệnh sau trên đúng đầu ra đang chạy.

~~~text
python -B -u experiments/lstm_w30_h54/train_lstm.py train --resume
~~~

Recovery kiểm seed, cấu hình, mã, dữ liệu, SHA-256 và môi trường trước khi nạp trọng số, Adam, lịch sử, patience và các trạng thái RNG. Epoch đang chạy dở bắt đầu lại từ cuối epoch đã ghi. Các seed đã hoàn thành được đối chiếu checksum. Fresh run cần thư mục đầu ra mới cho cùng mã và cùng bố cục trong repo.

Ba threshold được khóa trước khi evaluator đọc dữ liệu test. Tệp thresholds/frozen.json và các score train3 là bằng chứng. Artifact predictions dùng NPZ, mỗi mảng thẳng hàng theo timestamp mục tiêu của một phiên. Cờ overlap_window_excluded ghi từng cửa sổ được dùng trong bảng độ nhạy. Tệp checkpoints/recovery chứa trạng thái kỹ thuật phục vụ resume. Ba tệp lstm_seedN.pt ở cấp checkpoints là checkpoint được chọn để chấm.

## Đọc kết quả

- [Báo cáo thực nghiệm](EXPERIMENT_REPORT.md) và [bảng so sánh tám cấu hình](tables/model_comparison.csv).
- [Lịch sử và chọn epoch](tables/training_summary.csv), [ngưỡng stride 1](thresholds/threshold_summary.csv) và [manifest kiểm hash](evidence/hashes.csv).
- [Kết quả LSTM theo phiên](tables/replay_per_session.csv), [50 event ID](tables/events_50.csv) và [phân tích loại cửa sổ trùng](tables/overlap_sensitivity.csv).
- [Danh mục đầy đủ](evidence/file_inventory.csv) liệt kê checkpoint, score, CSV, PNG, mã và log. Lưu nguyên bản benchmark chấm đủ 401.855 target mỗi seed. Phần loại cửa sổ trùng chỉ dùng cho hậu kiểm.
