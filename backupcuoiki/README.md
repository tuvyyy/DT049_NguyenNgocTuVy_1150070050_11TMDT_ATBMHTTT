# Backup cho cuối kỳ

Thư mục này lưu tài liệu nghiên cứu về HAI 21.03, các baseline và GRU.

- `tai_lieu/docs/`: tài liệu dữ liệu, mô hình, giao thức benchmark và phân tích.
- `manifest.json`: vị trí cũ, vị trí backup và SHA-256 của các tài liệu đã lưu.

Backup giữ đúng nội dung file đã commit trên Git. Với file văn bản, dùng xuống
dòng LF của Git để tránh lệch hash khi chuyển Windows/Kali; checkpoint và hình
giữ nguyên byte. `.gitattributes` giữ nội dung backup ổn định trên cả hai máy.

Các test giữa kỳ dùng `python -m unittest discover -s tests -p 'test_*.py' -v`.

Các tài liệu giữ nguyên nội dung lịch sử. Xem [README của dự án](../README.md)
để chạy phiên bản hiện tại. Bộ tạo cửa sổ GRU nằm trong `src/gru_dataset.py`.
