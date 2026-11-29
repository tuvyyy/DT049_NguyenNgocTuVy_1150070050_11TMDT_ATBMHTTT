# Backup cho cuối kỳ

Thư mục này lưu các bản chụp tài liệu và kết quả nghiên cứu trước đây.

- `tai_lieu/`: README dài trước khi rút gọn và tài liệu nghiên cứu V1/GRU cũ.
- `legacy/`: bộ tạo cửa sổ cũ không còn được GRU dùng và sáu file thử 30 epoch.
- `manifest.json`: vị trí cũ, vị trí backup và SHA-256 của 21 file đã lưu.

Backup giữ đúng nội dung file đã commit trên Git. Với file văn bản, dùng xuống
dòng LF của Git để tránh lệch hash khi chuyển Windows/Kali; checkpoint và hình
giữ nguyên byte. `.gitattributes` giữ nội dung backup ổn định trên cả hai máy.

Các test giữa kỳ dùng `python -m unittest discover -s tests -p 'test_*.py' -v`.

Các tài liệu trong `tai_lieu/` giữ nguyên nội dung lịch sử, gồm cả đường dẫn
và lệnh của những thí nghiệm đã gỡ. Hướng dẫn hiện tại nằm ở
`docs/HUONG_DAN_GIUA_KY.md` tại gốc dự án.
