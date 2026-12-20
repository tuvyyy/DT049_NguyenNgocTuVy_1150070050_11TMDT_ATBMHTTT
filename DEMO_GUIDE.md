# DT049 · Hướng dẫn trình diễn

Dùng [README](README.md) để cài môi trường và tải HAI. Thực hiện tại gốc dự án với Python của môi trường ảo. Trên PowerShell có thể dùng `& $P` thay cho `python`. Chuẩn bị trước khi trình bày để không phải đợi học mô hình.

## Chuẩn bị dữ liệu và hai giao diện

```bash
python scripts/verify_package.py --lock
python scripts/download_hai.py --verify-only
python scripts/show_cases.py
python demo/check_product.py
```

Mở hai terminal riêng. Terminal thứ nhất phục vụ [trình xem CSV](http://127.0.0.1:8642). Terminal thứ hai mở [dashboard gốc](http://127.0.0.1:8641).

```bash
python -m streamlit run demo/report.py --server.headless true --server.address 127.0.0.1 --server.port 8642 --browser.gatherUsageStats false
```

```bash
python -m streamlit run demo/app.py --server.headless true --server.address 127.0.0.1 --server.port 8641 --browser.gatherUsageStats false
```

### Trình tự trình bày

1. **Giới thiệu dữ liệu.** Mở [bảng tám phiên](docs/report/tables/sessions.csv). train1 và train2 dùng học, train3 chọn checkpoint và ngưỡng. Test1–5 có 50 khoảng tấn công. Dữ liệu có trùng train nên cần đọc cả phân tích độ nhạy.
2. **Đi từ cửa sổ đến quyết định.** Trong trình xem, chọn **Dự báo GRU42**, mở **Ma trận 30 × 79**, đổi tín hiệu trên đồ thị. Xem cột dự báo, giá trị thực và sai số tại giây tiếp theo. RMSE lấy căn trung bình bình phương 79 sai số. Điểm lớn hơn Q99,9 bằng 1,058582 sinh báo động. Script vừa chạy dùng checkpoint GRU42 gốc và kiểm tra lại điểm lưu. Giao diện chỉ đọc CSV, không tự học.
3. **Chuyển qua ba trường hợp.** Dùng các nút chọn bên dưới để kiểm tra ba tình huống theo giờ ghi trong HAI.

| Nút | Phiên và thời gian | RMSE | Diễn giải |
|---|---|---:|---|
| [Phát hiện](docs/report/screenshots/phat_hien.png) | test1_atk_02 · 07/07/2020 17:29:35 | 1,131595 | Vượt ngưỡng sau 84 giây |
| [Bỏ sót](docs/report/screenshots/bo_sot.png) | test2_atk_09 · 10/07/2020 03:05:35 | 1,048110 | Điểm cao nhất trong sự kiện vẫn dưới ngưỡng |
| [Báo giả](docs/report/screenshots/bao_gia.png) | test1 · 07/07/2020 15:11:29 | 1,118095 | Vượt ngưỡng với nhãn 0 |

4. **Kiểm tra theo phiên.** Chọn [Năm phiên kiểm tra](docs/report/screenshots/nam_phien.png). Cộng TP được 40. Cộng thời gian bình thường rồi tính FA/h, tránh lấy trung bình đơn giản năm tỷ lệ. Chạy `python DT049_replay_GRU_readonly.py --repo .` để xem đối chiếu từng phiên.
5. **So sánh mô hình.** Mở [So sánh mô hình](docs/report/screenshots/so_sanh.png). Chỉ ra 401.855 đích ban đầu và 358.653 đích sau lọc. Đọc GRU, LSTM, USAD cùng [sơ đồ](docs/report/diagrams/alignment.png). Mở [Thống kê ghép cặp](docs/report/screenshots/thong_ke.png) và giải thích vì sao khoảng chênh lệch Event F1 chứa 0.
6. **Tra cứu bản gốc.** Trong dashboard gốc, chọn [Model Comparison](docs/report/screenshots/dashboard_models.png), [Attack Explorer](docs/report/screenshots/dashboard_attacks.png) rồi [Error Analysis](docs/report/screenshots/dashboard_errors.png). Lọc theo phiên và mã sự kiện. Các trang này dùng kết quả lưu của hai baseline và GRU. Dùng trình xem CSV để xem thêm LSTM và USAD.

## Demo học nhanh độc lập

```bash
python demo/create_demo_run.py
python demo/show_event.py samples --run "RUN_DIR" --detail
python demo/show_event.py all --run "RUN_DIR" --detail
python demo/show_event.py timeline --run "RUN_DIR"
```

Thay RUN_DIR bằng đường dẫn mới ở dòng cuối của lệnh đầu. Demo dùng seed 42, giới hạn 10.000 hàng học, ba epoch và chỉ test1. Lần kiểm tra này phát hiện 5/5, Event F1 0,144928, trễ 18 giây tại test1_atk_02. Ngưỡng riêng 1,605896 khác benchmark. Thời gian và số đo của lượt mới có thể thay đổi. Không thay kết quả gốc bằng demo.

## Khi cần xử lý lỗi

- **Thiếu tệp hoặc sai SHA.** Kiểm nhánh, `release.sha256` và `git status`. Với dữ liệu, giữ bản lỗi riêng rồi tải lại từ nguồn HAI. Không sửa checksum.
- **Không có thư viện.** Kiểm tra `python -m pip check` và đúng Python của môi trường ảo. OpenCV và eTaPR chỉ cần cho phân tích mở rộng hoặc học USAD.
- **Thiếu ví dụ dự báo.** Chạy lại `python scripts/show_cases.py` tại gốc bằng đúng bản đã tải HAI rồi tải lại trang. Các cửa sổ trong `build/cases` chỉ dùng tại máy.
- **Cổng bận.** Dùng Ctrl+C trong terminal của chính phiên đang chạy hoặc chọn cổng trống và mở đúng địa chỉ tương ứng. Khi chụp tự động dùng đúng 8641 và 8642.
- **Chụp lại giao diện.** Nếu có Node.js và Chromium, cài tùy chọn `npm install --no-save --package-lock=false playwright-core`. Đặt biến môi trường `CHROME_BIN` trỏ đến trình duyệt. Khi cả hai ứng dụng đã mở, chạy `node scripts/screenshots.cjs`. Xem chín tệp trong `build/screenshots`. Tránh dùng ảnh có đường dẫn cá nhân.
