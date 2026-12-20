# Tài nguyên báo cáo DT049

[Danh mục và SHA-256](asset_manifest.csv) · [Khóa nội dung DOCX](original_index.csv) · [Quy trình tái lập](../../README.md) · [Demo](../../DEMO_GUIDE.md)

Tra theo tiêu đề và nội dung. Cột `repository_path` và `generation_script` tính từ gốc dự án. `source_file` ghi xuất xứ, có thể là hồ sơ kiểm chứng nội bộ. Tất cả tệp đích có trong bản này. PASS xác nhận đối chiếu bản sao hoặc đầu ra, không chứng nhận nội dung khảo sát học thuật hay một DOCX mới hơn.

## Chọn tài nguyên

| Nhóm | Phạm vi |
|---|---|
| [Hình gốc](figures/original) và [bảng gốc](tables/original) | 12 PNG lấy nguyên byte và 26 bảng CSV có tiêu đề trong bản DOCX được đối chiếu. Bảng lưu nội dung ô theo thứ tự, không giữ định dạng gộp ô. Không đưa bìa, huy hiệu hoặc PDF vào bộ minh họa. |
| [Hình bổ sung](figures) | [MSE](figures/NEW_RUN_train_mse.png), [RMSE](figures/NEW_RUN_val_rmse.png), [USAD](figures/usad_validation.png), [11 cấu hình](figures/so_sanh_11_cau_hinh.png), [khoảng 95%](figures/paired_forest.png). Phân biệt bản vẽ mới với ảnh cùng tên trong original. |
| [Sơ đồ](diagrams) | [PNG](diagrams/alignment.png) và [SVG](diagrams/alignment.svg) kèm [mã vẽ](../../scripts/plot_report.py) |
| [Bảng tính lại](tables) | [Điểm](tables/metrics.csv), [họ](tables/family.csv), [ngưỡng](tables/thresholds.csv), [trùng](tables/overlap.csv), [sự kiện](tables/events.csv), [CPU](tables/cpu.csv) và [27 lượt đo](tables/cpu_trials.csv) |
| [Lịch sử](training) | GRU NEW_RUN 42–44 và [đối chiếu](training/comparison.csv), lịch sử gốc LSTM và USAD. Không có lịch sử GRU gốc từng epoch. |
| [Thống kê](statistics) | Bootstrap 5⁵ theo phiên, bỏ một phiên, McNemar exact và Holm |
| [Ảnh thực](screenshots) | Ba ảnh dashboard và sáu ảnh công cụ đọc CSV từ Chromium trên localhost |

## Tái tạo

Chạy từ gốc theo thứ tự trong [README](../../README.md). Dùng `python scripts/verify_package.py` để kiểm cả danh mục. `plot_report.py` vẽ từ CSV và lịch sử. `plot_original.py` đọc HAI và điểm lưu để dựng hình dữ liệu, huấn luyện, sự kiện gần ngưỡng và residual. `check_data.py` rồi `recalculate.py` tái tạo bảng, bootstrap, Holm và biểu đồ khoảng. Tệp mới ở `build/`. Phiên bản thư viện, font và thời điểm xuất SVG có thể làm thay đổi SHA khi vẽ. Bảng đối chiếu lịch sử và thời gian đo được lưu như bằng chứng tĩnh.

Nếu có quyền truy cập bản `DT049_BAO_CAO_CUOI_KY_FINAL.docx` mã SHA-256 `126fc850952baf4db35a225c61c5b051300d55298097ef575c5a9710208ee2f3`, dùng `python scripts/extract_report.py "đường_dẫn_docx"` để xuất lại vào `build/original`. File DOCX không cần thiết cho việc đọc và kiểm tra các tài nguyên đã lưu. Khóa ảnh dùng SHA byte gốc, khóa bảng dùng SHA chuỗi ô UTF-8 ghép bằng ` | ` giữa ô và ` / ` giữa hàng. SHA của CSV phân phối được ghi riêng. Bản bốn phụ lục chưa được đối chiếu.

Nguồn HAI, thay đổi và điều kiện chia sẻ được ghi tại [README dự án](../../README.md).
