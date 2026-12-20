> **Tài liệu lịch sử.** Để kiểm tra bản cuối kỳ, dùng [README hiện hành](../README.md). Một số lệnh bên dưới yêu cầu commit, nhật ký, thư mục làm việc hoặc môi trường cũ. Không chạy lệnh huấn luyện vào thư mục đã đóng băng. Các báo cáo liên kết là trích yếu công khai.

# Giữa kỳ: demo terminal một sự kiện GRU

## Chuẩn bị trước giờ bảo vệ

- Vào đúng thư mục repo trên Kali, kiểm tra `.venv/bin/python` và `show` có sẵn.
  Launcher dùng đúng Python của `.venv`, không phụ thuộc lệnh `python` toàn hệ thống.
- Giữ run `runs/gru/20261018T114814_2e1846de` đã tạo trước đó. Dữ liệu, log cục bộ
  và `runs/gru/` bị `.gitignore` loại khỏi Git; clone mới không có đủ bộ demo.
- Nếu dùng run khác, truyền `--run` sau tên lệnh, hoặc đặt biến `DT049_RUN`.
  Không tự chọn run mới nhất vì có thể là lần thử hoặc chưa đánh giá.
- Dữ liệu `.npy` phải tồn tại đúng đường dẫn trong `data_manifest.json`.
  Nguồn tải và cấu trúc thư mục được mô tả trong [README](../README.md#dữ-liệu-hai-2103).
- Phóng to terminal, chọn font khoảng 20–24 và chạy thử cả ba lệnh trước.
  Gặp `DỪNG` thì xử lý lỗi dữ liệu/artifact; không chạy train để che lỗi.
- Nếu cần một bản dự phòng mới, chạy `./show all --detail > demo_gru_local.txt`
  và đọc kiểm tra sau khi lệnh thành công. File đó là output lưu, không phải
  bằng chứng đang thực thi lại khi mở nó sau này.

## Đúng ba lệnh trình diễn

```bash
./show log
./show result
./show event
```

| Lệnh | Đọc hoặc tính gì? | Không nên nói |
| --- | --- | --- |
| `log` | Trích log huấn luyện thật đã lưu, kiểm tra CSV/JSON và hash checkpoint. | “Em đang train.” |
| `result` | Đọc kết quả kiểm thử đã lưu, đối chiếu các bảng và checkpoint. | “Em vừa chạy lại toàn bộ test1.” |
| `event` | Nạp trọng số GRU, tính lại dự báo/RMSE quanh một sự kiện, đối chiếu nhãn HAI. | “Hệ thống đang giám sát ICS trực tiếp.” |

Mặc định là `test1_atk_02`. Dùng `./show event --detail` khi được hỏi về ngưỡng,
đỉnh RMSE, giờ kết thúc và việc đối chiếu. Dùng `./show result --detail` để xem
Event F1, Normal FA/h, Median Delay. Đây vẫn là các số đọc từ artifact.
`./show timeline` là biểu đồ chữ tùy chọn, không nằm trong ba bước chính.

## Lời thoại khoảng 45–60 giây

Lời thoại minh họa run nhanh seed 42 trên `test1`. Khi bảo vệ, đọc các con số
từ output thực tế của run đã chọn.

**Sau `./show log` (khoảng 15 giây):**

“Đây là log huấn luyện em đã lưu trước buổi báo cáo, không phải đang train lại.
Lần chạy nhanh dùng ba epoch; loss từ khoảng 0,499 giảm còn 0,207 và đã lưu checkpoint.”

**Sau `./show result` (khoảng 10–15 giây):**

“Đây là kết quả kiểm thử đã lưu trên test1 đầy đủ: cảnh báo khớp 5/5 sự kiện nhãn.
Lần chạy nhanh này khác benchmark 40/50 trên năm phiên ở slide, nên số liệu khác nhau.”

**Sau `./show event` (khoảng 20–25 giây):**

“Ở bước này em nạp checkpoint và tính lại sai số dự đoán cho một sự kiện.
Nhãn bắt đầu lúc 17:28:11; cảnh báo đầu trong vùng nhãn là 17:28:29, trễ 18 giây.
GRU chỉ nhìn tín hiệu; nhãn tấn công chỉ dùng đối chiếu. Đây là sai số bất thường
trùng nhãn HAI, chưa kết luận nguyên nhân vật lý.”

Khi mở chi tiết, mốc kết thúc theo nhãn là 17:29:48. Ba mốc cần phân biệt:
**17:28:11 → 17:28:29 → 17:29:48**. Không suy ra nguyên nhân vật lý chỉ từ việc
sai số tăng hoặc giảm; nếu chưa kiểm chứng thì nói chưa kết luận.

## Nắm code đủ để giải thích

| File | Ý chính |
| --- | --- |
| `src/gru_model.py` | Dùng `torch.nn.GRU` và `Linear`: nhận 30 mẫu × 79 tín hiệu, dự đoán mẫu tiếp theo. |
| `src/gru_dataset.py` | Cắt cửa sổ trong từng phiên, không ghép qua ranh giới hai file. |
| `src/train_gru.py` | Dùng `torch.nn.MSELoss` và `torch.optim.Adam`; lưu checkpoint tốt nhất theo validation. |
| `demo/show_event.py` | Đọc artifact hoặc suy luận một sự kiện, không gọi hàm train và không ghi file kết quả. |
| `src/gru_inference.py` | Tính RMSE cho demo và benchmark bằng cùng một hàm. |
| `src/evaluate_final_test.py` | Áp dụng ngưỡng và ghép sự kiện để tính các chỉ số benchmark. |

PyTorch cung cấp các khối GRU, loss và optimizer; phần của dự án là ứng dụng
chúng vào quy trình HAI: tiền xử lý, cửa sổ, lựa chọn ngưỡng và đánh giá.
Train1+train2 dùng học; train3 kiểm định/chọn ngưỡng; test1–test5 dùng đánh giá.
Scaler chỉ fit trên train1+train2. Nhãn `attack` không nằm trong 79 đầu vào GRU.

`event` tính lại một khoảng dữ liệu, không thay thế việc đánh giá toàn phiên.
Kết quả ghép 1–1 đã lưu phải phù hợp với suy luận. Nếu có điểm vượt ngưỡng nhưng
CSV không ghi sự kiện khớp, script dừng để kiểm tra quy tắc ghép trên toàn phiên,
không tự chuyển trạng thái hoặc sửa metric.

## Khi được hỏi thêm

- `./show seeds`: in ba seed từ `results/metrics/final_test_summary.csv`.
- `./show benchmark-log`: đọc 12 dòng cuối `results/logs/train_gru.log` nếu file
  còn trên máy. Thiếu file thì báo thiếu, không tạo log thay thế.
- `./show benchmark-threshold`: đọc ngưỡng benchmark seed 42, khoảng 1.058582.
  Không dùng ngưỡng này thay cho khoảng 1.605896 của run demo mẫu.
- **5/5 có phải chính xác 100%?** Không. Vẫn có cảnh báo không khớp nhãn;
  xem Event F1 và Normal FA/h bằng chế độ chi tiết.
- **GRU liên hệ gì với bài báo tham chiếu?** DT049 phát triển biến thể dự báo
  tín hiệu trên HAI 21.03. Bài báo Kuchař & Fujdiak (2025) đánh giá phân loại
  bốn trạng thái trên một bộ dữ liệu robot riêng.

## Kiểm tra trước buổi demo

Tạo run mới theo [README](../README.md#tạo-run-demo-và-chạy-terminal) nếu máy
Kali chưa có run. Chạy thử ba lệnh với `--detail` để đối chiếu ngưỡng, RMSE
và thời gian trên HAI trước giờ bảo vệ.
