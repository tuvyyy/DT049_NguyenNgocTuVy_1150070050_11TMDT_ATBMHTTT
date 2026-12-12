# DT049 — Phát hiện sai số bất thường trên HAI 21.03 bằng GRU

Đề tài giữa kỳ dùng GRU để dự đoán mẫu tín hiệu tiếp theo, so sai số RMSE với
ngưỡng chọn trên dữ liệu bình thường và đối chiếu cảnh báo với nhãn HAI.
PyTorch cung cấp `nn.GRU`, `nn.MSELoss` và `torch.optim.Adam`; dự án xây dựng
quy trình dữ liệu, cửa sổ thời gian, huấn luyện, chọn ngưỡng và đánh giá trên HAI.

## Chạy từ bản clone mới trên Kali

### Cài môi trường và tải HAI

Benchmark gốc dùng Python 3.14.7 và PyTorch CPU. Tạo môi trường với Python 3.14
và cài các phiên bản trong `requirements-lock.txt`:

```bash
git clone --branch full-project https://github.com/tuvyyy/DT049_NguyenNgocTuVy_1150070050_11TMDT_ATBMHTTT.git DT049
cd DT049
python3.14 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
.venv/bin/python scripts/download_hai.py
```

Script tải tám CSV nén HAI 21.03 vào `data/source/hai_repo/hai-21.03/` từ
commit `2a814cebc9a66b06c9e5cd545e2d72e65d383737` và kiểm SHA-256 theo
`results/audit/hai_21_03_sha256.txt`. Chạy lại cùng lệnh sẽ tải các file thiếu
hoặc sai checksum. Dùng `.venv/bin/python scripts/download_hai.py --verify-only`
để kiểm tra dữ liệu đã tải khi ngoại tuyến.

### Đối chiếu benchmark đã lưu

```bash
.venv/bin/python -B DT049_replay_GRU_readonly.py --repo .
```

Script dùng CSV gốc và scaler đã đóng băng để chuẩn hóa dữ liệu trong bộ nhớ,
rồi suy luận với checkpoint GRU seed 42 trên `test1`–`test5`. Đối chiếu các
dòng `MATCH` với CSV trong `results/metrics/`. Kết quả tổng tham chiếu là
40/50 sự kiện, Event F1 0,188235, 2,822 cảnh báo giả/giờ bình thường và
độ trễ trung bình khoảng 29,1 giây. Thêm `--session test1` để thử riêng một phiên.

### Mã nguồn thực nghiệm cuối kỳ

- [Đối chứng LSTM](experiments/lstm_w30_h54/README.md) và [đối chứng USAD](experiments/usad_w30/README.md).
- `audit_final/` chứa mã kiểm toán dùng trong các thực nghiệm. `final_verification/tools/` chứa công cụ đối chiếu dữ liệu, ngưỡng và kết quả.
- Replay trả mã thoát khác 0 khi thiếu cấu hình, tệp benchmark không đọc được hoặc kết quả vượt sai số cho phép.

Kiểm thử mã nguồn sau khi cài môi trường theo lock file:

```bash
.venv/bin/python -B -m unittest discover -s final_verification/tests -p 'test_*.py'
.venv/bin/python -B -m unittest discover -s experiments/lstm_w30_h54/tests -p 'test_*.py'
.venv/bin/python -B -m unittest discover -s experiments/usad_w30/tests -p 'test_*.py'
```

Checkpoint, score archive và log của lượt thực nghiệm cuối kỳ được lưu trong các gói bằng chứng đi kèm. Khi cần chạy lại preflight của lượt đó, dùng một checkout riêng tại mốc đã kiểm toán `8f2e35f9bc4b8e1683cc2d7fdb3616ec90567eca` với tên nhánh cục bộ `full-project` và khôi phục hồ sơ gốc theo manifest.

### Tạo run demo và chạy Terminal

```bash
if DT049_RUN="$(.venv/bin/python -B demo/create_demo_run.py)"; then
    export DT049_RUN
    ./show samples
    ./show log
    ./show result
    ./show event
fi
```

Lệnh tạo run kiểm lại checksum, chuẩn hóa dữ liệu bằng scaler đã lưu và ghi
mảng `.npy` vào thư mục riêng `runs/gru/<id>/data/`. GRU học với seed 42,
tối đa 10.000 dòng mỗi phiên học/kiểm định và 3 epoch, rồi đánh giá trên
toàn bộ `test1`. Đường dẫn run mới được in ra để các lệnh `show` dùng đúng
checkpoint, ngưỡng và log. Mỗi bước ghi log trong cùng thư mục run.

## Demo terminal khoảng 60 giây

Trong thư mục repo trên Kali, với môi trường `.venv` và run đã chuẩn bị:

```bash
./show samples
./show log
./show result
./show event
```

| Lệnh | Thực sự làm gì? |
| --- | --- |
| `./show samples` | Nạp checkpoint của run, dự đoán lại 3 cửa sổ đầu tiên của train1, dài 30 mẫu và bước nhảy 5 mẫu. Hiện một tín hiệu có tên theo metadata và RMSE trên cả 79 tín hiệu; giá trị đã chuẩn hóa, không học lại. |
| `./show log` | Đọc `train.log`, đối chiếu lịch sử CSV/JSON và SHA-256 checkpoint; không học lại. |
| `./show result` | Đọc `evaluation.json`, đối chiếu checkpoint, ngưỡng, bảng sự kiện và bảng theo phiên; không chạy suy luận. |
| `./show event` | Nạp `gru.pt`, dùng 79 tín hiệu HAI để tính lại RMSE quanh `test1_atk_02`, rồi đối chiếu nhãn và kết quả đã lưu. Không chạy thời gian thực. |

`show` dùng `.venv/bin/python`. Run mẫu được chỉ định rõ trong launcher là
`runs/gru/20261018T114814_2e1846de`; không tự chọn run mới nhất hay đổi sang benchmark.
Nếu thiếu file hoặc các nguồn không khớp, lệnh dừng với thông báo lỗi.

Chọn một run khác bằng `--run`, hoặc đặt `DT049_RUN`. Các tùy chọn được chuyển
nguyên vẹn tới Python. Ví dụ sau cần thay `<id>` bằng tên thư mục thực tế:

```bash
./show event --run runs/gru/<id> --detail
```

`./show samples --run runs/gru/<id>` dùng train1 và giới hạn dòng trong manifest/cấu hình
của run được chọn. Lệnh cần `models/preprocessing/scaler_metadata.json`, cấu hình
`configs/primary_gru.yaml` và PyYAML để đọc bước nhảy huấn luyện. Các giá trị được
tính từ checkpoint và dữ liệu của run đang chọn.
Ba mẫu dùng cùng mô hình đã lưu, không minh họa ba lần cập nhật trọng số trong quá khứ.

`--detail` hiện thêm thông tin run/checkpoint; với lệnh đánh giá còn có metric,
ngưỡng, đỉnh RMSE và thông tin đối chiếu.
Lời thoại và checklist nằm trong [hướng dẫn giữa kỳ](docs/HUONG_DAN_GIUA_KY.md).

## Điều kiện để chạy

**Clone GitHub không cung cấp sẵn dữ liệu HAI hoặc run demo.** `.gitignore` loại
`data/source/`, `data/raw/`, `data/processed/`, `results/logs/` và `runs/gru/`.
Có thể tạo run mới theo các lệnh trên. Khi dùng lại run đã chạy trên Kali, cần
giữ cả dữ liệu mà `data_manifest.json` trỏ tới.

Nếu chưa có môi trường, tạo `.venv` và cài các phiên bản trong lock file:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
```

Nếu `.venv` đã chạy được thì giữ nguyên. Demo terminal cần NumPy, PyTorch và PyYAML;
các lệnh `./show` không mở Streamlit và không tự huấn luyện.

## Dữ liệu HAI 21.03

Nguồn công khai: [icsdataset/hai](https://github.com/icsdataset/hai), thư mục
[`hai-21.03`](https://github.com/icsdataset/hai/tree/master/hai-21.03).
Metadata dự án ghi checkout nguồn tại commit `2a814cebc9a66b06c9e5cd545e2d72e65d383737`.
Tải đúng phiên bản, giữ các file CSV nén gốc:

```text
data/source/hai_repo/hai-21.03/
  train1.csv.gz  train2.csv.gz  train3.csv.gz
  test1.csv.gz   test2.csv.gz   test3.csv.gz   test4.csv.gz   test5.csv.gz
data/processed/hai_21_03/
  train{1,2,3}_features.npy      train{1,2,3}_timestamps.npy
  final_test/test{1..5}_{features,timestamps,attack,attack_P1,attack_P2,attack_P3}.npy
```

Đây là ký hiệu gộp tên file. Features có dạng `(N, 79)`, `float32`; thời gian
liên tục từng giây. Nhãn `attack` không được đưa vào đầu vào GRU.
Scaler được học bằng train1+train2; train3 dùng kiểm định/chọn ngưỡng;
test1–test5 chỉ biến đổi bằng scaler đã lưu, không fit lại.

Mã chuẩn bị dữ liệu nằm ở `src/preprocess.py`, `src/preprocess_test.py` và
`demo/be/gru_runtime.py`. `preprocess.py` có ghi lại scaler, nên không chạy nó
chỉ để xem demo hoặc trên bộ artifact đang cần bảo toàn. Chuẩn bị dữ liệu từ
đầu là công việc riêng; tải CSV không tự tạo ra checkpoint hay run mẫu.

Một run cần có `settings.json`, `training.json`, `training_history.csv`,
`train.log`, `gru.pt`, `evaluation.json`, `per_session.csv`, `attack_events.csv`
và `data_manifest.json`. Manifest chứa đường dẫn `.npy` thực tế; nếu chuyển máy
phải chuẩn bị đúng các đường dẫn đó. Nếu có `scores_test1.npz`, script còn đối
chiếu RMSE tính lại với scores đã lưu; không dùng file này thay cho suy luận.

## Demo nhanh và benchmark là hai thí nghiệm khác nhau

| | Run demo mẫu | Benchmark chính thức |
| --- | --- | --- |
| Dữ liệu học/kiểm định | Tối đa 10.000 dòng mỗi phiên | Cấu hình nghiên cứu đã lưu |
| Huấn luyện | 3 epoch | Cấu hình trong `models/primary/gru_metadata.json` |
| Kiểm thử | test1 đầy đủ | test1–test5, 50 sự kiện |
| Checkpoint | `runs/gru/<id>/gru.pt` | `models/primary/gru_w30_seed42.pt` |
| Ngưỡng seed 42 | Khoảng 1.605896 trong run mẫu | Khoảng 1.058582 |
| Cảnh báo khớp nhãn | 5/5 trong run mẫu | 40/50 trong CSV chính thức |

Kết quả demo phụ thuộc vào run được chọn. Dùng `./show result --detail` để
xem Event F1 và cảnh báo giả ngoài số sự kiện khớp nhãn. Các chỉ số benchmark
nằm trong `results/metrics/final_test_summary.csv` và các CSV liên quan.

DT049 dùng GRU để dự báo tín hiệu HAI và đánh giá khả năng phát hiện bất thường
so với hai baseline Persistence và Ridge. Bài báo Kuchař & Fujdiak (2025)
là tài liệu nền về phát hiện bất thường trong công nghiệp. Bài báo đánh giá
phân loại bốn trạng thái trên một bộ dữ liệu robot riêng.

## Kiểm tra

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -B demo/check_product.py
```

Kiểm thử terminal dùng dữ liệu tổng hợp và trọng số kiểm thử để kiểm tra lỗi,
phép tính RMSE và tính chỉ đọc. Dùng lệnh đối chiếu benchmark ở trên để kiểm tra
checkpoint với dữ liệu HAI thật.

Dashboard vẫn khởi động bằng `bash demo/run_dashboard.sh` khi cần tra cứu;
không cần mở trong buổi demo terminal.
