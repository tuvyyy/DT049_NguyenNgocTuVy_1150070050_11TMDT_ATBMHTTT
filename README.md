# DT049 · Phát hiện bất thường trên HAI ICS Dataset

**Nguyễn Ngọc Tú Vy · MSSV 1150070050 · 11_ĐH_TMĐT**  
An toàn và bảo mật hệ thống thông tin

[Hướng dẫn demo](DEMO_GUIDE.md) · [Tài nguyên báo cáo](docs/report/README.md) · [Tra cứu theo tiêu đề](docs/report/asset_manifest.csv) · [Kết quả từng cấu hình](docs/report/tables/metrics.csv)

## Câu hỏi nghiên cứu

Khi một hệ thống điều khiển công nghiệp đang hoạt động, sai số dự báo của 79 tín hiệu có giúp phát hiện các khoảng bị tấn công không? DT049 đo số sự kiện phát hiện được, độ trễ và mức báo giả. Đối chứng gồm Persistence, Ridge, GRU, LSTM và USAD trên HAI 21.03.

Bài báo nền của Karel Kuchar và Radek Fujdiak (2025), [Analyzing anomalies in industrial networks](https://doi.org/10.1016/j.cose.2025.104395), nghiên cứu phân loại bốn trạng thái trên dữ liệu robot. DT049 kế thừa hướng phân tích chuỗi tín hiệu công nghiệp. Dữ liệu, nhiệm vụ và thước đo khác nhau nên không so trực tiếp độ chính xác.

## Cách đọc kết quả

| Họ mô hình | Event F1 gốc | Event F1 sau lọc trùng |
|---|---:|---:|
| Persistence | 0,08765 | 0,09756 |
| Ridge | 0,11667 | 0,12844 |
| GRU | 0,20147 ± 0,01965 | 0,21977 ± 0,02013 |
| LSTM | 0,19284 ± 0,01911 | 0,20964 ± 0,01561 |
| USAD | 0,71107 ± 0,00938 | 0,71107 ± 0,00938 |

Các mạng dùng trung bình ± độ lệch chuẩn mẫu của seed 42, 43, 44. **GRU42** phát hiện 40/50 sự kiện, Event F1 0,188235, 308 đợt báo giả trong 109,1411 giờ bình thường (2,822035 đợt/giờ), trễ trung bình 29,075 giây trên 40 sự kiện phát hiện. Một số bảng lịch sử làm tròn còn 2,822 và 29,07. [Theo phiên](docs/report/tables/per_session.csv) · [Theo sự kiện](docs/report/tables/events.csv) · [Theo họ](docs/report/tables/family.csv).

![So sánh theo cấu hình](docs/report/figures/so_sanh_11_cau_hinh.png)

### Kiến trúc và giới hạn

1. Đọc riêng từng phiên HAI lấy mẫu mỗi giây, kiểm SHA, lược đồ và thời gian. Dùng train1 và train2 để khớp StandardScaler và học mô hình. Giữ đúng thứ tự 79 tín hiệu, kể cả 22 tín hiệu gần hằng. Nhãn dùng cho đánh giá.
2. Dùng train3 để chọn checkpoint và tính phân vị 99,9% riêng. Giữ nguyên các quyết định khi chấm test1–5. GRU và LSTM dự báo giá trị tại t từ 30 mẫu trước, rồi tính RMSE trên 79 tín hiệu chuẩn hóa. USAD tái tạo cửa sổ kết thúc tại t. Điểm cao của USAD cần được diễn giải theo khác biệt thông tin đầu vào này.
3. Dùng điều kiện điểm lớn hơn ngưỡng. Gom điểm liên tiếp thành đợt theo phiên, ghép theo thời gian một đối một với sự kiện giao nhau. Tách đợt báo giả trong thời gian bình thường để tính FA/h. Số báo động dư theo quy tắc ghép và số đợt báo giả theo giờ có thể khác nhau.
4. Có 401.855 đích và 50 sự kiện. [Trùng dữ liệu](docs/report/tables/overlap.csv) gồm 43.202 hàng cùng thời gian và 79 giá trị với train, trong đó 43.172 hàng là đích. Loại tất cả cửa sổ chạm hàng trùng trên đoạn t−30 đến t. Không nối qua khoảng bị loại. Còn 358.653 đích và 50 sự kiện. Đây là phân tích độ nhạy với ngưỡng gốc.
5. [Bootstrap ghép cặp](docs/report/statistics/paired_session_bootstrap_3125.csv) dùng 3.125 mẫu có thứ tự của năm phiên. Hiệu Event F1 LSTM trừ GRU là −0,008625, khoảng 95% [−0,019172, +0,007177]. Ba p McNemar sau [Holm](docs/report/statistics/mcnemar_exact_holm.csv) đều bằng 1. Số phiên ít, seed không phải các phiên độc lập. Chưa đánh giá trên dây chuyền khác.

![Căn chỉnh các mô hình](docs/report/diagrams/alignment.png)

## Lấy mã và xác định phiên bản

```bash
git clone -c core.autocrlf=false --branch full-project --single-branch https://github.com/tuvyyy/DT049_NguyenNgocTuVy_1150070050_11TMDT_ATBMHTTT.git DT049
cd DT049
git branch --show-current
git rev-parse HEAD
```

- `main` phục vụ demo giữa kỳ, ở `5305d5b7c5f19aa9b42283d95ef1d8af63423013` khi kiểm tra ngày 20/12/2026.
- `8f2e35f9bc4b8e1683cc2d7fdb3616ec90567eca` là commit nền ghi trong cấu hình và hồ sơ cũ.
- `full-project` đã kiểm ở `6de77e50cba8aa392e30df486faa2c8ca82639a4`. Bản tại SHA này có mã cuối kỳ và GRU nhưng còn thiếu đầu ra đối chứng. Hướng dẫn dưới đây dùng bản bổ sung có `release.sha256` và `docs/report/asset_manifest.csv`. Nếu thiếu hai tệp, kiểm tra nhánh và phiên bản đã được chủ repo công bố. Không dùng SHA cũ làm mã định danh của bản bổ sung.

### Cấu trúc

| Nơi tra cứu | Nội dung |
|---|---|
| [src](src) và [configs](configs) | Tiền xử lý, dự báo, học và đánh giá |
| [models](models) và [results](results) | Scaler, Ridge, GRU, ngưỡng và kết quả lưu |
| [audit_final](audit_final) | Điểm số, thời gian và nhãn của hai baseline và ba GRU |
| [LSTM](experiments/lstm_w30_h54/README.md) và [USAD](experiments/usad_w30/README.md) | Mã, cấu hình, checkpoint, lịch sử và dự đoán gốc |
| [final_verification](final_verification) | Mã đối chiếu và bảng tham chiếu |
| [scripts](scripts) và [demo](demo) | Lệnh tái lập và giao diện |
| [docs/report](docs/report) | Hình, sơ đồ, bảng, lịch sử và ảnh chụp |
| `build/` và `runs/gru/` | Kết quả sinh tại chỗ, loại khỏi Git |

## Cài đặt

Đã kiểm trên Windows 11 x64, Python 3.14.10, PyTorch 2.14.0+cpu, RAM 15,7 GiB. Dùng Git, Python 3.14 64 bit có venv và pip, CPU và ổ đĩa còn vài GB cho thư viện cùng mảng trung gian. Không cần GPU. Chạy từ gốc dự án. Chỉ nạp mô hình joblib và PyTorch từ bản đã xác minh nguồn gốc. Kiểm SHA phát hiện thay đổi tệp, không xác thực danh tính nhà phát hành.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
$env:PYTHONUTF8 = "1"
$P = ".\.venv\Scripts\python.exe"
& $P -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
& $P scripts/verify_package.py --lock
& $P scripts/download_hai.py
& $P scripts/download_hai.py --verify-only
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\check.ps1
```

Trong các lệnh tiếp theo, dùng `& $P` thay cho `python` trong cùng cửa sổ PowerShell hoặc kích hoạt môi trường ảo.

### Linux và Kali

Cần có Python 3.14 cùng mô-đun venv và gói CPU tương thích. Đây là hướng dẫn cho Bash. Kiểm tra lần này dùng Git Bash trên Windows, chưa chạy trên Kali thực.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
python scripts/verify_package.py --lock
python scripts/download_hai.py
python scripts/download_hai.py --verify-only
bash scripts/check.sh
```

### Dữ liệu HAI 21.03

Trình tải lấy [HAI 21.03 từ phiên bản đã cố định](https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai-21.03). [Danh sách SHA-256](results/audit/hai_21_03_sha256.txt) áp dụng cho tám tệp `train1.csv.gz` đến `train3.csv.gz` và `test1.csv.gz` đến `test5.csv.gz` trong `data/source/hai_repo/hai-21.03/`. Nếu mạng bị chặn, tải đúng tám tệp từ liên kết trên, giữ dạng nén và kiểm tra lại. Không đưa dữ liệu thô hoặc `build/` lên Git.

## Chạy chương trình

Đọc [luồng demo và cách xử lý lỗi](DEMO_GUIDE.md). Có thể mở ngay công cụ xem CSV sau khi cài thư viện. Để xem ca dự báo cần chạy `show_cases.py` sau khi tải HAI. Chạy từng giao diện ở terminal riêng, dừng bằng Ctrl+C.

```bash
python scripts/show_cases.py
python -m streamlit run demo/report.py --server.address 127.0.0.1 --server.port 8642 --browser.gatherUsageStats false
python -m streamlit run demo/app.py --server.address 127.0.0.1 --server.port 8641 --browser.gatherUsageStats false
```

### Tạo run demo và chạy terminal

Demo nhanh học ba epoch trên tập con, chỉ đánh giá test1. Lấy đường dẫn run ở dòng cuối thay cho RUN_DIR.

```bash
python demo/create_demo_run.py
python demo/show_event.py all --run "RUN_DIR" --detail
```

### Kiểm thử và replay benchmark gốc

```bash
python scripts/tests.py
python demo/check_product.py
python DT049_replay_GRU_readonly.py --repo .
python final_verification/tools/replay_cli_check.py
python scripts/check_data.py
python scripts/replay_models.py
```

Mong đợi 33 + 8 + 5 + 9 kiểm thử, sáu tình huống CLI gồm năm lỗi chủ động trong bản sao tạm, GRU42 khớp đủ năm phiên. CLI ghi trạng thái tại `final_verification/evidence/replay_cli_status.json`. `check_data.py` tạo đầu vào trong `build/scratch`. `replay_models.py` suy luận chín checkpoint của ba mạng ở batch 512 và so cảnh báo với điểm gốc. Muốn đo ba lượt, đặt `DT049_TIMING=1` trước lệnh, với PowerShell dùng `$env:DT049_TIMING="1"`. Xem `build/cpu.csv`. Tốc độ và bộ nhớ phụ thuộc máy.

### Tính lại 11 cấu hình và thống kê

Dùng thêm OpenCV headless và [eTaPR](https://github.com/wshw4ng/eTaPR/tree/af9e7aed35cfd160cbe0d04c8ec4c102502cb677) ngoài lock chính. Dùng Git có hỗ trợ `clone --revision`. Sau `check_data.py`, chạy một lần từ gốc.

```bash
python -m pip install --no-deps opencv-python-headless==4.13.0.92
git clone --revision=af9e7aed35cfd160cbe0d04c8ec4c102502cb677 https://github.com/wshw4ng/eTaPR.git ../eTaPR
python scripts/recalculate.py --etapr ../eTaPR
```

Lệnh đọc điểm lưu, kiểm tra thời gian, nhãn, Q99,9 và mặt nạ. Đầu ra gồm 22 dòng chỉ số, 550 kết quả sự kiện ở kịch bản gốc, bảng theo phiên, phân tích lọc trùng và thống kê trong `build/tables`. Các chỉ số gồm AP, AUROC, FPR theo điểm, eTaPR và giây báo giả trên giờ bình thường. Khi so lịch sử, ô trống ghi NOT RUN. Xem thêm [bảng tổng hợp](docs/report/README.md).

### Tái tạo hình và chạy học bổ sung

```bash
python scripts/plot_report.py
python scripts/plot_original.py
python scripts/new_run.py lstm
python scripts/new_run.py usad --etapr ../eTaPR
python scripts/new_run.py gru
```

Lệnh vẽ đầu dùng bảng và lịch sử sẵn có. Lệnh thứ hai cần HAI. `recalculate.py` sinh thêm `paired_forest.png`. Ba lệnh cuối kiểm tra điều kiện trước khi học. Muốn thực sự học, thêm `--train` vào cuối lệnh của từng họ. USAD yêu cầu các CPU logic 0, 2, 4, 6 theo cấu hình gốc. LSTM và GRU sinh checkpoint mới, LSTM hiệu chuẩn trên train3. USAD chạy trong bản sao riêng và đánh giá sau khi khóa cả ba seed. Kết quả nằm dưới `build/NEW_RUN_*`. Đã kiểm tra điều kiện và chạy lại suy luận từ checkpoint, chưa chạy một vòng huấn luyện đầy đủ qua các lệnh mới này.

Các đường học GRU có nhãn **NEW_RUN** đến từ lượt học bổ sung của đợt kiểm chứng trước. Lịch sử từng epoch của GRU gốc chưa tìm thấy. Các tệp lịch sử LSTM và USAD là bản gốc. Các chỉ mục lịch sử có thể nhắc tới log nội bộ và tệp phục hồi không cần cho replay. Dùng [manifest bản này](release.sha256) để kiểm gói.

## Nguồn và quyền sử dụng

- HAI do nhóm HAI tại National Security Research Institute công bố. Xem [nguồn, trích dẫn và giấy phép](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/README.md#license). Dữ liệu phái sinh từ HAI trong dự án giữ [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). DT049 chọn phiên và tín hiệu, chuẩn hóa, căn chỉnh thời gian và nhãn, tính điểm, thống kê và vẽ lại. Không phân phối tám bản ghi thô.
- [USAD, Audibert và cộng sự, 2020](https://doi.org/10.1145/3394486.3403392) là cơ sở mô hình tái tạo. Thư viện và tài liệu tham khảo giữ giấy phép tương ứng. Các bảng khảo sát là phần tổng hợp của sinh viên. Không kèm PDF bài báo. Liên hệ chủ repo về quyền tái sử dụng mã, ảnh và checkpoint của sinh viên khi chưa có giấy phép riêng.
