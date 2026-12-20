> **Tài liệu lịch sử.** Để kiểm tra bản cuối kỳ, dùng [README hiện hành](../README.md). Một số lệnh bên dưới yêu cầu commit, nhật ký, thư mục làm việc hoặc môi trường cũ. Không chạy lệnh huấn luyện vào thư mục đã đóng băng. Các báo cáo liên kết là trích yếu công khai.

# Tái lập hồ sơ kiểm chứng

Mốc repo `full-project` là `8f2e35f9bc4b8e1683cc2d7fdb3616ec90567eca`. Giải nén gói bằng chứng theo các thư mục gốc ở một checkout riêng của mốc đó. Hai tệp Python sửa kỹ thuật nằm ở vị trí trong repo. Archive kèm score, checkpoint, calibration, test và config dùng để chạy kiểm chứng. Hai hồ sơ gốc `audit_final/` và `experiments/lstm_w30_h54/` đã được khóa trước đợt này. Muốn tái kiểm toàn bộ 284 SHA gốc, dùng bản nguyên vẹn của cả hai hồ sơ đã bàn giao và tải tám tệp HAI theo manifest.

Chạy bằng Python 3.14 với thư viện từ `requirements-lock.txt` và bản CPU PyTorch. Đợt này dùng Windows 11, Python 3.14.10, Torch 2.14.0+cpu, NumPy 2.5.3, pandas 3.0.6. Đặt `PYTHONHASHSEED` trước khi Python khởi động, ví dụ PowerShell `$env:PYTHONHASHSEED='42'` hoặc Bash `export PYTHONHASHSEED=42`. Lệnh huấn luyện lịch sử có hàm gán biến này sau khi khởi động, vì vậy không chứng minh cùng Python hash seed. USAD dùng tiến trình riêng cho từng seed và thiết lập random, NumPy, PyTorch cùng `warn_only=True`. [Môi trường và calibration](evidence/calibration_environment.json)

## Tải và xem lại bằng chứng

```sh
python -B scripts/download_hai.py
python -B scripts/download_hai.py --verify-only
python -B DT049_replay_GRU_readonly.py --repo .
python -B final_verification/tools/replay_cli_check.py
python -B final_verification/tools/overlap.py
python -B final_verification/tools/overlap.py --require-independent
```

Lệnh overlap cuối phải trả 2 trên split hiện tại. `overlap.py --left <train files> --right <test files> --require-independent` dùng cột `time`, các cột nhãn HAI 21.03 và kiểm đầy đủ schema trước khi so các dòng khác tập. Traceback thực nghiệm của Word, Windows và HAI mới dùng tên nội bộ `$WORKTREE`, `$TEMP`, `$USERPROFILE` để đưa hồ sơ dự án ra máy khác.

### Tính lại chỉ số và hình

Clone [eTaPR của tác giả](https://github.com/wshw4ng/eTaPR) và checkout `af9e7aed35cfd160cbe0d04c8ec4c102502cb677` tại thư mục do người chạy chọn. OpenCV của lượt audit là `opencv-python-headless==4.13.0.92`, cùng môi trường hoặc cung cấp `--dependencies` trỏ vào thư mục thư viện riêng. Các phép tính chính giữ chia phiên và alarm gốc.

```sh
python -B final_verification/tools/score_analysis.py --etapr path/to/etapr
python -B final_verification/tools/data_figures.py
python -B final_verification/tools/feature_profiles.py
python -B final_verification/tools/residuals.py
python -B final_verification/tools/check_results.py
```

`measure_cpu.py calibrate` nạp checkpoint GRU, tính RMSE W=30 stride 1 trên train3 và kiểm lại cả sáu ngưỡng. `measure_cpu.py measure` chạy tám cấu hình ba lần, với tiến trình riêng cho từng cấu hình, warm-up, batch 512 và single 128 mục tiêu test1. Hai lệnh có `--cores` để dùng nếu cần trên máy có sơ đồ CPU khác. Affinity đo gốc chọn `0,2,4,6` theo topology máy Windows ở đợt kiểm chứng. Tái đo chi phí nên dùng thư mục output riêng hoặc checkout riêng để giữ số đo đã công bố.

```sh
python -B final_verification/tools/measure_cpu.py calibrate
python -B final_verification/tools/measure_cpu.py measure
python -B final_verification/tools/read_word.py path/to/DT049_BaoCao_CuoiKy_NguyenNgocTuVy_CAP_NHAT_LSTM.docx
python -B final_verification/tools/independent_hai.py
python -B final_verification/tools/literature_metadata.py
```

### Kiểm thử và demo

```sh
python -B -m unittest discover -s tests -p 'test_*.py' -v
python -B -m unittest discover -s experiments/lstm_w30_h54/tests -p 'test_*.py' -v
python -B -m unittest discover -s final_verification/tests -p 'test_*.py' -v
python -B -m unittest discover -s experiments/usad_w30/tests -p 'test_*.py' -v
```

Trên Windows với Git Bash, `python -B final_verification/tools/windows_product.py` tạo Git archive của HEAD, dùng dữ liệu kiểm SHA, chạy kiểm tra sản phẩm, demo, bốn lệnh `show` và Streamlit health trong staging. Dùng `--check-only` để chạy riêng kiểm tra sản phẩm. Script [verify_kali.sh](tools/verify_kali.sh) có điều kiện hệ điều hành Kali và chạy khóa HEAD. Lượt kiểm chứng hiện tại chạy Windows/Git Bash, và chỉ kiểm cú pháp script Kali. [QA](evidence/QA_SUMMARY.md)

### USAD và kiểm hash

```sh
python -B experiments/usad_w30/run_usad.py --run-id run-moi --etapr path/to/etapr
python -B final_verification/tools/common.py --after
```

`run-moi` phải là ID chưa tồn tại. Run đã công bố là `dt049-final-01`. Chỉ tính điểm trên test sau khi cả ba train3 quantile đã khóa và các checkpoint khớp SHA. `common.py --after` yêu cầu các hồ sơ gốc đầy đủ để so danh sách trước/sau. Nội dung trong ZIP được kiểm theo `ZIP_MANIFEST.csv`. Tệp `DT049_ZIP_VERIFICATION.json` ở cạnh các gói ghi SHA-256 của từng ZIP, số entry và kết quả giải nén kiểm lại. [Hồ sơ USAD](../experiments/usad_w30/README.md)
