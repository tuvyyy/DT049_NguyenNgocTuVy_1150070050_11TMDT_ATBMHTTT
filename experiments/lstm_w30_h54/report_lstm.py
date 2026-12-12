"""Build comparison figures and the report directly from completed LSTM artifacts."""

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_lstm import main as compare
from experiment_inputs import HERE, digest, json_read, write_rows

SEED_COLORS = {42: "#2e7197", 43: "#317a66", 44: "#b16b36"}
FAMILY_COLORS = {"persistence": "#798595", "ridge": "#a2624f", "gru": "#396994", "lstm": "#207d6a"}


def save(fig, out, name):
    directory = out / "figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(out, comparison, training, thresholds):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for row in training.itertuples(index=False):
        history = pd.read_csv(out / "history" / f"seed{row.seed}_history.csv")
        for ax, col in zip(axes, ["train_mse", "val_mean_rmse_s5"]):
            color = SEED_COLORS[row.seed]
            ax.plot(history.epoch, history[col], label=f"Seed {row.seed}", color=color, linewidth=1.4)
            ax.scatter(row.best_epoch, history.loc[history.epoch.eq(row.best_epoch), col],
                       color=color, edgecolor="white", linewidth=.6, zorder=3)
            ax.set(xlabel="Epoch")
            ax.grid(alpha=.24)
    axes[0].set(title="Training", ylabel="MSE")
    axes[1].set(title="Validation · train3, stride 5", ylabel="Mean RMSE")
    axes[1].legend(frameon=False)
    fig.suptitle("One-step LSTM learning curves · circles mark selected epochs")
    fig.tight_layout()
    save(fig, out, "training_curves")

    fig, ax = plt.subplots(figsize=(8.5, 4.7))
    for row in thresholds.itertuples(index=False):
        values = np.sort(np.load(out / row.score_path, allow_pickle=False))
        probabilities = np.arange(1, len(values) + 1) / len(values)
        tail = probabilities >= .95
        ax.plot(values[tail], probabilities[tail] * 100, color=SEED_COLORS[row.seed],
                linewidth=1.4, label=f"Seed {row.seed} · Q99.9 {row.threshold:.4f}")
        ax.scatter(row.threshold, 99.9, color=SEED_COLORS[row.seed], s=24, zorder=4)
    ax.axhline(99.9, color="#444444", linestyle="--", linewidth=.7)
    ax.set(xlabel="RMSE", ylabel="Empirical percentile", ylim=(95, 100.15),
           title="Normal validation score distribution · train3, stride 1")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    save(fig, out, "threshold_distribution")

    names = ["Pers.", "Ridge", "GRU 42", "GRU 43", "GRU 44", "LSTM 42", "LSTM 43", "LSTM 44"]
    for filename, metric, title, ylabel in [
        ("event_f1_comparison", "event_f1", "Event F1", "Event F1"),
        ("recall_comparison", "event_recall", "Event recall", "Recall"),
        ("fa_per_hour_comparison", "normal_fa_events_per_hour", "Normal false alarms", "Events per normal hour"),
        ("delay_comparison", "delay_mean_sec", "Detection delay on each model's matched events", "Mean seconds"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        bars = ax.bar(names, comparison[metric], color=[FAMILY_COLORS[name] for name in comparison.family])
        ax.bar_label(bars, fmt="%.3f" if metric in ["event_f1", "event_recall"] else "%.2f", padding=3, fontsize=8)
        ax.set(title=title, ylabel=ylabel)
        ax.set_xticks(range(len(names)), names, rotation=16, ha="right")
        ax.margins(y=.16)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.24)
        fig.tight_layout()
        save(fig, out, filename)


def vi(value, digits=3):
    if pd.isna(value):
        return "—"
    if digits == 0:
        return f"{float(value):,.0f}".replace(",", ".")
    return f"{float(value):,.{digits}f}".translate(str.maketrans({",": ".", ".": ","}))


def table(headers, values):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in values]])


def test_table(out):
    checks = []
    for label, name in [("LSTM và smoke fixture", "lstm_tests.log"), ("Bộ cũ lần đầu", "legacy_tests.log"),
                        ("Bộ cũ chạy lại", "legacy_tests_retry.log"), ("Bộ cũ lần ba", "legacy_tests_retry3.log")]:
        path = out / "evidence" / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8-sig")
        found = re.findall(r"Ran (\d+) tests?", text)
        if not found:
            continue
        problems = {key: int(value) for key, value in re.findall(r"(failures|errors|skipped)=(\d+)", text)}
        checks.append((label, int(found[-1])-sum(problems.values()), problems.get("failures", 0),
                       problems.get("errors", 0), problems.get("skipped", 0), f"[Log](evidence/{name})"))
    return table(["Bộ kiểm thử", "Đạt", "Fail", "Error", "Skip", "Bằng chứng"], checks)


def report(out, comparison, stability, paired, intervals, training, thresholds):
    lstm = comparison.loc[comparison.family.eq("lstm")]
    gru = comparison.loc[comparison.family.eq("gru")]
    env = json_read(out / "evidence/environment.json")
    execution = json_read(out / "evidence/evaluation.json")
    fit = training.merge(thresholds[["seed", "threshold", "calibration_seconds"]], on="seed", validate="one_to_one")
    costs = pd.read_csv(out / "tables/inference_cost.csv")
    costs = costs.loc[costs.session.eq("all")].set_index("seed")
    overlap = pd.read_csv(out / "tables/overlap_sensitivity.csv")
    excluded = pd.read_csv(out / "tables/overlap_window_coverage.csv").windows_excluded.sum()
    prep_dev = pd.read_csv(out / "tables/preprocessing_development.csv").seconds.sum()
    prep_test = pd.read_csv(out / "tables/preprocessing_test.csv").seconds.sum()
    f1, fa, misses = "event_f1", "normal_fa_events_per_hour", "fn_missed"
    def change(before, after):
        if after > before:
            return "tăng"
        if after < before:
            return "giảm"
        return "giữ nguyên"

    def directions(field):
        return change(gru[field].mean(), lstm[field].mean())
    benchmark = table(["Mô hình", "Tham số", "Q99.9", "TP / 50", "FP event", "FN", "Precision", "Recall",
                       "Event F1", "FA/h", "Point FPR", "AP", "Delay TB (s)"], [
        [row.model_id, vi(row.parameters, 0), vi(row.operating_threshold, 6), f"{row.tp_detected}/50", row.event_level_fp,
         row.fn_missed, vi(row.event_precision, 5), vi(row.event_recall, 3), vi(row.event_f1, 5),
         vi(row.normal_fa_events_per_hour, 3), vi(row.point_fpr, 7), vi(row.point_ap, 5), vi(row.delay_mean_sec, 2)]
        for row in comparison.itertuples(index=False)
    ])
    training_table = table(["Seed", "Best epoch", "Stop epoch", "Lý do", "Best RMSE stride 5",
                            "Q99.9", "Fit (s)", "Validation theo epoch (s)", "Calibration (s)"], [
        [row.seed, row.best_epoch, row.stop_epoch, row.stop_reason, vi(row.best_val_rmse_s5, 8),
         vi(row.threshold, 9), vi(row.training_seconds, 2), vi(row.validation_seconds, 2), vi(row.calibration_seconds, 2)]
        for row in fit.itertuples(index=False)
    ])
    timing = table(["Seed", "Checkpoint (byte)", "Load (s)", "Inference 5 phiên (s)",
                    "Target/s", "Peak RSS train (MiB)", "Peak RSS inference (MiB)"], [
        [row.seed, vi(row.checkpoint_bytes, 0), vi(costs.at[row.seed, "model_load_seconds"], 4),
         vi(costs.at[row.seed, "inference_seconds"], 2), vi(costs.at[row.seed, "targets_per_second"], 0),
         vi(row.peak_rss_mib, 2), vi(costs.at[row.seed, "peak_rss_mib"], 2)]
        for row in fit.itertuples(index=False)
    ])
    pairs_table = table(["Seed", "Cùng phát hiện", "Cùng bỏ sót", "Chỉ LSTM", "Chỉ GRU",
                         "Chênh delay TB (s)", "Chênh delay trung vị (s)"], [
        [row.seed, row.both_detected, row.both_missed, row.lstm_only, row.gru_only,
         vi(row.mean_delay_delta_sec, 2), vi(row.median_delay_delta_sec, 2)]
        for row in paired.itertuples(index=False)
    ])
    stability_str = table(["Gia đình", "Metric", "Mean", "SD mẫu"], [
        [row.family.upper(), row.metric, vi(row.mean, 5), vi(row.sample_sd, 5)]
        for row in stability.loc[stability.metric.isin([f1, fa, "event_recall", "point_fpr", "delay_mean_sec"])].itertuples(index=False)
    ])
    bootstrap_str = table(["Metric", "LSTM − GRU", "P2,5", "P97,5"], [
        [row.metric, vi(row.lstm_minus_gru, 5), vi(row.lower_95, 5), vi(row.upper_95, 5)]
        for row in intervals.loc[intervals.comparison.eq("mean_of_three_fixed_seeds")].itertuples(index=False)
    ])
    overlap_str = table(["Mô hình", "Điểm còn lại", "TP / 50", "Event F1", "FA/h", "Point FPR"], [
        [row.model_id, vi(row.total_scored_transitions, 0), f"{row.tp_detected}/50",
         vi(row.event_f1, 5), vi(row.normal_fa_events_per_hour, 3), vi(row.point_fpr, 7)]
        for row in overlap.itertuples(index=False)
    ])

    sections = [
        "# Thực nghiệm đối chứng LSTM trên HAI 21.03",
        f"**Cả ba seed đã huấn luyện và chấm {vi(execution['score_points_per_seed'],0)} target mỗi seed.** "
        f"Event F1 trung bình của LSTM là **{vi(lstm[f1].mean(),5)}**, so với **{vi(gru[f1].mean(),5)}** của GRU, "
        f"chênh {vi(100*(lstm[f1].mean()-gru[f1].mean()),2)} điểm phần trăm. "
        f"Số sự kiện bỏ sót trung bình {directions(misses)} từ {vi(gru[misses].mean(),2)} đến {vi(lstm[misses].mean(),2)} trên 50 sự kiện. "
        f"FA/h trung bình {directions(fa)} từ {vi(gru[fa].mean(),3)} đến {vi(lstm[fa].mean(),3)}. [Bảng so sánh](tables/model_comparison.csv)",
        "## Kiến trúc và cách chọn checkpoint",
        "LSTM một tầng, một hướng, batch_first, dropout 0 nhận tensor (B, 30, 79). Hidden và cell state khởi tạo ngầm "
        "bằng 0 mỗi cửa sổ. Linear lấy h_n[-1] dạng (B, 54) và dự báo (B, 79). Đếm qua model.parameters xác nhận "
        "**29.160** tham số LSTM và **4.345** tham số Linear, tổng **33.505**, cao hơn GRU 32.975 tham số khoảng 1,61%. "
        "[Module](lstm_model.py), [kiểm thử](evidence/lstm_tests.log)",
        "Giữ thứ tự 79 đặc trưng và StandardScaler đã khóa. Train1/train2 stride 5 có 88.550 cửa sổ. Train3 stride 5 có "
        "95.755 cửa sổ để chọn epoch theo mean RMSE. MSE, Adam LR 0,001, weight decay 10⁻⁵, batch train 256, batch đánh giá "
        "512, cắt chuẩn gradient ở 1,0. Tối đa 50 epoch, dừng sau 5 epoch chưa cải thiện trên 10⁻⁵. "
        "Dùng hàm set_seed của GRU và deterministic warn-only. PYTHONHASHSEED gán trong tiến trình đã khởi động. "
        "[Cấu hình](config/lstm_config.yaml), [mã huấn luyện](train_lstm.py)",
        training_table,
        "Calibration dùng checkpoint tốt nhất, 478.771 mục tiêu train3 stride 1, residual float32 rồi cộng bình phương "
        "bằng float64 như GRU, lưu score float32. Q99.9 dùng nội suy linear. Cả ba ngưỡng và SHA-256 score được lưu và xác minh "
        "trước khi đọc nhãn test. [Training summary](tables/training_summary.csv), [ngưỡng](thresholds/threshold_summary.csv), "
        "[khóa](thresholds/frozen.json), [đường học](figures/training_curves.png), [phân phối ngưỡng](figures/threshold_distribution.png)",
        "## Benchmark theo giao thức đã công bố",
        "Chấm test1–test5 với t ≥ 30 và stride 1. Dùng phép suy luận/RMSE của GRU, trừ và cộng bình phương float64, "
        "trả score float32. Điều kiện cảnh báo score > ngưỡng. Các điểm liên tiếp thành đoạn, ghép 1:1 theo thứ tự "
        "và overlap trong từng phiên. Event FP đếm cảnh báo chưa ghép. FA/h bình thường đếm các đoạn cảnh báo trong giờ normal đã chấm. "
        "Point FPR đếm giây normal vượt ngưỡng chia giây normal. Point AP không nội suy và PR-AUC hình thang tính trên score "
        "liên tục pooled theo timestamp. [Evaluator](../../src/evaluate_final_test.py#L193), [adapter](lstm_evaluation.py)",
        benchmark,
        "Bảng chi tiết ghi delay trung bình, trung vị, độ lệch chuẩn quần thể như evaluator gốc, PR-AUC, số normal FA và số giây FA/h. "
        "Công thức delay giữ nguyên. Khi một cảnh báo kéo dài qua nhiều event, điểm báo sớm nhất trong một event có thể nằm trong "
        "đoạn đã ghép cho event trước. [LSTM](tables/replay_summary.csv), [theo phiên](tables/model_comparison_per_session.csv), "
        "[cảnh báo](tables/lstm_alarm_events.csv), [bằng chứng điều kiện biên](../../audit_final/evidence/delay_matching_edge.json)",
        "## Ba seed và so sánh ghép cặp",
        stability_str,
        "Ghép GRU và LSTM theo cùng seed và event ID. Cột chênh delay lấy LSTM trừ GRU trên giao các sự kiện phát hiện được. "
        "Delay ngay trong bảng benchmark dùng tập phát hiện riêng mỗi mô hình.",
        pairs_table,
        "[Bảng 50 event](tables/events_50.csv) · [Chỉ GRU](tables/gru_only_events.csv) · [Chỉ LSTM](tables/lstm_only_events.csv) · "
        "[Cùng kết quả](tables/same_outcome_events.csv) · [Theo phiên](tables/paired_per_session.csv)",
        "Bootstrap hậu kiểm liệt kê 3.125 lượt lấy có hoàn lại từ năm phiên, dùng cùng lượt cho hai mô hình và giữ ba seed cố định. "
        "Event F1 và FA/h được tính lại từ các tử/mẫu gộp. Khoảng percentile mô tả biến thiên theo phiên của benchmark có giao "
        "train–test. Sự kiện trong phiên có thể phụ thuộc và ba seed dùng chung dữ liệu. [Bootstrap](tables/paired_session_bootstrap.csv)",
        bootstrap_str,
        "Chênh lệch trên các sự kiện cùng được phát hiện phụ thuộc seed. "
        + " ".join(
            f"Seed {row.seed} {change(0, row.mean_delay_delta_sec)} delay trung bình "
            f"{vi(abs(row.mean_delay_delta_sec),2)} s và có trung vị chênh lệch {vi(row.median_delay_delta_sec,2)} s."
            for row in paired.itertuples(index=False)
        ) + " Đọc khoảng hậu kiểm cùng các giới hạn theo phiên và dữ liệu trùng. "
        "[Các cặp phát hiện](tables/paired_detection_counts.csv)",
        "## Độ nhạy sau khi loại cửa sổ trùng train",
        f"Audit xác nhận 43.202 dòng test trùng timestamp và 79 giá trị thô với train1. Phân tích hậu kiểm bỏ {vi(excluded,0)} mục tiêu "
        "nếu bất kỳ trong 30 quan sát hoặc target thuộc các hàng trùng đã xác minh. Các giây bỏ đều normal, ngắt đoạn cảnh báo "
        "và giữ vị trí event ở timeline gốc. Dùng cùng mặt nạ trên cả tám cấu hình, lấy score GRU/baseline từ audit và dùng "
        "ngưỡng đã khóa. [Phạm vi theo phiên](tables/overlap_window_coverage.csv), [kết quả độ nhạy](tables/overlap_sensitivity.csv)",
        overlap_str,
        f"Sau khi loại cửa sổ trùng, Event F1 trung bình của LSTM là "
        f"{vi(overlap.loc[overlap.model_id.str.startswith('lstm'), 'event_f1'].mean(),5)} và của GRU là "
        f"{vi(overlap.loc[overlap.model_id.str.startswith('gru'), 'event_f1'].mean(),5)}. "
        "Bảng chính giữ split cũ để so sánh trực tiếp. Đánh giá xác nhận cần một tập độc lập được khóa trước khi chọn mô hình.",
        "## Tài nguyên và tái lập",
        f"{env['platform']}, {env['cpu']}, {vi(env['ram_bytes']/2**30,2)} GiB RAM, Python {env['python'].split()[0]}, "
        f"PyTorch {env['torch']}, {env['torch_threads']} luồng tính và {env['interop_threads']} luồng interop. Chuẩn hóa dữ liệu "
        f"phát triển dùng {vi(prep_dev,2)} s, chuẩn hóa test dùng {vi(prep_test,2)} s và dùng chung cho ba seed. "
        "Inference đo tạo cửa sổ, gom batch, forward và RMSE từ mảng RAM. RSS lấy mẫu 50 ms, bao gồm mảng và runtime. "
        "Fit GRU công bố từ Kali, inference GRU là lần replay Windows trước. Các số liệu thuộc những lần đo khác nhau. "
        "[Môi trường](evidence/environment.json), [chi phí LSTM](tables/inference_cost.csv), "
        "[chi phí GRU lưu](../../audit_final/tables/inference_cost.csv)",
        timing,
        f"Mỗi checkpoint LSTM có {vi(fit.checkpoint_bytes.iloc[0],0)} byte. Checkpoint GRU W30 có 403.757 byte. "
        f"Trong lượt đo LSTM, inference mất từ {vi(costs.inference_seconds.min(),2)} đến {vi(costs.inference_seconds.max(),2)} giây "
        f"mỗi seed. Lượt replay GRU trước ghi {vi(gru.inference_seconds.min(),2)} đến {vi(gru.inference_seconds.max(),2)} giây. "
        "Chênh lệch thời gian giữa hai lượt cần phép đo có kiểm soát mới để quy về kiến trúc.",
        test_table(out),
        f"SHA-256 đối chiếu trước/sau xác nhận **{execution['preserved_files']}** tệp được bảo toàn. "
        "Predictions lưu timestamp, RMSE, cảnh báo, nhãn và cờ cửa sổ bị loại theo từng phiên. "
        "[Hash](evidence/hashes.csv), [minh chứng chấm](evidence/evaluation.json)",
        "## Nội dung dùng cho Word",
        "Chương 2 có thể bổ sung kiến trúc LSTM 79 × 30 → LSTM 54 → h_n[-1] → Linear 79, số tham số, cấu hình và cách khóa ngưỡng. "
        "Chương 3 có thể điền bảng ba seed, bảng sự kiện, thời gian và độ nhạy train–test. Kết luận chỉ mô tả HAI 21.03. "
        "Train3 được dùng cho cả chọn checkpoint và calibration. Hidden size khác giữa hai họ để giữ số tham số gần nhau. "
        "Muốn tách ảnh hưởng của cổng hồi tiếp, xác nhận ưu thế thống kê hoặc bàn về vận hành cần thêm thực nghiệm kiểm soát "
        "và dữ liệu độc lập. "
        "[Event F1](figures/event_f1_comparison.png), [Recall](figures/recall_comparison.png), "
        "[FA/h](figures/fa_per_hour_comparison.png), [Delay](figures/delay_comparison.png)",
    ]
    if (out / "evidence/training_cpu_affinity.json").is_file():
        note = ("Trong lúc huấn luyện, giới hạn tiến trình vào bốn lõi hiệu năng vật lý sau khi quan sát thời gian epoch dao động lớn. "
                "Số luồng, thiết bị CPU, kernel và cấu hình học được giữ nguyên. Các phép đo train bao gồm hai trạng thái lập lịch. "
                "[Nhật ký affinity](evidence/training_cpu_affinity.json), "
                "[Định nghĩa lớp lõi của Windows](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information)")
        sections.insert(sections.index("## Nội dung dùng cho Word"), note)
    (out / "EXPERIMENT_REPORT.md").write_text("\n\n".join(sections)+"\n", encoding="utf-8")


def inventory(out):
    path = out / "evidence/file_inventory.csv"
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != path)
    write_rows(path, [dict(path=p.relative_to(out).as_posix(), bytes=p.stat().st_size, sha256=digest(p)) for p in files])
    print(f"Inventory contains {len(files)} files plus index.", flush=True)


def main(out=HERE):
    comparison, stability, pairs, intervals = compare(out)
    training = pd.read_csv(out / "tables/training_summary.csv")
    thresholds = pd.read_csv(out / "thresholds/threshold_summary.csv")
    figures(out, comparison, training, thresholds)
    report(out, comparison, stability, pairs, intervals, training, thresholds)
    inventory(out)


if __name__ == "__main__":
    main()

