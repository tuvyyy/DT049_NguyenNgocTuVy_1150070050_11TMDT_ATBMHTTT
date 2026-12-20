"""Regenerate earlier data and diagnostic charts without writing into the benchmark."""
from report_paths import A, V, G, R, shutil
import common
common.OUT=A/'original'
common.FIG=common.OUT/'figures'
common.TABLE=common.OUT/'tables'
common.EVIDENCE=common.OUT/'evidence'
for folder in (common.FIG,common.TABLE,common.EVIDENCE):
    folder.mkdir(exist_ok=True,parents=True)
for src in (V/'tables').glob('*.csv'):
    shutil.copyfile(src,common.TABLE/src.name)
for src in (V/'evidence').glob('gru*.npz'):
    shutil.copyfile(src,common.EVIDENCE/src.name)
import data_figures, score_analysis, residuals
import pandas as pd
data_figures.data()
data_figures.training()
scores, masks, axes, _ = score_analysis.archives()
score_analysis.categories_and_figures(
    pd.read_csv(common.TABLE/'events_50_long.csv',parse_dates=['start','end','matched_alarm_start']),
    pd.read_csv(common.TABLE/'normal_alarm_events.csv',parse_dates=['start_time','end_time']),
    scores, axes)
residuals.main()
print("See build/original/figures")
