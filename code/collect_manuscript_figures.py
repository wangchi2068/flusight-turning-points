"""Copy the manuscript figures under their final names fig_NN_*.png into <RUN>/figures.

    FLUSIGHT_STUDY=... python3 code/figs_manuscript.py /tmp/figs_en                 # figures 1-6 (English labels)
    FLUSIGHT_STUDY=... FIG_NOTITLE=1 python3 code/make_figures.py                   # figures of the five revision experiments
    python3 code/collect_manuscript_figures.py <RUN> [/tmp/figs_en]
"""
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]) / 'figures'
en = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / 'figures' / 'en'
rev = REPO / 'figures' / 'revision'
MAP = [(en / 'fig1-failure.png', 'fig_01_failure.png'), (en / 'fig2-calibration.png', 'fig_02_calibration.png'),
       (en / 'fig3-decomposition.png', 'fig_03_decomposition.png'), (en / 'fig4-frontier.png', 'fig_04_frontier.png'),
       (rev / 'fig_exp4_selection_null.png', 'fig_05_selection_null.png'), (en / 'fig5-horizon.png', 'fig_06_horizon.png'),
       (en / 'fig6-growth.png', 'fig_07_growth.png'), (rev / 'fig_exp1_ablation_intervals.png', 'fig_08_arms.png'),
       (rev / 'fig_exp2_attribution_leadlag.png', 'fig_09_attribution.png'), (rev / 'fig_exp3_specification_risk.png', 'fig_10_specrisk.png'),
       (rev / 'fig_exp5_baselines.png', 'fig_11_baselines.png')]
run.mkdir(parents=True, exist_ok=True)
for src, name in MAP:
    shutil.copy(src, run / name)
print(len(MAP), 'figures copied to', run)
