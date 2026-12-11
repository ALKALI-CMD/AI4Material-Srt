"""Render existing attribution and DFT sentinel data for the overview report."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/output/figures/interpretability_overview"
OUT.mkdir(parents=True, exist_ok=True)
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'axes.unicode_minus': False, 'font.size': 11})

with (ROOT / 'report/output/figures/attribution_strata_20261119/case_records.csv').open(encoding='utf-8-sig') as f:
    records = list(csv.DictReader(f))
assert len(records) == 672
frozen = [r for r in records if r['model'] == 'frozen_mace']
assert len(frozen) == 42
fig, ax = plt.subplots(figsize=(9, 3.8), layout='constrained')
colors = ['#327d78', '#aebcc5', '#cb8055']
for y, material in enumerate(['CsPbI3', 'LaMnO3', 'SrMnO3']):
    subset = [r for r in frozen if r['formula'] == material]
    counts = Counter(r['outcome'] for r in subset)
    left = 0
    for category, color in zip(['win', 'tie', 'loss'], colors):
        n = counts[category]
        ax.barh(y, n, left=left, height=.55, color=color)
        if n: ax.text(left + n/2, y, str(n), ha='center', va='center', color='#17232b', weight='bold')
        left += n
    assert left == len(subset)
ax.set_yticks(range(3), ['CsPbI₃  (18)', 'LaMnO₃  (12)', 'SrMnO₃  (12)'])
ax.invert_yaxis()
ax.set_xlabel('结构数（括号为各材料的结构数）')
ax.set_title('冻结 MACE：归因前十边与最近距离十边的屏蔽响应', loc='left', weight='bold')
ax.legend([plt.Rectangle((0,0),1,1,color=c) for c in colors], ['归因更大', '持平', '距离更大'], ncol=3, loc='upper center', bbox_to_anchor=(.5, -.28), frameon=False)
ax.spines[['top','right']].set_visible(False)
for ext in ['pdf','png']: fig.savefig(OUT / f'frozen_attribution.{ext}', dpi=190)
plt.close(fig)

values = json.loads((ROOT / 'report/output/figures/partial_dft_sentinels_20261118/plot_values.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
for ax, (system, label) in zip(axes, [('SrMnO3','SrMnO₃'), ('CsPbI3_black','CsPbI₃')]):
    rows = [r for r in values if r['system'] == system and r['metric'] == 'relative_energy_meV_per_atom' and r['variant'] in ('frozen_mace', 'frozen_chgnet')]
    assert len(rows) == 2
    row = rows[0]
    ax.axvspan(*row['DFT_setting_range'], color='#d6dce0', label='4 组 DFT 设置范围')
    ax.axvline(row['reference'], color='#4d5962', linestyle='--', label='DFT：3×3×3')
    for y, variant, color in [(1, 'frozen_mace', '#327d78'), (0, 'frozen_chgnet', '#bd6c43')]:
        value = next(r['mean'] for r in rows if r['variant'] == variant)
        ax.scatter(value, y, s=70, color=color, zorder=3)
        ax.annotate(f'{value:.2f}', (value, y), xytext=(0, 9), textcoords='offset points', ha='center')
    ax.set_yticks([1,0], ['冻结 MACE', '冻结 CHGNet'])
    ax.set_ylim(-.55, 1.55)
    ax.set_title(label, weight='bold')
    ax.set_xlabel('畸变相对能（meV/原子）')
    ax.spines[['top','right']].set_visible(False)
axes[0].legend(loc='lower left', fontsize=9, frameon=False)
fig.suptitle('立方结构 → 6° 耦合畸变：预训练模型与 DFT 计算结果', weight='bold')
for ext in ['pdf','png']: fig.savefig(OUT / f'dft_sentinel.{ext}', dpi=190)
plt.close(fig)
