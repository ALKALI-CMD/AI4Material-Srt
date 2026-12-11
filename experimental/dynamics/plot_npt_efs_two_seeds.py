"""Display the four fully audited La models, keeping seed roles explicit."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'releases/npt_efs_two_seeds_20261119/verified.json'
OUT = ROOT / 'report/output/figures/npt_efs_two_seeds_20261119'
NAMES = ['冻结 MACE', '冻结 CHGNet', 'E/F/S：训练种子 17', 'E/F/S：训练种子 29']


def main():
    result = json.loads(SOURCE.read_text())
    assert result['passed'] and result['La_selected_groups'] == 4 and result['La_selected_stages'] == 84
    assert result['initial_velocity_seeds'] == [37, 73, 109]
    rows = result['La_selected_summaries']
    assert [r['model'] for r in rows] == ['frozen_mace', 'frozen_chgnet', 'efs_seed17', 'efs_seed29']
    assert [r['training_run']['seed'] for r in rows] == [None, None, 17, 29]
    assert len({r['initial_structure_sha256'] for r in rows}) == 4
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'font.size': 11,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42})
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.2, 9.2), facecolor='white')
    labels = ['升温\n300 K', '升温\n600 K', '升温\n900 K', '升温\n1200 K',
              '降温\n900 K', '降温\n600 K', '降温\n300 K']
    for panel, (field, title) in enumerate([('joint_by_stage', '原联合采样条件'),
                                          ('Q2_time_by_stage', r'$Q_2$ 的原有效样本条件')]):
        ax = fig.add_axes([.235 + .375 * panel, .50, .325, .285])
        for i, row in enumerate(rows):
            for j, n in enumerate(row[field]):
                assert 0 <= n <= 3
                color = '#397d67' if n == 3 else '#bdcedc' if n else '#edf0f3'
                ax.add_patch(Rectangle((j-.47, i-.43), .94, .86, facecolor=color, edgecolor='white'))
                ax.text(j, i, f'{n}/3', ha='center', va='center', fontsize=12,
                        color='white' if n == 3 else '#263844')
        ax.set_xlim(-.5, 6.5); ax.set_ylim(3.5, -.5)
        ax.set_yticks(range(4), NAMES if panel == 0 else [''] * 4)
        ax.set_xticks(range(7), labels); ax.tick_params(length=0, pad=9, labelsize=10)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(title, loc='left', fontsize=15, pad=17)
    fig.text(.06, .95, r'$\mathrm{LaMnO_3}$：两个训练种子 × 三组初速度的采样结果', fontsize=21, weight='bold')
    fig.text(.06, .902, '每份权重固定；初速度种子为 37 / 73 / 109。320 原子，每个阶段 5 ps，后 3 ps 用于统计。', fontsize=12, color='#53616c')
    fig.text(.06, .86, '四个模型各有完整七阶段轨迹；格内数字表示满足对应原条件的初速度组数 / 3。', fontsize=11, color='#53616c')
    table_ax = fig.add_axes([.06, .24, .88, .165]); table_ax.axis('off')
    cells = [[NAMES[i], ' / '.join(map(str, r['joint_by_velocity_seed'])),
              f"{r['all_three_joint_stages']} / 7", ' / '.join(map(str, r['Q2_by_velocity_seed'])),
              f"{r['all_three_Q2_stages']} / 7"] for i, r in enumerate(rows)]
    table = table_ax.table(cellText=cells,
        colLabels=['固定模型 / 权重', '联合：37 / 73 / 109', '三速度共同满足', r'$Q_2$：37 / 73 / 109', r'$Q_2$ 三速度共同满足'],
        colWidths=[.25, .205, .16, .205, .18], cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False); table.set_fontsize(10.5)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor('#dbe1e6'); cell.set_linewidth(.5)
        cell.set_facecolor('#f1f4f6' if i == 0 else 'white')
    fig.text(.06, .195, '表内 37 / 73 / 109 对应初速度种子；各数值为满足条件的阶段数，分母均为 7。温度阶段相继发生。', fontsize=10.5, color='#53616c')
    fig.text(.06, .151, r'$Q_2$ 条件沿用 $N_{\mathrm{eff}}\geq20$ 且分块区间可计算；联合条件不能替代每个观测量的检查。', fontsize=10.5, color='#53616c')
    fig.text(.06, .108, '四个模型采用各自登记起始结构；这些短轨迹尚不能分离权重与初态影响，也不能判断物理准确度或相变温度。', fontsize=10.5, color='#53616c')
    fig.text(.06, .065, '训练种子 43、其他材料与训练方案，以及时长和尺寸比较仍按原计划保留。此图不宣称训练种子收敛。', fontsize=10.5, color='#53616c')
    snapshot = result['capture']; dt = datetime.datetime.fromisoformat(snapshot['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    fig.text(.06, .025, f"快照：{dt:%Y-%m-%d %H:%M} JST。全计划已完整比较 {snapshot['completed_groups']}/63 组、审核 {snapshot['source_audited_stages']}/1092 段；本图选取 4 组、84 段。", fontsize=10, color='#53616c')
    fig.savefig(OUT / 'La_two_training_seeds.png', dpi=180)
    fig.savefig(OUT / 'La_two_training_seeds.pdf'); plt.close(fig)
    (OUT / 'plot_data.json').write_text(json.dumps(dict(source_verified_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        source_archive_sha256=result['source_archive_sha256'], snapshot=snapshot,
        selected_summaries=rows, initial_velocity_seeds=[37, 73, 109],
        interpretation='Original per-stage sampling checks, not an independent physics or causal training-benefit ranking.'), indent=2) + '\n')
    print(json.dumps(dict(figure=str(OUT / 'La_two_training_seeds.pdf'), selected_groups=4, selected_stages=84)))


if __name__ == '__main__': main()
