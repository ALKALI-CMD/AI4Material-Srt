"""Render independently verified focus groups without changing the full plan."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def label(row):
    if row['model'] == 'frozen_mace':
        return '冻结 MACE'
    if row['model'] == 'frozen_chgnet':
        return '冻结 CHGNet'
    return {'efs': 'E/F/S', 'auxiliary': '辅助训练', 'fusion': '融合训练'}[row['training_run']['variant']] + f"：训练种子 {row['training_run']['seed']}"


def main(source, out):
    result = json.loads(source.read_text())
    assert result['passed'] and result['initial_velocity_seeds'] == [37, 73, 109]
    assert result['selected_stages'] == result['selected_groups'] * 21
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'font.size': 11,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42})
    out.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / 'velocity_groups.pdf') as pdf:
        for system in result['selected_systems']:
            rows = [r for r in result['selected_summaries'] if r['system'] == system]
            n = len(rows)
            assert n and all(r['stages'] == rows[0]['stages'] for r in rows)
            names = [label(r) for r in rows]
            stages = rows[0]['stages']
            labels = [('升温' if s['direction'] == 'heating' else '降温') + f"\n{s['temperature_K']} K" for s in stages]
            height = 5.2 + .9 * n
            fig = plt.figure(figsize=(14.2, height), facecolor='white')
            heat_height = .54 * n / height
            heat_bottom = .80 - heat_height
            table_top = heat_bottom - .105
            table_height = .31 * (n + 1) / height
            table_bottom = table_top - table_height
            for panel, (field, title) in enumerate([('joint_by_stage', '原联合采样条件'),
                                                   ('Q2_time_by_stage', r'$Q_2$ 的原有效样本条件')]):
                ax = fig.add_axes([.235 + .375 * panel, heat_bottom, .325, heat_height])
                for i, row in enumerate(rows):
                    for j, value in enumerate(row[field]):
                        assert 0 <= value <= 3
                        ax.add_patch(Rectangle((j-.47, i-.43), .94, .86,
                            facecolor='#397d67' if value == 3 else '#bdcedc' if value else '#edf0f3', edgecolor='white'))
                        ax.text(j, i, f'{value}/3', ha='center', va='center', fontsize=12,
                                color='white' if value == 3 else '#263844')
                ax.set_xlim(-.5, 6.5)
                ax.set_ylim(n-.5, -.5)
                ax.set_yticks(range(n), names if panel == 0 else [''] * n)
                ax.set_xticks(range(7), labels)
                ax.tick_params(length=0, pad=9, labelsize=10)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_title(title, loc='left', fontsize=15, pad=17)
            formula = {'LaMnO3': r'$\mathrm{LaMnO_3}$', 'SrMnO3': r'$\mathrm{SrMnO_3}$',
                       'CsPbI3_black': r'$\mathrm{CsPbI_3}$'}[system]
            trained = sum(r['training_run']['seed'] is not None for r in rows)
            fig.text(.06, .95, formula + f'：{trained} 份训练权重 × 3 组初速度', fontsize=21, weight='bold')
            fig.text(.06, .905, f"含 {n-trained} 个冻结模型对照；初速度种子 37 / 73 / 109。{rows[0]['atoms']} 原子，每阶段 5 ps，后 3 ps 用于统计。", fontsize=12, color='#53616c')
            fig.text(.06, .865, '格内数字为满足原条件的初速度组数 / 3；七个温度阶段相继发生，不能当作独立样本。', fontsize=11, color='#53616c')
            ax = fig.add_axes([.06, table_bottom, .88, table_height])
            ax.axis('off')
            cells = [[names[i], ' / '.join(map(str, r['joint_by_velocity_seed'])),
                      f"{r['all_three_joint_stages']} / 7", ' / '.join(map(str, r['Q2_by_velocity_seed'])),
                      f"{r['all_three_Q2_stages']} / 7"] for i, r in enumerate(rows)]
            table = ax.table(cellText=cells,
                colLabels=['固定模型 / 权重', '联合：37 / 73 / 109', '三速度共同满足', r'$Q_2$：37 / 73 / 109', r'$Q_2$ 三速度共同满足'],
                colWidths=[.25, .205, .16, .205, .18], cellLoc='center', bbox=[0, 0, 1, 1])
            table.auto_set_font_size(False)
            table.set_fontsize(10.5)
            for (i, _), cell in table.get_celld().items():
                cell.set_edgecolor('#dbe1e6')
                cell.set_linewidth(.5)
                cell.set_facecolor('#f1f4f6' if i == 0 else 'white')
            foot = table_bottom - .042
            step = .36 / height
            lines = [
                '表内各数值为满足条件的阶段数，分母均为 7；满足更多采样检查不等于物理预测更准确。',
                r'$Q_2$ 条件沿用 $N_{\mathrm{eff}}\geq20$ 且分块区间可计算；联合条件不能替代每个观测量的检查。',
                '同一模型的三初速度使用相同权重与起始结构；不同模型起始结构不同，不能据此隔离训练收益。',
                '其他材料、训练方案和完整时长/尺寸检查仍保留；本图不宣称平衡、训练种子收敛或相变温度。',
            ]
            for i, text in enumerate(lines):
                fig.text(.06, foot-i*step, text, fontsize=10.5, color='#53616c')
            snapshot = result['capture']
            dt = datetime.datetime.fromisoformat(snapshot['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
            fig.text(.06, foot-4*step, f"快照：{dt:%Y-%m-%d %H:%M:%S} JST。全计划比较 {snapshot['completed_groups']}/63 组，审核 {snapshot['source_audited_stages']}/1092 段；本页 {n} 组、{n*21} 段。", fontsize=10, color='#53616c')
            assert foot-4*step > .01, 'Footnotes must stay on page'
            pdf.savefig(fig)
            fig.savefig(out / (system + '.png'), dpi=180)
            plt.close(fig)
    (out / 'plot_data.json').write_text(json.dumps(dict(source_verified_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        archive_sha256=result['source_archive_sha256'], capture=result['capture'], rows=result['selected_summaries'],
        initial_velocity_seeds=result['initial_velocity_seeds'], scope=result['scope']), indent=2) + '\n')
    print(json.dumps({'pages': len(result['selected_systems']), 'selected_groups': result['selected_groups'], 'selected_stages': result['selected_stages']}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('verified', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    main(args.verified, args.output)
