"""Static scientific figure from the verified nine-case XML audit."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/figures/qe_gpu_parity_20261118'
SOURCE = ROOT / 'artifacts/physical-study-20261117/qe_gpu_parity_audit_20261118.zip'


def main():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert digest == '87eeda7fd2a57dddcad468f9f7e670d561eeed8c9c5f6031bcd5c1edb2e817ad'
    member = 'results/qe_gpu_parity_audit_20261118/completed.json'
    with zipfile.ZipFile(SOURCE) as z:
        data = z.read(member)
        manifest = json.loads(z.read('manifest.json'))
        assert hashlib.sha256(data).hexdigest() == manifest[member]
    audit = json.loads(data)
    assert audit['cases_independently_decoded'] == 9 and not audit['full_panel_passed']
    systems = ['CsPbI3_black', 'SrMnO3', 'LaMnO3']
    selected = [next(c for c in audit['comparisons'] if c['system'] == s and c['left'] == 'CPU' and c['right'] == 0) for s in systems]
    repeats = [c for c in audit['comparisons'] if c['left'] == 0]
    assert len(repeats) == 3 and all(all(v == 0. for v in c['differences'].values()) for c in repeats)
    for system in systems:
        pair = [c for c in audit['comparisons'] if c['system'] == system and c['left'] == 'CPU']
        assert len(pair) == 2 and pair[0]['differences'] == pair[1]['differences']
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / 'audit.json').write_bytes(data)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    keys = ['energy_total_eV', 'forces_eV_per_A', 'stress_tension_positive_GPa']
    titles = ['Total energy (eV)', 'Max force component (eV/Å)', 'Max stress component (GPa)']
    colors = ['#2f6c8e', '#ba6a3e', '#8c484e']
    x = np.arange(3)
    for ax, key, title in zip(axes, keys, titles):
        values = np.array([c['differences'][key] for c in selected])
        ratio = values / 1e-7
        ax.scatter(x, ratio, c=colors, s=65, zorder=3)
        ax.axhline(1, color='#555555', ls='--', lw=1)
        for i, value in enumerate(values):
            ax.annotate(f'{value:.2e}', (i, ratio[i]), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=10)
        ax.set(yscale='log', ylim=(1e-3, 1e5), xlim=(-.45, 2.45), title=title)
        ax.set_xticks(x, ['CsPbI$_3$', 'SrMnO$_3$', 'LaMnO$_3$'])
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('CPU–GPU difference / registered limit')
    fig.suptitle('Repeatability and cross-build agreement are different checks', fontsize=14)
    fig.text(.5, .015, 'Dashed line: original absolute limit of 1e−7 in each panel’s unit. Both GPU repeats give identical values.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .055, 1, .94))
    fig.savefig(OUT / 'cpu_gpu_difference.pdf')
    fig.savefig(OUT / 'cpu_gpu_difference.png', dpi=180)
    plt.close(fig)
    caption = ('六次GPU SCF均收敛并通过XML/文本解码；同一材料的两次GPU输出相同。'
               '图中为CPU与GPU重复0的差异，重复1得到相同值；虚线为各物理量原有的绝对1e-7比较门槛。'
               '能量差低于门槛，力和应力差高于门槛。尚不能据此把GPU作为已通过一致性核验的生产参考。'
               '不同编译器/设备、有限SCF残差和初始波函数均可能影响交叉比较；更严格诊断另行登记。'
               '这是3种材料的数值控制，不是独立物理误差估计或受控速度基准。\n')
    (OUT / 'caption_zh.txt').write_text(caption, encoding='utf-8')
    provenance = dict(source_archive=str(SOURCE.relative_to(ROOT)), archive_sha256=digest,
                      member=member, member_sha256=manifest[member], selected_comparisons=selected,
                      omitted_zero_repeat_differences=repeats)
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    shutil.copy2(Path(__file__), OUT / 'plot_source.py')
    files = list(OUT.iterdir())
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT / 'manifest.json').write_text(json.dumps(hashes, indent=2))
    with zipfile.ZipFile(OUT.with_suffix('.zip'), 'x', zipfile.ZIP_DEFLATED) as z:
        for path in OUT.iterdir():
            z.write(path, path.name)
    print(json.dumps(dict(archive_sha256=hashlib.sha256(OUT.with_suffix('.zip').read_bytes()).hexdigest(), files=len(hashes))))


if __name__ == '__main__':
    main()
