"""Plot all three SCF thresholds from a complete independent raw-output audit."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties

LEVELS = ['original', 'strict14', 'strict18']
LAYOUTS = [(1, 1), (2, 1), (2, 2), (4, 2)]
FIELDS = ['energy_total_eV', 'forces_eV_per_A', 'stress_tension_positive_GPa']
LIMIT = 1e-7


def digest(value):
    return hashlib.sha256(value).hexdigest()


def main(audit_path, archive, out):
    a = json.loads(audit_path.read_text())
    assert a['registered_cases'] == 24 and a['registered_comparisons'] == 276
    assert a['independently_replayed_cases'] == 24 and a['all_pairs_available'], 'Full raw replay is required'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read('manifest.json'))
        assert set(z.namelist()) == set(manifest) | {'manifest.json'}
        assert all(digest(z.read(n)) == h for n, h in manifest.items())
        capture = json.loads(z.read('capture.json'))
        protocol_bytes = z.read('results/qe_mpi_scf_sensitivity_20261119/protocol.json')
        assert digest(protocol_bytes) == a['protocol_sha256']
        protocol = json.loads(protocol_bytes)
    meta = {c['name']: c for c in protocol['cases']}
    ratios = np.zeros((3, 3, 4, 4))
    summaries = {}
    for k, level in enumerate(LEVELS):
        rows = [q for q in a['comparisons'] if q['same_threshold'] and meta[q['left']]['level'] == level]
        assert len(rows) == 28 and all(q['available'] for q in rows)
        summary = {}
        same = [q for q in rows if q['same_layout']]
        cross = [q for q in rows if not q['same_layout']]
        assert len(same) == 4 and len(cross) == 24
        for m, field in enumerate(FIELDS):
            for i, li in enumerate(LAYOUTS):
                for j, lj in enumerate(LAYOUTS):
                    chosen = [q for q in rows if {
                        (meta[q['left']]['MPI_ranks'], meta[q['left']]['pools']),
                        (meta[q['right']]['MPI_ranks'], meta[q['right']]['pools'])} == {li, lj}]
                    assert len(chosen) == (1 if i == j else 4)
                    ratios[k, m, i, j] = max(q['differences'][field] for q in chosen) / LIMIT
            summary[field] = dict(repeat_passed=sum(q['differences'][field] <= LIMIT for q in same),
                                  cross_passed=sum(q['differences'][field] <= LIMIT for q in cross),
                                  cross_min=min(q['differences'][field] for q in cross),
                                  cross_max=max(q['differences'][field] for q in cross))
        summary['all_EFS'] = dict(repeat_passed=sum(q['passed'] for q in same), repeat_total=4,
                                  cross_passed=sum(q['passed'] for q in cross), cross_total=24)
        summaries[level] = summary
    assert np.isfinite(ratios).all() and (ratios >= 0).all()
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'font.size': 11,
                         'axes.unicode_minus': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(3, 3, figsize=(15.2, 13.7))
    fig.subplots_adjust(left=.145, right=.88, top=.845, bottom=.19, hspace=.57, wspace=.28)
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3.5)
    cmap = matplotlib.colormaps['RdBu_r'].copy()
    cmap.set_bad('#edf0f3')
    labels = ['1 / 1', '2 / 1', '2 / 2', '4 / 2']
    for k, level in enumerate(LEVELS):
        for m, field in enumerate(FIELDS):
            ax = axes[k, m]
            values = ratios[k, m]
            log = np.ma.masked_all((4, 4))
            positive = values > 0
            log[positive] = np.log10(values[positive])
            im = ax.imshow(log, norm=norm, cmap=cmap)
            ax.set_xticks(range(4), labels)
            ax.set_yticks(range(4), labels)
            ax.set_xticks(np.arange(-.5, 4), minor=True)
            ax.set_yticks(np.arange(-.5, 4), minor=True)
            ax.grid(which='minor', color='white', linewidth=2)
            ax.tick_params(which='both', length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if k == 0:
                ax.set_title(['总能量差 / 原容差', '最大力分量差 / 原容差', '最大应力分量差 / 原容差'][m], fontsize=13, pad=14)
            for i in range(4):
                for j in range(4):
                    value = values[i, j]
                    if value == 0:
                        label = '0'
                    elif value >= 1000:
                        label = f'{value / 1000:.2g}k'
                    elif value < .001:
                        label = f'{value:.0e}'.replace('e-0', 'e-')
                    elif value < 1:
                        label = f'{value:.2g}'.removeprefix('0')
                    else:
                        label = f'{value:.3g}'
                    # Text color follows actual luminance, including clipped map endpoints.
                    rgb = cmap(norm(np.log10(value)))[:3] if value else (.93, .94, .95)
                    luminance = sum(v * w for v, w in zip(rgb, [.2126, .7152, .0722]))
                    ax.text(j, i, label, ha='center', va='center', fontsize=11.5,
                            color='white' if luminance < .55 else '#23313b')
            counts = summaries[level][field]
            ax.text(.5, -.18, f"重复通过 {counts['repeat_passed']}/4；跨布局通过 {counts['cross_passed']}/24",
                    ha='center', va='top', transform=ax.transAxes, fontsize=10.5)
        pos = axes[k, 0].get_position()
        fig.text(.025, pos.y0 + pos.height * .5, ['$10^{-10}$ Ry', '$10^{-14}$ Ry', '$10^{-18}$ Ry'][k], fontsize=15, va='center')
    cax = fig.add_axes([.915, .30, .015, .43])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3], labels=['0.001', '0.01', '0.1', '1', '10', '100', '1000'])
    cb.ax.axhline(0, color='black', lw=1)
    cb.ax.set_ylabel('差值 / 原容差', fontsize=12)
    fig.text(.06, .965, '三档 SCF 阈值：完整四布局与两次重复', fontsize=22, weight='bold')
    fig.text(.06, .928, r'$\mathrm{CsPbI_3}$ 五原子畸变胞；k2、40/320 Ry、固定 FFTW，每 MPI 进程 1 线程；共 24 份原始输出。', fontsize=12.5, color='#53616c')
    fig.text(.06, .892, '坐标为 MPI 进程 / k 点池。非对角格为四项跨布局比较的最大值；对角格为同布局两次启动之差。', fontsize=11.5, color='#53616c')
    fig.text(.06, .130, r'格内大于 1 即未通过；k 表示千倍。原容差分别为 $10^{-7}$ eV、$10^{-7}$ eV/Å、$10^{-7}$ GPa；灰格为保存值之差为零。', fontsize=11, color='#53616c')
    fig.text(.06, .097, '每档 28 个配对来自八次计算，不能当作 28 个独立材料样本。图值由 XML 重算；文本按打印舍入范围核对。', fontsize=11, color='#53616c')
    fig.text(.06, .064, '完整审计保留 84 个同阈值配对与 192 个跨阈值配对，旧失败不变；本页只展示同阈值数值一致性。', fontsize=11, color='#53616c')
    when = datetime.datetime.fromisoformat(capture['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    fig.text(.06, .031, f'快照：{when:%Y-%m-%d %H:%M:%S} JST。原三材料研究继续；不代表独立物理准确度、大超胞容量或生产验收。', fontsize=10.5, color='#53616c')
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'all_thresholds_four_layouts.pdf')
    fig.savefig(out / 'all_thresholds_four_layouts.png', dpi=180)
    plt.close(fig)
    result = dict(audit_sha256=digest(audit_path.read_bytes()), archive_sha256=digest(archive.read_bytes()),
                  capture_utc=capture['at_utc'], levels=LEVELS, layouts=LAYOUTS, fields=FIELDS,
                  ratios_to_original_limit=ratios.tolist(), summaries=summaries,
                  plotted_cases=24, plotted_comparisons=84, retained_total_comparisons=276,
                  scope='Within-threshold numerical consistency for a fixed small fixture. Failures retained. No physical or production claim.')
    (out / 'plot_data.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'summaries': summaries, 'figure': str(out / 'all_thresholds_four_layouts.pdf')}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('audit', type=Path)
    ap.add_argument('archive', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    main(args.audit, args.archive, args.output)
