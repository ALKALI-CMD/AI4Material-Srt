"""Static figure from all eight independently replayed Cs MPI fixtures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'releases/mpi_fftw_Cs_complete_20261119/local_verified.json'
OUT = ROOT / 'report/output/figures/mpi_fftw_Cs_complete_20261119'
LAYOUTS = [(1, 1), (2, 1), (2, 2), (4, 2)]
FIELDS = ['energy_total_eV', 'forces_eV_per_A', 'stress_tension_positive_GPa']


def main():
    data = json.loads(DATA.read_text())
    assert data['registered_cases'] == 24 and data['registered_comparisons'] == 84
    assert data['independently_replayed_cases'] == 8 and not data['numerical_panel_passed']
    cases = data['cases']; predictions = []
    for ranks, pools in LAYOUTS:
        a, b = [cases[f'CsPbI3_black__r{ranks}_p{pools}_repeat{rep}']['value']['prediction'] for rep in [1, 2]]
        for field in FIELDS:
            assert np.array_equal(a[field], b[field])
        predictions.append(a)
    ratios = np.zeros((3, 4, 4))
    for k, field in enumerate(FIELDS):
        for i, a in enumerate(predictions):
            for j, b in enumerate(predictions):
                ratios[k, i, j] = np.max(abs(np.asarray(a[field]) - np.asarray(b[field]))) / 1e-7
    assert np.max(ratios[0]) < 1
    off_diagonal = ~np.eye(4, dtype=bool)
    assert np.all(ratios[1:, off_diagonal] > 1)
    counts = data['comparison_counts_by_material_and_kind']['CsPbI3_black']
    assert counts['same_layout_repeat']['passed'] == 4 and counts['cross_layout']['failed'] == 24
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.8))
    fig.subplots_adjust(left=.065, right=.9, bottom=.25, top=.78, wspace=.34)
    labels = ['1 rank\n1 pool', '2 ranks\n1 pool', '2 ranks\n2 pools', '4 ranks\n2 pools']
    titles = [r'Energy: $|\Delta E| / (10^{-7}\,\mathrm{eV})$',
              r'Forces: $\max|\Delta F| / (10^{-7}\,\mathrm{eV}/\AA)$',
              r'Stress: $\max|\Delta\sigma| / (10^{-7}\,\mathrm{GPa})$']
    cmap = matplotlib.colormaps['RdBu_r'].copy(); cmap.set_bad('#f3f4f6')
    for k, (ax, title) in enumerate(zip(axes, titles)):
        log = np.ma.masked_all((4, 4)); log[off_diagonal] = np.log10(ratios[k, off_diagonal])
        im = ax.imshow(log, cmap=cmap, norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3.3))
        ax.set_xticks(range(4), labels, fontsize=9); ax.set_yticks(range(4), labels, fontsize=9)
        ax.set_title(title, fontsize=11, pad=15)
        ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which='minor', color='white', linewidth=2); ax.tick_params(which='both', length=0)
        for spine in ax.spines.values(): spine.set_visible(False)
        for i in range(4):
            for j in range(4):
                value = ratios[k, i, j]
                text = '0' if i == j else f'{value:.3g}'
                dark = i != j and abs(np.log10(value)) > 1.8
                ax.text(j, i, text, ha='center', va='center', fontsize=10, color='white' if dark else '#18212b')
    cax = fig.add_axes([.925, .31, .016, .42]); bar = fig.colorbar(im, cax=cax)
    bar.set_ticks([-3, -2, -1, 0, 1, 2, 3], labels=['0.001', '0.01', '0.1', '1', '10', '100', '1000'])
    bar.ax.axhline(0, color='black', linewidth=1)
    bar.ax.set_ylabel('Difference / original limit', fontsize=10)
    fig.suptitle('CsPbI$_3$: repeatable within a layout, inconsistent across layouts', fontsize=16, y=.96)
    fig.text(.5, .865, '5 atoms | k = 2 × 2 × 2 | fixed FFTW ESTIMATE | one thread per MPI rank', ha='center', fontsize=12)
    fig.text(.065, .14, 'All 4 same-layout repeat pairs: identical E/F/S at stored precision.  All 24 cross-layout comparisons: fail.', fontsize=11)
    fig.text(.065, .09, 'Cells show differences divided by each original absolute tolerance. Ratios > 1 fail; blue < 1, red > 1.', fontsize=10)
    fig.text(.065, .045, 'Each layout is shown once because its two independent repeats are identical. Small-fixture diagnostic; no physical-accuracy claim.', fontsize=10, color='#444b54')
    fig.savefig(OUT / 'layout_repeatability.pdf')
    fig.savefig(OUT / 'layout_repeatability.png', dpi=180)
    plt.close(fig)
    record = dict(source_audit_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  source_archive_sha256='bf48fb9fa1db482d832a7ca2bb3e26373b16b4c82cd641de202137afd91224d3',
                  layouts=LAYOUTS, fields=FIELDS, ratios_to_original_limit=ratios.tolist(),
                  all_four_repeats_identical=True, original_absolute_limits={key: 1e-7 for key in FIELDS},
                  comparison_counts=counts, source_panels=8, full_project_panel_complete=False)
    (OUT / 'plot_data.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(figure=str(OUT / 'layout_repeatability.pdf'), source_cases=8, comparisons=28)))


if __name__ == '__main__': main()
