"""File-based entry point for the frozen AtomLens message-gating methods.

This tool consumes explicit local checkpoints. It does not train, download
weights, alter historical experiments, or interpret message gates as bonds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from ase.io import iread, read, write

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')


def load_structure(path, frame=None):
    """Require explicit frame selection for multi-frame input; retain atom order."""
    path = Path(path).resolve(strict=True)
    if frame is None:
        stream = iread(str(path), index=':')
        try:
            atoms = next(stream, None)
            if next(stream, None) is not None:
                raise ValueError('Multiple structures found; select one with --frame INDEX')
        finally:
            stream.close()
    else:
        atoms = read(str(path), index=frame)
    if atoms is None or len(atoms) == 0:
        raise ValueError('Structure must contain atoms')
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError('Non-finite positions or cell')
    if np.any(atoms.numbers <= 0):
        raise ValueError('Unspecified elements are not supported')
    if atoms.pbc.any() and np.linalg.matrix_rank(atoms.cell.array[atoms.pbc]) != sum(atoms.pbc):
        raise ValueError('Periodic cell vectors must be linearly independent')
    for occupancy in atoms.info.get('occupancy', {}).values():
        if len(occupancy) != 1 or not np.isclose(next(iter(occupancy.values())), 1, rtol=0, atol=1e-12):
            raise ValueError('Disordered/partially occupied sites require an explicit ordered structure')
    atoms.calc = None
    return atoms


def edge_geometry(atoms, keys):
    """Periodic endpoints r_j + S @ cell, with distinct image bonds retained."""
    seen = set()
    endpoints, distances = [], []
    for i, j, shift in keys:
        if (isinstance(i, bool) or isinstance(j, bool) or int(i) != i or int(j) != j
                or not 0 <= i < len(atoms) or not 0 <= j < len(atoms)):
            raise ValueError('Invalid edge atom identity')
        s = np.asarray(shift, dtype=float)
        if s.shape != (3,) or not np.isfinite(s).all() or not np.array_equal(s, np.rint(s)):
            raise ValueError('Periodic image shifts must be three finite integers')
        if np.any(s[~atoms.pbc] != 0):
            raise ValueError('Image shift along a nonperiodic direction')
        t = tuple(int(x) for x in s)
        canonical = min((int(i), int(j), t), (int(j), int(i), tuple(-x for x in t)))
        if canonical in seen:
            raise ValueError('Duplicate undirected periodic edge')
        seen.add(canonical)
        a = atoms.positions[int(i)]
        b = atoms.positions[int(j)] + s @ atoms.cell.array
        d = float(np.linalg.norm(b-a))
        if not d > 0:
            raise ValueError('Zero-length edge')
        endpoints.append([a.tolist(), b.tolist()])
        distances.append(d)
    if not distances:
        raise ValueError('The model graph contains no edges')
    return endpoints, np.asarray(distances)


def allocate_endpoints(keys, values, n_atoms):
    """A display allocation, not a separately estimated node attribution."""
    allocation = np.zeros(n_atoms)
    for (i, j, _), value in zip(keys, values, strict=True):
        allocation[i] += value / 2
        allocation[j] += value / 2
    return allocation


def frozen_module(name):
    manifest = json.loads((HERE/'vendor/manifest.json').read_text(encoding='utf-8'))
    path = HERE/'vendor'/name
    if sha(path) != manifest[name]['sha256']:
        raise ValueError(f'Frozen gating source hash mismatch: {name}')
    spec = importlib.util.spec_from_file_location('atomlens_file_' + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(args):
    # Set before importing torch or initializing CUDA. Existing jobs are separate processes.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    if args.model == 'mace-mp':
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=str(args.checkpoint.resolve()),
                              device=args.device, default_dtype='float64')
        calc.models[0].eval()
    else:
        from chgnet.model.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        torch.use_deterministic_algorithms(True)
        model = CHGNet.from_file(str(args.checkpoint.resolve()))
        model.eval()
        calc = CHGNetCalculator(model=model, use_device=args.device)
    return calc, dict(torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      torch_threads=torch.get_num_threads(),
                      device=args.device,
                      GPU_name=torch.cuda.get_device_name(0) if args.device == 'cuda' else None)


def compute(calc, atoms, model_name, levels, top_k):
    if model_name == 'mace-mp':
        mod = frozen_module('gating.py')
        data, ids = mod._batch_and_pair_info(calc, atoms)
        if len(ids) == 0:
            raise ValueError('The model graph contains no edges')
        keys = mod.canonical_pair_keys(ids, *mod.edge_index_shifts(data))
        _, _, graph_distances = mod.pair_distances(calc, atoms, ids)
        integrate = mod.edge_gate_integrated_gradients
        gater = mod.EdgeGater(calc)
        gated_energy = mod.mace_gated_energy
    else:
        mod = frozen_module('chgnet_gating.py')
        info = mod.chgnet_bond_info(calc, atoms)
        keys, graph_distances = info['keys'], info['distances']
        integrate = mod.chgnet_edge_gate_integrated_gradients
        gater = mod.ChgnetEdgeGater(calc)
        gated_energy = mod.chgnet_gated_energy
    endpoints, distances = edge_geometry(atoms, keys)
    atoms.calc = calc
    ungated = float(atoms.get_potential_energy())
    rows = []
    for n in levels:
        raw = integrate(calc, atoms, n_steps=n)
        values = np.asarray(raw['attribution'], dtype=float)
        if len(values) != len(keys) or not np.isfinite(values).all():
            raise ValueError('Invalid model gate attribution')
        delta = float(raw['energy_full']-raw['energy_closed'])
        residual = float(values.sum()-delta)
        rows.append(dict(points=n, attribution_eV=values.tolist(),
                         energy_full_eV=float(raw['energy_full']),
                         energy_closed_eV=float(raw['energy_closed']),
                         completeness_residual_eV=residual,
                         relative_residual=abs(residual)/max(abs(delta), 1.0)))
    fine = rows[-1]
    values = np.asarray(fine['attribution_eV'])
    k = min(top_k, len(keys))
    order = np.argsort(-abs(values), kind='stable')
    sets = {'attribution_top': order[:k].tolist(),
            'nearest': np.argsort(distances, kind='stable')[:k].tolist()}
    interventions = {}
    gater.install()
    try:
        for name, selected in sets.items():
            gate = np.ones(len(keys)); gate[selected] = 0
            deleted = gated_energy(calc, atoms, gater, gate)
            interventions[name] = dict(edge_ids=selected, energy_deleted_eV=deleted,
                                       signed_response_eV=fine['energy_full_eV']-deleted,
                                       signed_attribution_sum_eV=float(values[selected].sum()))
    finally:
        gater.remove()
    changes = [dict(coarse_points=a['points'], fine_points=b['points'],
                    max_edge_change_eV=float(np.max(np.abs(np.asarray(a['attribution_eV'])-b['attribution_eV']))))
               for a, b in zip(rows, rows[1:])]
    return dict(keys=keys, endpoints_A=endpoints, distances_A=distances.tolist(),
                attribution_eV=values.tolist(), ranking_edge_ids=order.tolist(), levels=rows,
                refinement_changes=changes, interventions=interventions,
                energy_ungated_eV=ungated,
                full_gate_vs_ungated_difference_eV=fine['energy_full_eV']-ungated,
                graph_vs_input_distance_max_difference_A=float(np.max(np.abs(graph_distances-distances))),
                endpoint_allocation_eV=allocate_endpoints(keys, values, len(atoms)).tolist(),
                numerical_check=dict(relative_residual_limit=1e-3,
                                     finest_completeness_passed=fine['relative_residual'] <= 1e-3,
                                     integration_error_bound_established=False))


def make_figure(atoms, result, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from ase.data import chemical_symbols
    from ase.data.colors import jmol_colors
    fig = plt.figure(figsize=(12, 5.4), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 1))
    ax = fig.add_subplot(grid[:, 0], projection='3d')
    points = atoms.positions
    ax.scatter(*points.T, c=jmol_colors[atoms.numbers], s=35, edgecolors='#444444', linewidths=.4)
    if atoms.pbc.any():
        corners = np.asarray(list(itertools.product([0, 1], repeat=3)))
        for i, a in enumerate(corners):
            for b in corners[i+1:]:
                if np.count_nonzero(a-b) == 1:
                    line = np.array([a, b]) @ atoms.cell.array
                    ax.plot(*line.T, color='#bbbbbb', linewidth=.7)
    ids = result['interventions']['attribution_top']['edge_ids']
    values = np.asarray(result['attribution_eV'])
    scale = max(abs(values).max(), 1e-30)
    for edge_id in ids:
        line = np.asarray(result['endpoints_A'][edge_id])
        color = '#b34d42' if values[edge_id] < 0 else '#2878a5'
        ax.plot(*line.T, color=color, linewidth=1+2*abs(values[edge_id])/scale)
        _, j, shift = result['keys'][edge_id]
        if any(shift):
            ax.scatter(*line[1], s=42, facecolors='none',
                       edgecolors=[jmol_colors[atoms.numbers[j]]], linewidths=1.5)
    ax.set(xlabel='x (Å)', ylabel='y (Å)', zlabel='z (Å)',
           title=f'{atoms.get_chemical_formula()} | top {len(ids)} periodic message edges')
    extent = np.ptp(np.asarray(result['endpoints_A']).reshape(-1, 3), axis=0)
    ax.set_box_aspect(np.maximum(extent, .1))
    legend = [Line2D([], [], marker='o', linestyle='', color='#444444',
                     markerfacecolor=jmol_colors[z], label=chemical_symbols[z])
              for z in sorted(set(atoms.numbers))]
    legend.append(Line2D([], [], marker='o', linestyle='', color='#666666',
                         markerfacecolor='none', label='Periodic image'))
    ax.legend(handles=legend, loc='upper left', fontsize=8, framealpha=.9)
    bar = fig.add_subplot(grid[0, 1])
    shown = result['ranking_edge_ids'][:16]
    bar.bar(range(len(shown)), values[shown], color=['#b34d42' if values[i] < 0 else '#2878a5' for i in shown])
    bar.set_xticks(range(len(shown)), [str(i) for i in shown], fontsize=8)
    bar.set(xlabel='Edge ID (full identities in CSV)', ylabel='Signed attribution (eV)')
    bar.axhline(0, color='#555555', linewidth=.6)
    conv = fig.add_subplot(grid[1, 1])
    levels = result['levels']
    conv.plot([r['points'] for r in levels], [abs(r['completeness_residual_eV']) for r in levels], 'o-', color='#2878a5')
    conv.set(xlabel='Integration points', ylabel='|Residual| (eV)')
    conv.set_yscale('symlog', linthresh=1e-12)
    fig.suptitle('Model message attribution | signed scores and numerical checks', fontsize=13)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def export(atoms, payload, out):
    result = payload['result']
    dump(out/'result.json', payload)
    with (out/'edges.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        w = csv.writer(handle)
        w.writerow(['rank', 'edge_id', 'i', 'j', 'element_i', 'element_j', 'image_x', 'image_y', 'image_z', 'distance_A', 'signed_attribution_eV'])
        symbols = atoms.get_chemical_symbols()
        for rank, edge_id in enumerate(result['ranking_edge_ids'], 1):
            i, j, shift = result['keys'][edge_id]
            w.writerow([rank, edge_id, i, j, symbols[i], symbols[j], *shift,
                        result['distances_A'][edge_id], result['attribution_eV'][edge_id]])
    annotated = atoms.copy(); annotated.calc = None
    annotated.new_array('message_endpoint_allocation_eV', np.asarray(result['endpoint_allocation_eV']))
    annotated.info['allocation_definition'] = 'Each signed edge score split equally between its two endpoints; not independent atomic attribution.'
    write(out/'attributed_structure.extxyz', annotated, format='extxyz')
    make_figure(atoms, result, out/'attribution.png')
    (out/'阅读说明.txt').write_text(
        '结构文件归因结果\n\n'
        'result.json 保存结构、模型文件哈希、运行环境、完整周期边及各档积分。\n'
        'edges.csv 按归因绝对值降序排列，保留带符号分数和周期镜像。\n'
        'attribution.png 显示前列周期边、带符号排名与积分完整性残差。\n'
        'attributed_structure.extxyz 的每原子值是边分数向两端各分配一半，仅用于显示。\n\n'
        '分数解释模型消息门控对能量的影响，不是真实键能。门全关通常也不是孤立原子状态。\n'
        '积分加和与删除所选边的响应是不同量，二者分别保存。积分加密差不是严格误差界。\n'
        '通过完整性检查不意味着物理正确、排序优于距离基线或已完成独立 DFT 验证。\n'
        'CIF 读入后的原子顺序以 result.json 为准；多帧文件必须指定 --frame。\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--structure', type=Path, required=True)
    parser.add_argument('--frame', type=int)
    parser.add_argument('--model', choices=['mace-mp', 'chgnet'], required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Explicit local pretrained model file')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--steps', type=int, nargs='+', default=[33, 65, 129])
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--out', type=Path, required=True, help='New output directory; existing directories are never overwritten')
    args = parser.parse_args(argv)
    if args.threads < 1 or args.top_k < 1 or min(args.steps) < 2:
        parser.error('threads/top-k must be positive and integration points >= 2')
    levels = sorted(set(args.steps))
    if any((levels[-1]-1) % (n-1) for n in levels):
        parser.error('Integration grids must nest in the finest grid')
    if not args.checkpoint.is_file():
        parser.error('Checkpoint file does not exist')
    try:
        atoms = load_structure(args.structure, args.frame)
        if args.model == 'chgnet' and not atoms.pbc.all():
            raise ValueError('CHGNet requires a fully periodic crystal')
        args.out.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    started = time.monotonic()
    try:
        calc, runtime = load_model(args)
        result = compute(calc, atoms, args.model, levels, args.top_k)
        payload = dict(schema_version=1, method='global-path message-gate integrated gradients',
                       model=args.model, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha(args.checkpoint),
                       source=str(args.structure.resolve()), source_sha256=sha(args.structure), frame=args.frame,
                       structure=dict(symbols=atoms.get_chemical_symbols(), positions_A=atoms.positions.tolist(),
                                      cell_A=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist()),
                       packages={name:importlib.metadata.version(name) for name in ['ase','numpy','torch','mace-torch','chgnet']
                                 if importlib.util.find_spec({'mace-torch':'mace'}.get(name,name)) is not None},
                       runtime=runtime, source_code_sha256=sha(__file__),
                       frozen_gating_sources=json.loads((HERE/'vendor/manifest.json').read_text()),
                       seconds=time.monotonic()-started, result=result)
        export(atoms, payload, args.out)
        dump(args.out/'completed.json', dict(artifacts={p.name:sha(p) for p in args.out.iterdir() if p.is_file()},
                                            numerical_check=result['numerical_check']))
        print(json.dumps(dict(output=str(args.out.resolve()), edges=len(result['keys']),
                              numerical_check=result['numerical_check'])))
        return 0 if result['numerical_check']['finest_completeness_passed'] else 3
    except Exception as exc:
        dump(args.out/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    sys.exit(main())
