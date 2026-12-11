"""Export all 672 audited cases to one offline periodic-structure browser."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import zipfile
from plot_attribution_path_audit_20261119 import load_complete, OLD, PANEL

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHA = '7cef21638b40db19a0b08d99de48a4c7d084078a319a4d4905f0dee255e0dc6a'
sha = lambda b: hashlib.sha256(b).hexdigest()


def periodic_vector(positions, cell, key):
    i, j, shift = key
    if not (0 <= i < len(positions) and 0 <= j < len(positions)):
        raise ValueError('Edge atom identity outside structure')
    if len(shift) != 3 or any(not isinstance(x, int) for x in shift):
        raise ValueError('Noninteger periodic image')
    return [positions[j][a]-positions[i][a]+sum(shift[k]*cell[k][a] for k in range(3)) for a in range(3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT/'artifacts/physical-study-20261117/attribution_path_full_audit_completed_20261119.zip')
    parser.add_argument('--sha256', default=DEFAULT_SHA)
    parser.add_argument('--output', type=Path, default=ROOT/'report/output/interactive/atomlens_attribution_20261119')
    args = parser.parse_args()
    assert not args.output.exists(), 'Preserve previous visualizations; choose a new output directory'
    rows, models, evidence = load_complete(args.archive, args.sha256)
    by_file = {r['file']: r for r in rows}
    structures, graphs, cases, graph_indices = [], [], [], {}
    max_distance_error = 0.
    with zipfile.ZipFile(args.archive) as z:
        protocol = json.loads(z.read(OLD+'protocol.json'))
        assert [s['index'] for s in protocol['panel']] == list(range(42))
        for s in protocol['panel']:
            structure = s['structure']
            positions = [v['xyz'] for v in structure['sites']]
            assert len(positions) == s['n_atoms']
            assert structure['lattice']['pbc'] == [True, True, True]
            assert all(len(v['species']) == 1 and v['species'][0]['occu'] == 1 for v in structure['sites'])
            cell = structure['lattice']['matrix']
            for site in structure['sites']:
                for a in range(3):
                    assert abs(sum(site['abc'][k]*cell[k][a] for k in range(3))-site['xyz'][a]) <= 1e-9
            structures.append(dict(index=s['index'], formula=s['formula'], source_id=s['source_id'], stratum=s['stratum'],
                                   source_file=s['source_file'], positions=positions, cell=cell,
                                   symbols=[v['species'][0]['element'] for v in structure['sites']]))
        for filename in sorted(by_file):
            old_raw, new_raw = z.read(OLD+'cases/'+filename), z.read(PANEL+'cases/'+filename)
            old, new = json.loads(old_raw), json.loads(new_raw)
            audited = by_file[filename]
            structure = structures[old['sample']]
            assert old['n_atoms'] == len(structure['symbols'])
            assert old['source_id'] == new['source_id'] == structure['source_id']
            assert old['formula'] == new['formula'] == structure['formula']
            assert old['model_name'] == new['model'] == audited['model']
            assert len(old['keys']) == len(old['distances_A']) == len(old['attribution'])
            keys = [tuple([key[0], key[1], *key[2]]) for key in old['keys']]
            assert len(keys) == len(set(keys))
            assert all(math.isfinite(v) for v in old['attribution']+old['distances_A'])
            graph = dict(sample=old['sample'], keys=old['keys'], distances=old['distances_A'])
            graph_hash = sha(json.dumps(graph, sort_keys=True).encode())
            if graph_hash not in graph_indices:
                for key, distance in zip(graph['keys'], graph['distances']):
                    vector = periodic_vector(structure['positions'], structure['cell'], key)
                    error = abs(math.sqrt(math.fsum(v*v for v in vector))-distance)
                    max_distance_error = max(max_distance_error, error)
                    assert error <= 1e-9, (old['sample'], key, error)
                graph_indices[graph_hash] = len(graphs)
                graphs.append(graph)
            sets = new['prior']['sets']
            assert sets['top'] == sorted(range(len(keys)), key=lambda i: -abs(old['attribution'][i]))[:10]
            assert sets['nearest'] == sorted(range(len(keys)), key=lambda i: old['distances_A'][i])[:10]
            for name in ['top', 'nearest']:
                assert len(set(sets[name])) == 10
                for field in ['global_sum_33_eV', 'global_sum_65_eV', 'global_sum_129_eV', 'signed_endpoint_response_eV',
                              'global_minus_endpoint_129_eV', 'global_change_65_to_129_eV', 'deletion_closure_absolute_eV']:
                    assert math.isfinite(audited['selected'][name][field])
            cases.append(dict(sample=old['sample'], model=new['model'], graph=graph_indices[graph_hash],
                              scores=old['attribution'], integration_points=old['integration_points'], sets=sets,
                              metrics=audited['selected'], replay_pass=audited['original_replay_passed'],
                              closure_pass=audited['finest_path_closures_passed'],
                              original_sha256=sha(old_raw), refined_sha256=sha(new_raw)))
    assert len(cases) == 672 and {(c['sample'], c['model']) for c in cases} == {(s, m) for s in range(42) for m in models}
    definitions = dict(periodic_vector='r_j + sum_k(S_k * cell_k) - r_i; zero-based atom indices',
                       individual_scores='Original per-edge global path attribution at the stored 33/65/129-point grid. No finer individual scores are inferred.',
                       selection='Original stable top-10 absolute scores and shortest-distance-10, unchanged under refinement.',
                       aggregate_metrics='Independent reduction of stored 33/65/129-point global and deletion paths.',
                       scope='Fixed model-computation responses; not bond energies, physical causality or independently sampled 672 materials.')
    payload = dict(schema='atomlens.periodic-attribution-viewer.v1', materials=['SrMnO3', 'LaMnO3', 'CsPbI3'], models=models,
                   structures=structures, graphs=graphs, cases=cases, evidence=evidence, definitions=definitions)
    template = ROOT/'templates/attribution_viewer.html'
    text = template.read_text(encoding='utf-8')
    assert text.count('__ATOMLENS_PAYLOAD__') == 1
    data = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    html = text.replace('__ATOMLENS_PAYLOAD__', data)
    args.output.mkdir(parents=True)
    (args.output/'index.html').write_text(html, encoding='utf-8')
    receipt = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), archive_sha256=args.sha256,
                   archive_members=evidence['archive_members'], complete_matrix_cases=672, structures=42, models=16,
                   unique_graph_records=len(graphs), all_periodic_distances_checked=True, max_periodic_distance_error_A=max_distance_error,
                   scores_exported=sum(len(c['scores']) for c in cases), all_original_selections_reproduced=True,
                   html_sha256=sha((args.output/'index.html').read_bytes()), payload_sha256=sha(data.encode()),
                   builder_sha256=sha(Path(__file__).read_bytes()), template_sha256=sha(template.read_bytes()),
                   browser_review_complete=False, numerical_failures_omitted=False, physical_validation_complete=False)
    (args.output/'build_checks.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    (args.output/'阅读说明.txt').write_text('AtomLens 原子级归因浏览器\n\n双击 index.html 即可离线查看，无需安装或登录。\n覆盖全部 16 份 MACE 系列原权重、42 个外部结构及 672 组原结果，没有新增模型预测。\n选择材料、结构和模型；拖动结构旋转，滚轮缩放；点击表中原子对定位周期边。\n可以切换两套前十边或其并集，筛选元素/原子编号，导出当前完整边数据或结构图。\n逐边值使用原积分网格，集合统计使用独立核验的细化路径；界面分别标明，两者不可混用。\n跨胞边使用原周期位移和原子身份，所有显示距离已逐项核对。半透明原子是相邻晶胞周期像。\n\n这些归因是模型计算量，不是化学键能。672 组共享结构和权重，不构成 672 个独立材料样本。\n完整原始证据包 SHA-256：'+args.sha256+'\n\n重建：python experimental/attribution/build_attr_viewer.py --output report/output/interactive/rebuilt_viewer\n使用同一项目中的完整归档、冻结积分核验器及 templates/attribution_viewer.html；输出目录须不存在。\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
