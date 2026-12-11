"""Compare complete local/remote audits and retain every registered pair."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import zipfile

LEVELS = ['original', 'strict14', 'strict18']
FIELDS = ['energy_total_eV', 'forces_eV_per_A', 'stress_tension_positive_GPa']


def main(local, remote, archive, out):
    a, b = [json.loads(p.read_text()) for p in (local, remote)]
    skipped = {'at_utc', 'projection_archive_sha256'}
    assert {k: v for k, v in a.items() if k not in skipped} == {k: v for k, v in b.items() if k not in skipped}
    assert a['registered_cases'] == 24 and a['registered_comparisons'] == 276
    assert a['all_case_receipts_present'] and a['all_pairs_available']
    assert a['independently_replayed_cases'] == 24
    assert len(a['comparisons']) == 276
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read('manifest.json'))
        assert set(z.namelist()) == set(manifest) | {'manifest.json'}
        assert all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in manifest.items())
        capture = json.loads(z.read('capture.json'))
        protocol = json.loads(z.read('results/qe_mpi_scf_sensitivity_20261119/protocol.json'))
    meta = {c['name']: c for c in protocol['cases']}
    ranges, iterations, matching = {}, {}, {}
    for level in LEVELS:
        rows = [q for q in a['comparisons'] if q['same_threshold'] and meta[q['left']]['level'] == level]
        assert len(rows) == 28 and all(q['available'] for q in rows)
        ranges[level] = {}
        for category, same in [('repeat', True), ('cross_layout', False)]:
            selected = [q for q in rows if q['same_layout'] == same]
            ranges[level][category] = dict(total=len(selected), all_EFS_passed=sum(q['passed'] for q in selected),
                fields={field: dict(min=min(q['differences'][field] for q in selected),
                                    max=max(q['differences'][field] for q in selected),
                                    passed=sum(q['differences'][field] <= 1e-7 for q in selected)) for field in FIELDS})
        iterations[level] = {name: dict(iterations=row['value']['iterations'], estimated_SCF_energy_error_Ry=row['value']['residual_Ry'])
                             for name, row in a['cases'].items() if meta[name]['level'] == level}
        assert len(iterations[level]) == 8
    for left, right in [('original', 'strict14'), ('strict14', 'strict18'), ('original', 'strict18')]:
        lv = {q['left'].split('__', 1)[1] + '__' + q['right'].split('__', 1)[1]: q for q in a['comparisons']
              if q['same_threshold'] and not q['same_layout'] and meta[q['left']]['level'] == left}
        rv = {q['left'].split('__', 1)[1] + '__' + q['right'].split('__', 1)[1]: q for q in a['comparisons']
              if q['same_threshold'] and not q['same_layout'] and meta[q['left']]['level'] == right}
        assert set(lv) == set(rv) and len(lv) == 24
        matching[left + '_to_' + right] = {
            field: [dict(pair=key, before=lv[key]['differences'][field], after=rv[key]['differences'][field],
                         before_over_after=lv[key]['differences'][field] / rv[key]['differences'][field]
                         if rv[key]['differences'][field] else None) for key in lv] for field in FIELDS}
    cross_threshold = [q for q in a['comparisons'] if not q['same_threshold']]
    assert len(cross_threshold) == 192
    comparison = dict(all_scientific_fields_equal=True, excluded_fields=sorted(skipped),
        reason='Audit timestamps and time-dependent temporary ZIP container hashes differ. Original archive and all member hashes verified.',
        local_projection_archive_sha256=a['projection_archive_sha256'], remote_projection_archive_sha256=b['projection_archive_sha256'])
    result = dict(capture_utc=capture['at_utc'], archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        local_audit_sha256=hashlib.sha256(local.read_bytes()).hexdigest(), remote_audit_sha256=hashlib.sha256(remote.read_bytes()).hexdigest(),
        registered_cases=24, independently_replayed_cases=24, registered_pairs=276, all_pairs_available=True,
        cross_environment=comparison, per_threshold=ranges, iterations=iterations, matched_reduction=matching,
        across_threshold=dict(count=192, passed=sum(q['passed'] for q in cross_threshold),
                              failed=sum(not q['passed'] for q in cross_threshold)),
        scope='Complete fixed-fixture SCF threshold sensitivity. Different thresholds remain distinct calculations. '
              'Does not establish physical accuracy, unique cause, large-cell capacity or acceptance of the separate three-material panel.')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'complete_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    when = datetime.datetime.fromisoformat(capture['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    lines = ['CsPbI3：三档 SCF 阈值完整核验', '', f'证据截止：{when:%Y-%m-%d %H:%M:%S} JST。',
             '全部 24 个案例、276 个配对完成独立重放，原始失败判定全部保留。', '',
             '固定五原子畸变结构、k2、40/320 Ry、FFTW ESTIMATE、每 MPI 进程一线程。',
             '每档四种布局 (1,1)、(2,1)、(2,2)、(4,2)，各两次独立启动；括号为 MPI 进程数与 k 点池数。',
             '原绝对容差：总能量 1e-7 eV、最大力分量 1e-7 eV/Å、最大应力分量 1e-7 GPa。', '',
             '阈值/Ry | 同布局重复通过/4 | 跨布局三项均通过/24 | 最大总能量差/eV | 最大力差/(eV/Å) | 最大应力差/GPa']
    for level, label in zip(LEVELS, ['1e-10', '1e-14', '1e-18']):
        v = ranges[level]; fields = v['cross_layout']['fields']
        lines.append(f"{label} | {v['repeat']['all_EFS_passed']}/4 | {v['cross_layout']['all_EFS_passed']}/24 | " +
                     ' | '.join(f"{fields[f]['max']:.12g}" for f in FIELDS))
    lines += ['', '计算收敛估计量与迭代次数：', '案例 | SCF 迭代次数 | XML 保存的能量误差估计量/Ry']
    for level in LEVELS:
        for name, v in iterations[level].items():
            lines.append(f"{name} | {v['iterations']} | {v['estimated_SCF_energy_error_Ry']:.12g}")
    lines += ['', '术语与结论边界',
              'QE 的 conv_thr 用于 SCF 能量误差估计量的收敛判断，采用总量而非每原子口径；不是力、应力的误差上界。',
              '官方参数定义：https://www.quantum-espresso.org/Doc/INPUT_PW.html （ELECTRONS / conv_thr；2026-11-19 检索）',
              '因此，本次用独立 E/F/S 配对容差验收，并没有把 1e-18 Ry 宣称为真实总能量或力的绝对准确度。',
              'XML 数值用于精细比较，文本输出只按其打印舍入范围核对。零差值表示保存值相同。',
              '84 个同阈值配对与 192 个跨阈值配对全部保留；它们共享计算，不能当作 276 个独立材料样本。',
              '此结果只支持该小体系与已测设置的数值一致性。原 Sr/La 并行面板、独立 DFT、NPT 时长/尺寸核验和资源验收继续。',
              '不能据此定位唯一误差根因、宣称磁性体系通过或证明正式大超胞生产可用。', '',
              '原始归档 SHA-256：' + result['archive_sha256'],
              '两端除审计时间和临时 ZIP 容器哈希外，全部科学核验字段一致；原始归档和各成员哈希已核对。']
    (out / '三档阈值完整结果.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'capture_utc': result['capture_utc'], 'per_threshold': ranges,
                      'across_threshold': result['across_threshold']}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for key in ['local', 'remote', 'archive', 'output']:
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    main(args.local, args.remote, args.archive, args.output)
