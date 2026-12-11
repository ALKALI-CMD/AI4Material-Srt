"""Freeze and independently replay a complete or partial 24-case MPI panel.

No solver launch or mutation of an upstream file. Every one of the 84 pairs
remains represented. Successful cases are replayed from raw bytes by the
separately frozen XML/text reader; failed driver records are retained without
pretending their unavailable predictions passed an independent decoder.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import io
import itertools
import json
import re
import sys
import zipfile
import numpy as np
import verify_mpi_fftw_raw_case_20261119 as raw_reader

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/qe_mpi_fftw_20261119'
PREFIX = 'results/qe_mpi_fftw_20261119/'
PROTOCOL_SHA = 'ca02a93f68ff7d40cff0f97115103ddf547594d50afe44d1158233e15b41a227'
READER_SHA = '20bace57500ba21fe905f80c6df3c7065d6b4869a6e9c16ba00079fb93282371'
SYSTEMS = ('CsPbI3_black', 'SrMnO3', 'LaMnO3')
LIMIT = 1e-7
sha = lambda data: hashlib.sha256(data).hexdigest()
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


class MemoryArchive(io.BytesIO):
    def read_bytes(self):
        return self.getvalue()


def packed(files):
    data = MemoryArchive()
    with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, value in files.items():
            z.writestr(name, value)
        z.writestr('manifest.json', json.dumps({n: sha(v) for n, v in files.items()}, indent=2))
    data.seek(0)
    return data


def contract(p):
    expected = {(s, r, k, t) for s in SYSTEMS for r, k in [(1, 1), (2, 1), (2, 2), (4, 2)] for t in [1, 2]}
    cases = p['cases']
    if len(cases) != 24 or {(c['system'], c['MPI_ranks'], c['pools'], c['repeat']) for c in cases} != expected:
        raise ValueError('The full original 24-case matrix is required')
    if len({c['name'] for c in cases}) != 24:
        raise ValueError('Duplicate case name')
    for c in cases:
        if c['folder'] != PREFIX.rstrip('/') + '/' + c['name'] or c['kmesh'] != [2, 2, 2] or c['OMP_threads'] != 1:
            raise ValueError('Input destination, k mesh or thread count changed')
    expected_pairs = {(s, *sorted([a['name'], b['name']])) for s in SYSTEMS
                      for a, b in itertools.combinations([c for c in cases if c['system'] == s], 2)}
    pairs = p['comparisons']
    if len(pairs) != 84 or {(x['system'], *sorted([x['left'], x['right']])) for x in pairs} != expected_pairs:
        raise ValueError('All 84 distinct within-material pairs are required')
    if p['absolute_EFS_and_moment_limit'] != LIMIT:
        raise ValueError('Original numerical tolerance changed')


def actual(handle):
    folder = Path('/proc') / str(handle['pid'])
    try:
        fields = (folder / 'stat').read_text().split(') ', 1)[1].split()
        cmd = [x.decode() for x in (folder / 'cmdline').read_bytes().split(b'\0') if x]
    except FileNotFoundError:
        return dict(live=False, state='missing')
    return dict(live=fields[0] not in ('Z', 'X') and int(fields[19]) == handle['start_ticks'] and cmd == handle['command'],
                state=fields[0], start_ticks=int(fields[19]), command=cmd)


def difference(a, b, system):
    shapes = dict(energy_total_eV=(), forces_eV_per_A=(5 if system == SYSTEMS[0] else 10, 3), stress_tension_positive_GPa=(3, 3))
    if system != SYSTEMS[0]:
        shapes.update(hubbard_3d_moment_muB=(2,), total_magnetization_muB=())
    if set(a) != set(shapes) or set(b) != set(shapes):
        raise ValueError('Prediction fields differ')
    result = {}
    for key, shape in shapes.items():
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != shape or y.shape != shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Invalid full prediction array')
        result[key] = float(abs(x - y).max())
    return result


def reduce(p, cases, terminal):
    contract(p)
    expected = {c['name']: c for c in p['cases']}
    if set(cases) - set(expected):
        raise ValueError('Unregistered case')
    rows = []
    for pair in p['comparisons']:
        left, right = pair['left'], pair['right']
        a, b = cases.get(left), cases.get(right)
        same = (expected[left]['MPI_ranks'], expected[left]['pools']) == (expected[right]['MPI_ranks'], expected[right]['pools'])
        common = dict(pair, kind='same_layout_repeat' if same else 'cross_layout')
        if a is None or b is None:
            rows.append(dict(common, available=False, state='missing_after_worker_terminal' if terminal else 'pending', passed=False if terminal else None))
        elif a['state'] != 'independently_replayed' or b['state'] != 'independently_replayed':
            rows.append(dict(common, available=False, state='unavailable_failed_case', passed=False))
        else:
            d = difference(a['value']['prediction'], b['value']['prediction'], pair['system'])
            rows.append(dict(common, available=True, state='compared', differences=d, passed=all(v <= LIMIT for v in d.values())))
    counts = {}
    for s in SYSTEMS:
        counts[s] = {}
        for kind in ['same_layout_repeat', 'cross_layout']:
            chosen = [v for v in rows if v['system'] == s and v['kind'] == kind]
            counts[s][kind] = dict(expected=len(chosen), available=sum(v['available'] for v in chosen),
                                   passed=sum(v['passed'] is True for v in chosen),
                                   failed=sum(v['passed'] is False for v in chosen), pending=sum(v['passed'] is None for v in chosen))
    all_present = len(cases) == 24
    return dict(comparisons=rows, comparison_counts_by_material_and_kind=counts,
                registered_cases=24, registered_comparisons=84, present_case_receipts=len(cases),
                independently_replayed_cases=sum(v['state'] == 'independently_replayed' for v in cases.values()),
                all_case_receipts_present=all_present, all_pairs_available=all(v['available'] for v in rows),
                numerical_panel_passed=all_present and all(v['passed'] is True for v in rows),
                source_worker_terminal=terminal)


def audit(files, terminal):
    p = json.loads(files[PREFIX + 'protocol.json'])
    assert sha(files[PREFIX + 'protocol.json']) == PROTOCOL_SHA
    contract(p)
    assert sha(Path(raw_reader.__file__).read_bytes()) == READER_SHA
    states = {}
    for case in p['cases']:
        folder = case['folder'] + '/'; key = folder + 'completed.json'
        if key not in files:
            continue
        receipt = json.loads(files[key])
        assert receipt['case'] == case['name']
        for name, digest in receipt['artifacts_sha256'].items():
            assert sha(files[folder + name]) == digest
        if receipt['exit_code'] != 0 or not receipt['passed_decode']:
            raw = files[folder + 'pw.out'].decode(errors='replace')
            states[case['name']] = dict(state='driver_failure_retained', exit_code=receipt['exit_code'],
                driver_passed_decode=receipt['passed_decode'], driver_error=receipt.get('error'),
                raw_fatal_markers=re.findall(r'Error in routine[^\n]*|convergence NOT achieved[^\n]*|Maximum CPU time exceeded[^\n]*', raw),
                receipt_sha256=sha(files[key]),
                scope='Failed driver record retained as unavailable; no independent prediction or root-cause claim.')
            continue
        selected = {PREFIX + 'protocol.json': files[PREFIX + 'protocol.json']}
        selected.update({n: v for n, v in files.items() if n.startswith(folder)})
        try:
            replay = raw_reader.verify(packed(selected))
            assert replay['replayed_cases'] == 1
            states[case['name']] = dict(state='independently_replayed', value=replay['cases'][0],
                                       receipt_sha256=sha(files[key]), projected_archive_sha256=replay['archive_sha256'])
        except Exception as error:
            states[case['name']] = dict(state='independent_replay_failed', error=repr(error), receipt_sha256=sha(files[key]))
    result = reduce(p, states, terminal)
    result.update(at_utc=now(), protocol_sha256=PROTOCOL_SHA, raw_reader_sha256=READER_SHA, cases=states,
                  scope='All 24 cases and 84 pairs remain represented. Successful raw outputs independently replayed; driver failures retained as unavailable, not independently decoded physical predictions. Partial snapshots do not certify the final matrix, multi-node resources, physical convergence or production capacity.')
    end_key = PREFIX + 'completed.json'
    if end_key in files:
        end = json.loads(files[end_key]); assert terminal
        assert end['complete'] and end['expected_cases'] == 24 and end['expected_comparisons'] == 84
        expected = {(x['system'], x['left'], x['right']): x for x in end['comparisons']}
        matched = []
        for v in result['comparisons']:
            source = expected[(v['system'], v['left'], v['right'])]
            matched.append(v['available'] == source['available'] and v['passed'] == source.get('passed')
                           and (not v['available'] or v['differences'] == source['differences']))
        result['original_final_decisions_reproduced'] = all(matched) and result['numerical_panel_passed'] == end['passed']
    return result


def capture(name):
    if not re.fullmatch('[A-Za-z0-9_]+', name):
        raise ValueError('Snapshot name must be a simple relative label')
    out = ROOT / 'results/qe_mpi_fftw_audit_20261119' / name
    if out.exists():
        raise FileExistsError('Snapshot is immutable')
    assert sha(Path(raw_reader.__file__).read_bytes()) == READER_SHA
    files = {}
    def take(path):
        files[str(path.relative_to(ROOT))] = path.read_bytes()
    take(SOURCE / 'protocol.json'); p = json.loads(files[PREFIX + 'protocol.json'])
    assert sha(files[PREFIX + 'protocol.json']) == PROTOCOL_SHA; contract(p)
    for n, digest in p['sources_sha256'].items():
        assert sha((ROOT / 'experimental/.original' / n).read_bytes()) == digest
    take(SOURCE / 'launch.json'); handle = json.loads(files[PREFIX + 'launch.json'])
    live_before = actual(handle)
    for case in p['cases']:
        folder = ROOT / case['folder']
        if not (folder / 'completed.json').exists():
            continue
        for n in ['completed.json', 'input.in', 'pw.out', 'process.json', 'scratch/reference.save/data-file-schema.xml']:
            f = folder / n
            if f.exists(): take(f)
        for pattern in ['rank_*.json', 'plans_rank*.jsonl']:
            for f in folder.glob(pattern): take(f)
    live_after = actual(handle)
    live_ranks = []
    for case in p['cases']:
        for rp in (ROOT / case['folder']).glob('rank_*.json'):
            rank = json.loads(rp.read_bytes())
            state = actual(dict(pid=rank['pid'], start_ticks=rank['start_ticks'], command=rank['qe_command']))
            if state['live']:
                live_ranks.append(dict(case=case['name'], rank=rank['rank'], pid=rank['pid'], state=state))
    terminal = not live_before['live'] and not live_after['live'] and not live_ranks
    if terminal:
        for n in ['completed.json', 'failure.json', 'archive_receipt.json']:
            if (SOURCE / n).exists(): take(SOURCE / n)
    result = audit(files, terminal)
    result['worker_observations'] = dict(before=live_before, after=live_after, live_QE_ranks=live_ranks)
    out.mkdir(parents=True)
    result_raw = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    (out / 'completed.json').write_bytes(result_raw)
    files[str((out / 'completed.json').relative_to(ROOT))] = result_raw
    for path in [Path(__file__), Path(raw_reader.__file__), ROOT / 'experimental/dft/test_qe_mpi_fftw_panel_audit.py']:
        take(path)
    archive = packed(files).read_bytes(); (out / 'evidence.zip').write_bytes(archive)
    receipt = dict(at_utc=now(), archive_sha256=sha(archive), archive_bytes=len(archive), members=len(files),
                   present_case_receipts=result['present_case_receipts'], independently_replayed_cases=result['independently_replayed_cases'],
                   numerical_panel_passed=result['numerical_panel_passed'], source_worker_terminal=terminal,
                   comparison_counts_by_material_and_kind=result['comparison_counts_by_material_and_kind'])
    (out / 'archive_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--snapshot', required=True)
    capture(parser.parse_args().snapshot)
