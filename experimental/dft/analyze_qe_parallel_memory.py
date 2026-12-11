"""Calibrated, partial QE array estimates; no SCF or production changes.

Evaluate the full 18-panel cubic fixture matrix under four MPI layouts and
two I/O policies. A sum of per-rank estimates is not a measured node peak.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import zipfile

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / 'releases/qe_capacity_20261119'
OUT = ROOT / 'releases/qe_parallel_memory_20261119'
ARCHIVE = ROOT / 'releases/mpi_fftw_Sr_first_pair_20261119/evidence.zip'
CAP_SHA = '7a71e085700c21772ab99f65b49c37a5b160d6c65bec1996cdebaed0e95fa151'
ARCHIVE_SHA = 'd40e48448ead011a61dac91e946b31e0d2fcc7471ac467dc50625a6d34c30f13'
LAYOUTS = [(1, 1), (2, 1), (2, 2), (4, 2)]
MIB = 1024**2
GIB = 1024**3
SOURCES = {
    'PW/src/memory_report.f90': '4ae04cebad5c4eb285a068dc6abf8f032ce75c4d483ad420d32051f264dd0051',
    'PW/src/input.f90': 'bbfe23ac73ccd363812dfd1fb2d6b1784db7e2d430d7a18df177108d3ea4d85a',
    'PW/src/setup.f90': '0768adedf9691ceb0092a3bebf7f889cb436d60e5efc42c7a3c45f8e9e2be4dd',
    'PW/src/set_kup_and_kdw.f90': 'eb311296d3e93e5f704e632332fd06960e022af1976663d9d63fb58c470334ac',
    'PW/src/divide_et_impera.f90': '2d9301ecb82d99c47c32d0d19c2f4dea9ddb558bc66d409ebd33be61bccba47a',
    'Modules/mp_pools.f90': '5c5a63444e656a28534d4c154530fac49cf33eea01c76e4d7ced060f54fc7cf0',
    'Modules/input_parameters.f90': '0a871234d0983b2203c1e3550a1711cdf43cbc2145ce3d4e6f3285f814336f56',
    'Modules/read_namelists.f90': 'dacf74da652b2a07b22e27b383c828885f58078287a84143feb5a6c224b9f7ea',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def estimate(volume, cutoff, bands, kspin_points, ranks, pools, disk_io):
    require(all(math.isfinite(x) and x > 0 for x in [volume, cutoff]), 'Invalid volume or cutoff')
    require(all(type(x) is int and x > 0 for x in [bands, kspin_points, ranks, pools]), 'Positive integer dimensions required')
    require(ranks % pools == 0 and pools <= kspin_points, 'Invalid pool layout')
    require(disk_io in ['minimal', 'medium'], 'I/O policy outside this analysis')
    # Same ordering and integer truncation as the pinned QE 7.5 sources.
    # LSDA spin doubling has already happened before divide_et_impera.
    npw_global = math.floor(volume * cutoff**1.5 / (6 * math.pi**2) + .5)
    ranks_per_pool = ranks // pools
    npw_local = npw_global // ranks_per_pool
    require(npw_local > 0, 'Empty estimated plane-wave basis')
    single = 16 * bands * npw_local
    q, rem = divmod(kspin_points, pools)
    pool_rows = []
    for pool in range(pools):
        local_k = q + (pool < rem)
        multiplier = 1 if disk_io == 'medium' or local_k == 1 else local_k + 1
        wfc = single * multiplier
        # david=2; psi, hpsi, and spsi each have 2*nbnd columns, okvan=True.
        workspace = 6 * single
        pool_rows.append(dict(pool=pool, local_kspin_points=local_k,
            ranks=ranks_per_pool, single_wfc_per_rank_bytes=single,
            buffered_wfc_per_rank_bytes=wfc, each_Davidson_array_per_rank_bytes=2*single,
            selected_Davidson_workspace_per_rank_bytes=workspace,
            partial_arrays_per_rank_bytes=wfc+workspace))
    per_rank = [p['partial_arrays_per_rank_bytes'] for p in pool_rows]
    return dict(estimated_global_plane_waves=npw_global, estimated_local_plane_waves=npw_local,
        ranks_per_pool=ranks_per_pool, pool_rows=pool_rows,
        max_rank_partial_arrays_bytes=max(per_rank),
        sum_rank_partial_arrays_bytes=sum(per_rank)*ranks_per_pool,
        sum_rank_wfc_buffer_bytes=sum(p['buffered_wfc_per_rank_bytes'] for p in pool_rows)*ranks_per_pool,
        sum_rank_selected_Davidson_workspace_bytes=workspace*ranks,
        sum_is_component_estimate_not_measured_peak=True)


def header_calibration(header, magnetic, ranks, pools, label, recorded_disk_io=None):
    def number(pattern):
        match = re.search(pattern, header)
        require(match is not None, 'Missing calibration header field: '+pattern)
        return float(match.group(1))
    args = dict(volume=number(r'unit-cell volume\s*=\s*([\d.]+)'),
        cutoff=number(r'kinetic-energy cutoff\s*=\s*([\d.]+)'),
        bands=int(number(r'number of Kohn-Sham states\s*=\s*(\d+)')),
        kspin_points=int(number(r'number of k points\s*=\s*(\d+)'))*(2 if magnetic else 1),
        ranks=ranks, pools=pools, disk_io='minimal')
    result = estimate(**args)
    rank0 = result['pool_rows'][0]
    fields = {'wfc': rank0['single_wfc_per_rank_bytes'],
        'wfc (w. buffer)': rank0['buffered_wfc_per_rank_bytes'],
        **{name: rank0['each_Davidson_array_per_rank_bytes'] for name in ['psi', 'hpsi', 'spsi']}}
    printed = {name: number(r'Dynamical RAM for\s+'+re.escape(name)+r':\s*([\d.]+) MB') for name in fields}
    errors = {name: abs(size/MIB-printed[name]) for name, size in fields.items()}
    require(all(error <= .005001 for error in errors.values()), 'Printed-header calibration failed: '+label)
    return dict(label=label, input=args, recorded_disk_io=recorded_disk_io,
        calibration_io_regime='io_level <= 0; low and minimal share this WFC-buffer formula', reported_MiB=printed,
        recomputed_bytes=fields, rounding_errors_MiB=errors,
        all_five_fields_within_print_precision=True,
        scope='Reproduction of program estimates on the reporting rank; not measured allocations.')


def analyze():
    source_files = {}
    for rel, digest in SOURCES.items():
        path = OUT/'sources'/Path(rel).name
        if not path.exists():
            path = CAP/'sources'/Path(rel).name
        require(sha(path.read_bytes()) == digest, 'QE source pin mismatch: '+rel)
        source_files[rel] = dict(path=path.relative_to(ROOT).as_posix(), sha256=digest)
    source = lambda name: (ROOT/source_files[name]['path']).read_text(encoding='utf-8')
    require('diago_david_ndim = 2' in source('Modules/read_namelists.f90'), 'PW namelist default changed')
    require('nbndx = david * nbnd' in source('PW/src/setup.f90'), 'Davidson width changed')
    require(sha((CAP/'completed.json').read_bytes()) == CAP_SHA, 'Capacity fixture report changed')
    require(sha(ARCHIVE.read_bytes()) == ARCHIVE_SHA, 'MPI evidence archive changed')
    cap = json.loads((CAP/'completed.json').read_text(encoding='utf-8'))
    calibration = []
    for system, row in cap['calibration'].items():
        raw = (CAP/'calibration'/(system+'_header.txt')).read_bytes()
        require(sha(raw) == row['header_sha256'], 'Original calibration header changed')
        calibration.append(header_calibration(raw.decode(), system!='CsPbI3_black', 1, 1, system+'__40_atoms'))
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest = json.loads(z.read('manifest.json'))
        require(len(z.namelist())==len(set(z.namelist())), 'Duplicate ZIP member')
        require(set(z.namelist())==set(manifest)|{'manifest.json'} and z.testzip() is None, 'ZIP inventory/CRC failure')
        files = {n:z.read(n) for n in manifest}
        for name, expected in manifest.items():
            require(sha(files[name])==expected, 'MPI member digest mismatch')
    proto = json.loads(files['results/qe_mpi_fftw_20261119/protocol.json'])
    for case in proto['cases']:
        prefix = case['folder']+'/'
        if prefix+'pw.out' not in files:
            continue
        raw_input = files[prefix+'input.in']
        require(sha(raw_input)==case['input_sha256'], 'Original input changed')
        text = raw_input.decode().lower()
        io_match = re.search(r"disk_io\s*=\s*'(low|minimal)'",text)
        require(io_match is not None, 'Calibration I/O outside in-memory buffer regime')
        require('diago_david_ndim' not in text, 'Custom Davidson width not supported')
        if 'diagonalization' in text:
            require(re.search(r"diagonalization\s*=\s*'david'",text) is not None, 'Different diagonalizer')
        header = files[prefix+'pw.out'].decode().split('Self-consistent Calculation',1)[0]
        calibration.append(header_calibration(header,case['system']!='CsPbI3_black',case['MPI_ranks'],case['pools'],case['name'],io_match.group(1)))
    require(len(calibration)==13, 'Expected 3 capacity and 10 MPI calibration headers')
    cases = cap['rows']
    require(len(cases)==18 and len({(r['system'],r['case']) for r in cases})==18, 'Full matrix lost')
    rows = []
    visible = cap['machine']['visible_host_memory_bytes']
    for original in cases:
        base = dict(volume=original['volume_bohr3'],cutoff=original['cutoff_Ry'],bands=original['bands'],kspin_points=original['kspin_points'])
        baseline = estimate(**base,ranks=1,pools=1,disk_io='minimal')
        require(baseline['sum_rank_wfc_buffer_bytes']==original['buffered_wfc_bytes'], 'Original capacity estimate changed')
        for ranks,pools in LAYOUTS:
            for io in ['minimal','medium']:
                result = estimate(**base,ranks=ranks,pools=pools,disk_io=io)
                rows.append(dict(system=original['system'],case=original['case'],atoms=original['atoms'],
                    volume_bohr3=base['volume'],cutoff_Ry=base['cutoff'],bands=base['bands'],
                    kmesh=original['kmesh'],kspin_points=base['kspin_points'],
                    MPI_ranks=ranks,pools=pools,disk_io=io,**result,
                    component_sum_exceeds_recorded_visible_memory=result['sum_rank_partial_arrays_bytes']>visible,
                    production_runtime_validated=False))
    require(len(rows)==144, 'Missing layout/I/O scenario')
    counts = {io:sum(r['component_sum_exceeds_recorded_visible_memory'] for r in rows if r['disk_io']==io) for io in ['minimal','medium']}
    return dict(passed=True,analysis='QE7.5 partial array estimates for 18 frozen cubic panels x 4 MPI layouts x 2 I/O modes',
        capacity_source_sha256=CAP_SHA,mpi_archive_sha256=ARCHIVE_SHA,source_files=source_files,
        original_fixture_sha256=cap['fixture_sha256'],script_sha256=sha(Path(__file__).read_bytes()),
        assumptions=dict(npol=1,gamma_only=False,band_groups=1,images=1,Davidson_width=2,okvan=True,
            spin_doubling_before_pool_distribution=True,all_ranks_on_one_node_for_capacity_comparison=True),
        calibration_headers=13,calibration_fields=65,calibration=calibration,
        full_panels=18,scenario_count=144,rows=rows,
        machine_reference=cap['machine'],exceeding_recorded_visible_memory_by_IO=counts,
        excluded_arrays=['Hubbard projectors','nonlocal projectors','Davidson subspace matrices and beta products',
            'augmentation density/force/stress arrays','density and mixing arrays','G-vectors','initialization work arrays','runtime overhead'],
        limitations=['Partial source estimates, not measured allocations or a rigorous plane-wave-count bound.',
            'Summed per-rank components do not establish simultaneous peak RSS.',
            'Medium I/O is hypothetical here; no numerical repeatability or storage-performance validation.',
            'Cubic fixtures are not final relaxed reference structures.',
            'Recorded visible host memory is not verified container/scheduler allocation.',
            'Passing this partial component comparison does not establish production feasibility.'],
        formal_phonon_SCFs_launched=0,physical_plan_changed=False,live_runtime_changed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=analyze()
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:result[k] for k in ['passed','calibration_headers','calibration_fields','full_panels','scenario_count','exceeding_recorded_visible_memory_by_IO','formal_phonon_SCFs_launched']}))
