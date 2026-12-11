"""Reject known oversized one-rank inputs; never certify total peak memory.

The frozen QE estimate covers WFC arrays only. Passing this negative screen
does not validate scheduler allocation, other arrays, or a production runtime.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from collections import Counter
from pathlib import Path
import datetime
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[2]
REPORT_SHA = '7a71e085700c21772ab99f65b49c37a5b160d6c65bec1996cdebaed0e95fa151'
PARENT_SHA = 'cc30e0fb070bb099d49c2abb4d7af4de1f97984d2bbc019e1b0bd16171997a7d'
POLICY = dict(kind='negative_component_screen',free_reserve_bytes=32*1024**3,
              MPI_ranks=1,OMP_threads=1,GPUs=0,
              complete_peak_memory_validated=False,container_allocation_validated=False)
SCOPE = ('Approximate buffered-WFC component only. A pass is not a peak-memory '
         'guarantee or proof of the container allocation; all other numerical, '
         'physical and resource requirements remain mandatory. The 32 GiB reserve '
         'is a scheduling policy, not a scientific convergence threshold.')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())


def load_evidence(root=ROOT,local_release=False):
    root=Path(root)
    base=root/('releases/qe_capacity_20261119' if local_release else 'results/qe_phonon_capacity_20261119')
    fixture=base/'fixtures.json' if local_release else root/'results/qe_phonon_fftw_input_preflight_20261119/fixtures.json'
    parent=base/'reference_protocol.json' if local_release else root/'results/qe_relaxed_references_20261117/protocol.json'
    if sha(base/'completed.json')!=REPORT_SHA or sha(parent)!=PARENT_SHA:
        raise ValueError('Frozen capacity evidence or electron/profile reference changed')
    report=read(base/'completed.json')
    import audit_qe_phonon_capacity_20261119 as estimator
    if sha(estimator.__file__)!=report['script_sha256'] or sha(fixture)!=report['fixture_sha256']:
        raise ValueError('Calibrated estimator or composition fixture changed')
    paths=[base/'completed.json',fixture,parent]
    for system,row in report['calibration'].items():
        path=base/'calibration'/(system+'_header.txt')
        if sha(path)!=row['header_sha256']:raise ValueError('Calibration header changed')
        if estimator.wfc_estimate(row['volume_bohr3'],row['cutoff_Ry'],row['bands'],row['kspin_points'])!=row['recomputed_estimates']:
            raise ValueError('Calibrated WFC formula changed')
        paths.append(path)
    for rel,digest in report['sources_sha256'].items():
        path=base/'sources'/Path(rel).name
        if sha(path)!=digest:raise ValueError('QE capacity source changed')
        paths.append(path)
    return dict(report=report,fixtures=read(fixture),parent=read(parent),
                dependencies_sha256={p.relative_to(root).as_posix():sha(p) for p in paths})


def visible_memory(path=Path('/proc/meminfo')):
    values={}
    for line in Path(path).read_text().splitlines():
        if line.split(':',1)[0] in ('MemTotal','MemAvailable'):
            match=re.fullmatch(r'(MemTotal|MemAvailable):\s+(\d+)\s+kB',line)
            if not match or match[1] in values:raise ValueError('Invalid or duplicate visible memory field')
            values[match[1]]=int(match[2])*1024
    if set(values)!={'MemTotal','MemAvailable'} or not 0<values['MemAvailable']<=values['MemTotal']:
        raise ValueError('Valid visible total and available memory are required')
    return values


def estimate_input(system,atoms,level,data,profile,text,evidence):
    import numpy as np
    import audit_qe_phonon_capacity_20261119 as estimator
    if system not in evidence['fixtures'] or profile!=evidence['parent']['profiles'][system]:
        raise ValueError('Electron calibration requires the original species/functional/spin profile')
    fixture=evidence['fixtures'][system]['record'];n=len(atoms)
    scale=n/len(fixture['numbers'])
    expected={z:count*scale for z,count in Counter(fixture['numbers']).items()}
    if n not in (40,320,1080) or Counter(map(int,atoms.numbers))!=expected:
        raise ValueError('Actual composition or full registered supercell size changed')
    ss=data['system'];magnetic=profile['order']!='nonspin'
    if ss.get('nosym') is not True or ss.get('noinv') is not True or any(ss.get(k,False) for k in ['noncolin','lspinorb']):
        raise ValueError('Symmetry/spinor assumptions of the WFC screen changed')
    if 'nbnd' in ss or float(ss.get('tot_charge',0))!=0 or 'tot_magnetization' in ss:
        raise ValueError('Band count, charge or constrained total magnetization is unsupported')
    if data['control']['disk_io']!='minimal' or ss['nspin']!=(2 if magnetic else 1):
        raise ValueError('Different I/O or spin runtime')
    if ss['occupations']!=('smearing' if magnetic else 'fixed'):
        raise ValueError('Unexpected band occupation setting')
    moments=atoms.get_initial_magnetic_moments()
    if not np.isfinite(moments).all() or (magnetic and abs(float(sum(moments)))>1e-8):
        raise ValueError('Expected finite compensated AFM initial moments')
    kmesh=list(level['kmesh'])
    if len(kmesh)!=3 or any(type(k) is not int or k<=0 for k in kmesh):raise ValueError('Invalid k mesh')
    matches=re.findall(r'(?im)^\s*K_POINTS\s+(?:\{\s*)?automatic(?:\s*\})?\s*\n\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$',text)
    if len(matches)!=1 or list(map(int,matches[0]))!=kmesh+[0,0,0]:
        raise ValueError('Actual input k mesh differs from screened settings')
    volume=abs(float(np.linalg.det(atoms.cell.array)))/estimator.BOHR**3
    cutoff=float(ss['ecutwfc'])
    if not all(math.isfinite(v) and v>0 for v in [volume,cutoff]) or cutoff!=level['ecutwfc_Ry']:
        raise ValueError('Invalid actual cell volume or cutoff mismatch')
    if not np.isfinite(atoms.positions).all() or not all(atoms.pbc):raise ValueError('Invalid periodic geometry')
    electrons=evidence['report']['calibration'][system]['electrons']*scale
    bands=estimator.NINT(electrons/2)
    if magnetic:bands=max(bands+4,estimator.NINT(1.2*electrons/2))
    nk=math.prod(kmesh)*(2 if magnetic else 1)
    geometry=dict(numbers=atoms.numbers.tolist(),positions_A=atoms.positions.tolist(),
                  cell_A=atoms.cell.array.tolist(),pbc=atoms.pbc.tolist(),initial_moments=moments.tolist())
    return dict(system=system,atoms=n,volume_bohr3=volume,cutoff_Ry=cutoff,electrons=electrons,
        bands=bands,kmesh=kmesh,kspin_points=nk,
        geometry_sha256=hashlib.sha256(json.dumps(geometry,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_data_sha256=hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        **estimator.wfc_estimate(volume,cutoff,bands,nk))


def screen(estimate,memory=None):
    memory=visible_memory() if memory is None else memory
    if set(memory)!={'MemTotal','MemAvailable'} or any(type(v) is not int or v<=0 for v in memory.values()) or memory['MemAvailable']>memory['MemTotal']:
        raise ValueError('Invalid visible memory observation')
    component=estimate['buffered_wfc_bytes']
    if type(component) is not int or component<=0:raise ValueError('Invalid WFC component estimate')
    budget=max(0,memory['MemAvailable']-POLICY['free_reserve_bytes'])
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),estimate=estimate,
        visible_memory_bytes=dict(memory),available_after_reserve_bytes=budget,
        passed_negative_screen=component<=budget,policy=dict(POLICY),scope=SCOPE,
        frozen_capacity_report_sha256=REPORT_SHA)


def require_pass(receipt):
    if receipt['policy']!=POLICY:raise ValueError('Registered memory policy changed')
    if not receipt['passed_negative_screen']:
        raise MemoryError('Buffered-WFC component estimate exceeds visible available memory minus the 32 GiB reserve; full matrix remains required')
